"""Benchmark optional external ONNX baseline models on PTB-XL Fold 9 (dev) and Fold 10 (locked test).

Models evaluated with preprocessing bit-aligned to Android Kotlin implementations:
  1. resnet_s23.onnx (780 KB, 100 Hz, 5 superclasses) - matches EcgLocalResNetClassifier.kt
  2. ecg_founder_all71.onnx (118 MiB, 500 Hz, 71 classes) - matches EcgFounderOnnxClassifier.kt

Also caches resnet_s23 predictions across all 21,799 records so downstream HL+ResNet fusion
can be trained strictly on Folds 1-8 and evaluated on Fold 9 / Fold 10 without leakage.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import f1_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
OUT_DIR = ROOT / "results"
RESNET_ONNX = ROOT / "models" / "resnet_s23.onnx"
FOUNDER_ONNX = ROOT / "models" / "ecg_founder_all71.onnx"

# Exact constants from EcgLocalResNetClassifier.kt
RESNET_LEAD_MEAN_MV = np.array([
    -0.0017468119, -0.0015212931, 0.00022545605, 0.0016165512,
    -0.0009319164, -0.0006254733, 0.00017762922, -0.0009517785,
    -0.001565069, -0.0013563101, -0.00079977363, -0.0024242514,
], dtype=np.float32)

RESNET_LEAD_STD_MV = np.array([
    0.16001027, 0.15922999, 0.15997245, 0.13814795,
    0.1387673, 0.13797789, 0.23434961, 0.33421615,
    0.32846892, 0.29276386, 0.27206945, 0.28096763,
], dtype=np.float32)

RESNET_THRESHOLDS = np.array([0.45, 0.25, 0.40, 0.40, 0.25], dtype=np.float32)

CRITICAL_CODES = ["AFIB", "AFLT", "3AVB", "2AVB", "CLBBB", "CRBBB", "AMI", "IMI", "ASMI", "STE_", "STD_", "WPW", "LNGQT", "PACE", "PVC"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def macro_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[float]]:
    aucs: list[float] = []
    for c in range(y_true.shape[1]):
        yt = y_true[:, c]
        if yt.min() == yt.max():
            aucs.append(float("nan"))
        else:
            aucs.append(float(roc_auc_score(yt, y_prob[:, c])))
    valid = [a for a in aucs if np.isfinite(a)]
    return float(np.mean(valid)), aucs


def eval_resnet(sig100: np.ndarray, y_super5: np.ndarray, folds: np.ndarray) -> dict:
    sess = ort.InferenceSession(str(RESNET_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print(f"[resnet] input={in_name} {sess.get_inputs()[0].shape}, output={out_name} {sess.get_outputs()[0].shape}")

    x = (sig100 - RESNET_LEAD_MEAN_MV[None, :, None]) / RESNET_LEAD_STD_MV[None, :, None]

    # Single-sample latency measurement (100 samples)
    t_lat = time.perf_counter()
    for i in range(100):
        sess.run([out_name], {in_name: x[i : i + 1]})
    single_ms = (time.perf_counter() - t_lat) * 1000.0 / 100.0

    in_shape = sess.get_inputs()[0].shape
    fixed_batch1 = isinstance(in_shape[0], int) and in_shape[0] == 1
    bs = 1 if fixed_batch1 else 256
    probs = np.empty((len(sig100), 5), dtype=np.float32)
    t_all = time.time()
    for s in range(0, len(sig100), bs):
        e = min(len(sig100), s + bs)
        logits = sess.run([out_name], {in_name: x[s:e]})[0]
        probs[s:e] = sigmoid(logits)
        if e % 5000 == 0 or e == len(sig100):
            print(f"  resnet eval: {e}/{len(sig100)} ({time.time() - t_all:.1f}s)", flush=True)

    np.save(OUT_DIR / "resnet_s23_all_probs.npy", probs)

    results = {
        "model": "PTB-XL ResNet-1D (resnet_s23.onnx)",
        "size_bytes": RESNET_ONNX.stat().st_size,
        "cpu_single_ms": round(single_ms, 2),
        "folds": {},
    }
    super5 = ["NORM", "MI", "STTC", "CD", "HYP"]
    for fname, mask in [("fold9_dev", folds == 9), ("fold10_test", folds == 10)]:
        yt = y_super5[mask]
        yp = probs[mask]
        m_auc, per_auc = macro_auroc(yt, yp)
        pred = (yp >= RESNET_THRESHOLDS[None, :]).astype(np.uint8)
        f1s = [float(f1_score(yt[:, c], pred[:, c], zero_division=0)) for c in range(5)]
        recs = [float(recall_score(yt[:, c], pred[:, c], zero_division=0)) for c in range(5)]
        results["folds"][fname] = {
            "macro_auroc_super5": round(m_auc, 4),
            "per_class_auroc": {super5[c]: round(per_auc[c], 4) for c in range(5)},
            "per_class_f1_shipped_thr": {super5[c]: round(f1s[c], 4) for c in range(5)},
            "per_class_recall_shipped_thr": {super5[c]: round(recs[c], 4) for c in range(5)},
            "macro_f1_shipped_thr": round(float(np.mean(f1s)), 4),
        }
    return results


def preprocess_ecgfounder(sig500_batch: np.ndarray) -> np.ndarray:
    """Match EcgFounderOnnxClassifier.kt: 0.5-50Hz 2nd-order Butterworth zero-phase + per-lead Z-score."""
    sos_hp = butter(2, 0.5, btype="highpass", fs=500.0, output="sos")
    sos_lp = butter(2, 50.0, btype="lowpass", fs=500.0, output="sos")
    out = np.empty_like(sig500_batch, dtype=np.float32)
    for i in range(len(sig500_batch)):
        x = sig500_batch[i].astype(np.float64)
        x = sosfiltfilt(sos_hp, x, axis=-1)
        x = sosfiltfilt(sos_lp, x, axis=-1)
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True)
        std = np.where(std > 1e-8, std, 1.0)
        out[i] = ((x - mean) / std).astype(np.float32)
    return out


def eval_ecgfounder(
    sig500_f9_10: np.ndarray,
    f9_10_idx: np.ndarray,
    y_all71: np.ndarray,
    folds: np.ndarray,
    labels71: list[str],
) -> dict:
    if not FOUNDER_ONNX.is_file():
        return {"available": False}

    sess = ort.InferenceSession(str(FOUNDER_ONNX), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print(f"[founder] input={in_name} {sess.get_inputs()[0].shape}, output={out_name} {sess.get_outputs()[0].shape}")

    # Preprocess and run on Fold 9 + Fold 10
    n = len(sig500_f9_10)
    probs = np.empty((n, 71), dtype=np.float32)

    t_lat = time.perf_counter()
    x_bench = preprocess_ecgfounder(sig500_f9_10[:20])
    for i in range(20):
        sess.run([out_name], {in_name: x_bench[i : i + 1]})
    single_ms = (time.perf_counter() - t_lat) * 1000.0 / 20.0
    print(f"[founder] single-sample CPU latency (incl. filter): {single_ms:.1f} ms")

    in_shape = sess.get_inputs()[0].shape
    fixed_batch1 = isinstance(in_shape[0], int) and in_shape[0] == 1
    bs = 1 if fixed_batch1 else 64
    t0 = time.time()
    for s in range(0, n, bs):
        e = min(n, s + bs)
        xb = preprocess_ecgfounder(sig500_f9_10[s:e])
        logits = sess.run([out_name], {in_name: xb})[0]
        probs[s:e] = sigmoid(logits)
        if e % 500 == 0 or e == n:
            print(f"  founder eval: {e}/{n} ({time.time() - t0:.1f}s)", flush=True)

    np.save(OUT_DIR / "ecgfounder_f9_10_probs.npy", probs)

    sub_folds = folds[f9_10_idx]
    sub_y71 = y_all71[f9_10_idx]
    l2i = {c: i for i, c in enumerate(labels71)}

    results = {
        "model": "ECGFounder-All71 (ecg_founder_all71.onnx)",
        "size_bytes": FOUNDER_ONNX.stat().st_size,
        "cpu_single_ms": round(single_ms, 2),
        "folds": {},
    }
    for fname, fval in [("fold9_dev", 9), ("fold10_test", 10)]:
        m = sub_folds == fval
        yt = sub_y71[m]
        yp = probs[m]
        m_auc, per_auc = macro_auroc(yt, yp)
        pred50 = (yp >= 0.50).astype(np.uint8)
        f1s = [float(f1_score(yt[:, c], pred50[:, c], zero_division=0)) for c in range(71) if yt[:, c].sum() > 0]
        crit_auc = {c: round(per_auc[l2i[c]], 4) for c in CRITICAL_CODES if c in l2i and np.isfinite(per_auc[l2i[c]])}
        crit_rec = {
            c: round(float(recall_score(yt[:, l2i[c]], pred50[:, l2i[c]], zero_division=0)), 4)
            for c in CRITICAL_CODES
            if c in l2i and yt[:, l2i[c]].sum() > 0
        }
        results["folds"][fname] = {
            "macro_auroc_all71": round(m_auc, 4),
            "macro_f1_at_0.5": round(float(np.mean(f1s)), 4),
            "critical_auroc": crit_auc,
            "critical_recall_at_0.5": crit_rec,
        }
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = np.load(DATA_DIR / "labels.npz", allow_pickle=True)
    y_all71 = meta["y_all71"]
    y_super5 = meta["y_super5"]
    folds = meta["folds"]
    labels71 = meta["labels71"].tolist()

    sig100 = np.load(DATA_DIR / "signals_100hz_mv.npy", mmap_mode="r")
    res_resnet = eval_resnet(sig100, y_super5, folds)
    print(json.dumps(res_resnet, indent=2, ensure_ascii=False))

    sig500 = np.load(DATA_DIR / "signals_500hz_f9_10_mv.npy", mmap_mode="r")
    f9_10_idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    res_founder = eval_ecgfounder(sig500, f9_10_idx, y_all71, folds, labels71)
    print(json.dumps(res_founder, indent=2, ensure_ascii=False))

    out = {"resnet_s23": res_resnet, "ecg_founder_all71": res_founder}
    (OUT_DIR / "baseline_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {OUT_DIR / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
