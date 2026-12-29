"""Run iterative Heuristic Learning (HL) ablations strictly on Fold 9 (dev).

Reuses cached Stage-1 spectral decomposition across Stage-2 variants for rapid iteration,
and prints worst-15 Fold-9 classes to guide the next HL code-refinement iteration!
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from sklearn.metrics import roc_auc_score

from hl_features import extract_dataset_parallel, get_block_dims

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
OUT_DIR = ROOT / "results"
SIG100_PATH = DATA_DIR / "signals_100hz_mv.npy"

CRITICAL_CODES = [
    "AFIB", "AFLT", "3AVB", "2AVB", "CLBBB", "CRBBB",
    "AMI", "IMI", "ASMI", "STE_", "STD_", "WPW", "LNGQT", "PACE", "PVC",
]


def main() -> None:
    from hl_solver import evaluate_predictions, train_hl_model

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = np.load(DATA_DIR / "labels.npz", allow_pickle=True)
    y_all71 = meta["y_all71"]
    y_super5 = meta["y_super5"]
    y_76 = np.concatenate([y_all71, y_super5], axis=1)
    folds = meta["folds"]
    labels71 = meta["labels71"].tolist()
    dev_mask = folds == 9
    n_total = len(folds)

    resnet_probs = np.load(OUT_DIR / "resnet_s23_all_probs.npy") if (OUT_DIR / "resnet_s23_all_probs.npy").is_file() else None
    history: list[dict] = []

    def log_exp(name: str, model, dev_probs: np.ndarray, extra_info: dict | None = None) -> None:
        m = evaluate_predictions(y_76[dev_mask], dev_probs, model.thresholds, labels71, CRITICAL_CODES)
        rec = {"experiment": name, "dev_fold9": m}
        if extra_info:
            rec.update(extra_info)
        history.append(rec)
        print(
            f"  => [{name}] Fold-9 Dev: AUC71={m['macro_auroc_all71']:.4f} | "
            f"AUC5={m['macro_auroc_super5']:.4f} (NORM={m['super5_auroc']['NORM']:.4f}, "
            f"MI={m['super5_auroc']['MI']:.4f}, STTC={m['super5_auroc']['STTC']:.4f}, "
            f"CD={m['super5_auroc']['CD']:.4f}, HYP={m['super5_auroc']['HYP']:.4f}) | "
            f"F1_71={m['macro_f1_all71_tuned']:.4f} | "
            f"AFIB={m['critical_auroc'].get('AFIB', 0):.4f} CLBBB={m['critical_auroc'].get('CLBBB', 0):.4f} "
            f"AMI={m['critical_auroc'].get('AMI', 0):.4f} IMI={m['critical_auroc'].get('IMI', 0):.4f} "
            f"STE_={m['critical_auroc'].get('STE_', 0):.4f}",
            flush=True,
        )

    d0, d1_ext, d2_ext = get_block_dims("std12")
    d01 = d0 + d1_ext
    print(f"[dims] std12 blocks: v0={d0}, v1_extra={d1_ext}, v2_extra={d2_ext}, total={d01+d2_ext}", flush=True)

    cache_v2 = OUT_DIR / "feats_std12_v2.npy"
    if cache_v2.is_file():
        x_v2 = np.load(cache_v2)
        print(f"[cache] loaded {cache_v2.name} {x_v2.shape}", flush=True)
    else:
        t0 = time.time()
        x_v2 = extract_dataset_parallel(str(SIG100_PATH), n_total, mode="std12", version="v2", n_workers=6)
        np.save(cache_v2, x_v2)
        print(f"[extract] std12/v2 -> {x_v2.shape} in {time.time() - t0:.1f}s", flush=True)

    # Iter 0: v0 stats linear
    m0, p0, _ = train_hl_model(x_v2[:, :d0], y_76, folds, "std12", "v0", add_abs=False, use_stage2=False)
    log_exp("Iter0_v0_stats_linear", m0, p0, {"d_raw": d0, "p1": d0})

    # Iter 1: v1 clinical beat template + RR + atrial coherence + [z, |z|]
    m1, p1, s1_v1 = train_hl_model(x_v2[:, :d01], y_76, folds, "std12", "v1", add_abs=True, use_stage2=False)
    log_exp("Iter1_v1_clinical_tpl_abs", m1, p1, {"d_raw": d01, "p1": m1.w1.shape[0]})

    # Iter 1b: v1 + Stage-2 Co-occurrence (check how much co-occurrence alone boosts v1!)
    m1b, p1b, _ = train_hl_model(x_v2[:, :d01], y_76, folds, "std12", "v1", add_abs=True, use_stage2=True, stage1_cache=s1_v1)
    log_exp("Iter1b_v1_cooccurrence_s2", m1b, p1b, {"d_raw": d01, "p1": m1b.w1.shape[0]})

    # Iter 2: v2 (abs applied to signed v0+v1 block only -> P1=5814 instead of 9246: 4x faster & 37% smaller!)
    m2a, p2a, s1_v2 = train_hl_model(
        x_v2, y_76, folds, "std12", "v2", add_abs=True, abs_limit_dim=d01, use_stage2=False
    )
    log_exp("Iter2_v2_spectral_kernels_s1", m2a, p2a, {"d_raw": int(x_v2.shape[1]), "p1": m2a.w1.shape[0]})

    # Iter 3: v2 + Stage-2 Co-occurrence (reuses s1_v2!)
    m2b, p2b, _ = train_hl_model(
        x_v2, y_76, folds, "std12", "v2", add_abs=True, abs_limit_dim=d01, use_stage2=True, stage1_cache=s1_v2
    )
    log_exp("Iter3_v2_cooccurrence_s2", m2b, p2b, {"d_raw": int(x_v2.shape[1]), "p1": m2b.w1.shape[0]})

    p2b_q = m2b.predict_probs(x_v2[dev_mask], quantized=True)
    log_exp("Iter3_v2_cooccurrence_s2_INT8", m2b, p2b_q, {"quantized": "int8"})

    if resnet_probs is not None:
        m2c, p2c, _ = train_hl_model(
            x_v2, y_76, folds, "std12", "v2", add_abs=True, abs_limit_dim=d01,
            use_stage2=True, extra_s2_all=resnet_probs, stage1_cache=s1_v2,
        )
        log_exp("Iter3b_v2_cooccurrence_plus_ResNet5", m2c, p2c, {"d_raw": int(x_v2.shape[1]), "p1": m2c.w1.shape[0]})

    # Print worst-15 Fold-9 classes of Iter3 to guide HL Iteration 4!
    per_c = []
    y_dev = y_76[dev_mask]
    for j in range(71):
        if y_dev[:, j].min() != y_dev[:, j].max():
            per_c.append((roc_auc_score(y_dev[:, j], p2b[:, j]), labels71[j], int(y_dev[:, j].sum())))
    per_c.sort()
    print("\n[error-analysis] Worst 15 Fold-9 classes (Iter3_v2_cooccurrence_s2):")
    for auc, code, cnt in per_c[:15]:
        print(f"  {code:8s}  AUC={auc:.4f}  (n_pos_dev={cnt})")
    print("[error-analysis] Top 10 Fold-9 classes:")
    for auc, code, cnt in per_c[-10:]:
        print(f"  {code:8s}  AUC={auc:.4f}  (n_pos_dev={cnt})")

    # Limb-6-lead mode
    d0_l6, d1_l6, d2_l6 = get_block_dims("limb6")
    d01_l6 = d0_l6 + d1_l6
    cache_l6 = OUT_DIR / "feats_limb6_v2.npy"
    if cache_l6.is_file():
        x_l6 = np.load(cache_l6)
        print(f"[cache] loaded {cache_l6.name} {x_l6.shape}", flush=True)
    else:
        t0 = time.time()
        x_l6 = extract_dataset_parallel(str(SIG100_PATH), n_total, mode="limb6", version="v2", n_workers=6)
        np.save(cache_l6, x_l6)
        print(f"[extract] limb6/v2 -> {x_l6.shape} in {time.time() - t0:.1f}s", flush=True)

    ml6, pl6, _ = train_hl_model(
        x_l6, y_76, folds, "limb6", "v2", add_abs=True, abs_limit_dim=d01_l6, use_stage2=True
    )
    log_exp("Limb6_v2_cooccurrence_s2", ml6, pl6, {"d_raw": int(x_l6.shape[1]), "p1": ml6.w1.shape[0]})
    pl6_q = ml6.predict_probs(x_l6[dev_mask], quantized=True)
    log_exp("Limb6_v2_cooccurrence_s2_INT8", ml6, pl6_q, {"quantized": "int8"})

    (OUT_DIR / "hl_dev_iterations_v2.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[saved] {OUT_DIR / 'hl_dev_iterations_v2.json'}", flush=True)


if __name__ == "__main__":
    main()
