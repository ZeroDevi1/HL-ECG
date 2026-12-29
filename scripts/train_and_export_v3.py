"""HL Iteration 4 (v3 targeted clinical heuristics) -> Fold-9 verification -> Locked Fold-10 Final Benchmark -> Android .hlw & Golden Parity Export."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from hl_features import extract_dataset_parallel, extract_single_ecg, get_block_dims

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
OUT_DIR = ROOT / "results"
SIG100_PATH = DATA_DIR / "signals_100hz_mv.npy"
ASSET_HLW_PATH = ROOT / "assets" / "ecg_hl_v1.hlw"
GOLDEN_TEST_PATH = ROOT / "kotlin" / "test_data" / "ecg_hl_golden.json"

CRITICAL_CODES = [
    "AFIB", "AFLT", "3AVB", "2AVB", "CLBBB", "CRBBB",
    "AMI", "IMI", "ASMI", "STE_", "STD_", "WPW", "LNGQT", "PACE", "PVC",
]


def build_v3_matrix(mode: str, n_total: int) -> tuple[np.ndarray, int]:
    """Assemble v3 matrix [f0, f1, f3_extra, f2] reusing cached v2 matrix and verifying exact parity."""
    d0, d1, d2, d3 = get_block_dims(mode)  # type: ignore[arg-type]
    d01 = d0 + d1
    d013 = d0 + d1 + d3
    v2_path = OUT_DIR / f"feats_{mode}_v2.npy"
    v3e_path = OUT_DIR / f"feats_{mode}_v3_extra.npy"

    x_v2 = np.load(v2_path)
    assert x_v2.shape == (n_total, d0 + d1 + d2), f"Shape mismatch {x_v2.shape}"

    if v3e_path.is_file():
        x_v3e = np.load(v3e_path)
        print(f"[cache] loaded {v3e_path.name} {x_v3e.shape}", flush=True)
    else:
        t0 = time.time()
        x_v3e = extract_dataset_parallel(str(SIG100_PATH), n_total, mode=mode, version="v3_extra", n_workers=6)
        np.save(v3e_path, x_v3e)
        print(f"[extract] {mode}/v3_extra -> {x_v3e.shape} in {time.time() - t0:.1f}s", flush=True)

    # Concatenate [f0, f1, f3_extra, f2]
    x_v3 = np.concatenate([x_v2[:, :d01], x_v3e, x_v2[:, d01:]], axis=1).astype(np.float32)

    # Bit-exact parity verification against standalone extract_single_ecg(..., version="v3")
    sig100 = np.load(SIG100_PATH, mmap_mode="r")
    max_diff = 0.0
    for idx in (0, 17, 1024, 9999, 21000):
        ref = extract_single_ecg(sig100[idx], mode=mode, version="v3")  # type: ignore[arg-type]
        max_diff = max(max_diff, float(np.max(np.abs(ref - x_v3[idx]))))
    print(f"[verify] {mode}/v3 assembled vs standalone max diff = {max_diff:.2e} | abs_limit_dim={d013}", flush=True)
    assert max_diff < 1e-5, f"Assembly mismatch {max_diff}"
    return x_v3, d013


def main() -> None:
    # Step 1: Extract incremental v3 blocks with capped BLAS threads for workers
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    meta = np.load(DATA_DIR / "labels.npz", allow_pickle=True)
    y_all71 = meta["y_all71"]
    y_super5 = meta["y_super5"]
    y_76 = np.concatenate([y_all71, y_super5], axis=1)
    folds = meta["folds"]
    labels71 = meta["labels71"].tolist()
    ecg_ids = meta["ecg_ids"]
    dev_mask = folds == 9
    test_mask = folds == 10
    n_total = len(folds)

    import gc
    from threadpoolctl import threadpool_limits
    from hl_solver import evaluate_predictions, export_hlw_binary, train_hl_model

    resnet_probs = np.load(OUT_DIR / "resnet_s23_all_probs.npy")
    founder_f9_10 = np.load(OUT_DIR / "ecgfounder_f9_10_probs.npy")
    f9_10_idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    f9_10_folds = folds[f9_10_idx]
    founder_test = founder_f9_10[f9_10_folds == 10]
    founder_dev = founder_f9_10[f9_10_folds == 9]

    # Train Std-12 first, extract predictions, then free x_std12_v3 before loading x_limb6_v3 (low RAM!)
    x_std12_v3, abs_dim_std12 = build_v3_matrix("std12", n_total)
    d_raw_std12 = int(x_std12_v3.shape[1])
    with threadpool_limits(limits=12):
        m_std12, p_dev_std12, s1_std12 = train_hl_model(
            x_std12_v3, y_76, folds, "std12", "v3",
            add_abs=True, abs_limit_dim=abs_dim_std12, use_stage2=True,
        )
        m_std12_rn, p_dev_std12_rn, _ = train_hl_model(
            x_std12_v3, y_76, folds, "std12", "v3+resnet5",
            add_abs=True, abs_limit_dim=abs_dim_std12, use_stage2=True,
            extra_s2_all=resnet_probs, stage1_cache=s1_std12,
        )
    p_dev_std12_q = m_std12.predict_probs(x_std12_v3[dev_mask], quantized=True)
    p_te_std12_f32 = m_std12.predict_probs(x_std12_v3[test_mask], quantized=False)
    p_te_std12_q = m_std12.predict_probs(x_std12_v3[test_mask], quantized=True)
    p_te_std12_rn_q = m_std12_rn.predict_probs(x_std12_v3[test_mask], extra_s2=resnet_probs[test_mask], quantized=True)
    del x_std12_v3, s1_std12
    gc.collect()

    x_limb6_v3, abs_dim_limb6 = build_v3_matrix("limb6", n_total)
    d_raw_limb6 = int(x_limb6_v3.shape[1])
    with threadpool_limits(limits=12):
        m_limb6, p_dev_limb6, _ = train_hl_model(
            x_limb6_v3, y_76, folds, "limb6", "v3",
            add_abs=True, abs_limit_dim=abs_dim_limb6, use_stage2=True,
        )
    p_dev_limb6_q = m_limb6.predict_probs(x_limb6_v3[dev_mask], quantized=True)
    p_te_limb6_q = m_limb6.predict_probs(x_limb6_v3[test_mask], quantized=True)
    del x_limb6_v3
    gc.collect()

    dev_m_std12 = evaluate_predictions(y_76[dev_mask], p_dev_std12_q, m_std12.thresholds, labels71, CRITICAL_CODES)
    dev_m_std12_rn = evaluate_predictions(y_76[dev_mask], p_dev_std12_rn, m_std12_rn.thresholds, labels71, CRITICAL_CODES)
    dev_m_limb6 = evaluate_predictions(y_76[dev_mask], p_dev_limb6_q, m_limb6.thresholds, labels71, CRITICAL_CODES)

    print("\n=== FOLD-9 DEV VERIFICATION (Iter 4 / v3 targeted clinical heuristics) ===", flush=True)
    for tag, dm in [
        ("Std12_v3_INT8 (Pure HL)", dev_m_std12),
        ("Std12_v3+ResNet5", dev_m_std12_rn),
        ("Limb6_v3_INT8 (Pure HL)", dev_m_limb6),
    ]:
        print(
            f"  [{tag}] AUC71={dm['macro_auroc_all71']:.4f} | AUC5={dm['macro_auroc_super5']:.4f} | "
            f"F1_71={dm['macro_f1_all71_tuned']:.4f} | F1_5={dm['macro_f1_super5_tuned']:.4f} | "
            f"STE_={dm['critical_auroc'].get('STE_',0):.4f} LNGQT={dm['critical_auroc'].get('LNGQT',0):.4f} "
            f"WPW={dm['critical_auroc'].get('WPW',0):.4f} AFLT={dm['critical_auroc'].get('AFLT',0):.4f} "
            f"AFIB={dm['critical_auroc'].get('AFIB',0):.4f}",
            flush=True,
        )

    # Check LAO/LAE, DIG, TAB_ specifically on Fold 9
    l2i = {c: i for i, c in enumerate(labels71)}
    y_dev = y_76[dev_mask]
    targeted = ["STE_", "LNGQT", "LAO/LAE", "WPW", "AFLT", "DIG", "TAB_", "IVCD", "ABQRS"]
    print("  Targeted Fold-9 AUROCs (Std12_v3_INT8):", {
        c: round(float(roc_auc_score(y_dev[:, l2i[c]], p_dev_std12_q[:, l2i[c]])), 4)
        for c in targeted if y_dev[:, l2i[c]].sum() > 0
    }, flush=True)

    # =========================================================================
    # FROZEN MODEL -> ONE-TIME LOCKED FOLD-10 FINAL EVALUATION!
    # =========================================================================
    print("\n=== LOCKED FOLD-10 FINAL EVALUATION (2,198 unseen patients) ===", flush=True)
    y_test = y_76[test_mask]

    # Logit-space blend of Pure HL-ECG + ECGFounder-All71 (alpha weight chosen on Fold 9 dev, never touching Fold 10!)
    def to_logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))

    def from_logit(z: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))).astype(np.float32)

    # Pick blend weight strictly on Fold 9 dev
    best_w_hl = 0.65
    best_dev_auc = -1.0
    l_dev_hl = to_logit(p_dev_std12_q[:, :71])
    l_dev_fn = to_logit(founder_dev)
    for w_hl in (0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8):
        p_b = from_logit(w_hl * l_dev_hl + (1.0 - w_hl) * l_dev_fn)
        aucs = [roc_auc_score(y_dev[:, j], p_b[:, j]) for j in range(71) if y_dev[:, j].min() != y_dev[:, j].max()]
        ma = float(np.mean(aucs))
        if ma > best_dev_auc:
            best_dev_auc = ma
            best_w_hl = w_hl
    print(f"  [blend] Fold-9 selected logit blend weight w_hl={best_w_hl:.2f} (dev AUC71={best_dev_auc:.4f})", flush=True)

    p_te_blend_founder = from_logit(best_w_hl * to_logit(p_te_std12_q[:, :71]) + (1.0 - best_w_hl) * to_logit(founder_test))
    p_te_blend_76 = np.concatenate([p_te_blend_founder, p_te_std12_q[:, 71:]], axis=1)

    # Save Fold-10 predictions & Stage-2 co-occurrence matrix W2 for paper analysis and plots
    np.save(OUT_DIR / "hl_std12_f10_probs.npy", p_te_std12_q)
    np.save(OUT_DIR / "hl_limb6_f10_probs.npy", p_te_limb6_q)
    np.save(OUT_DIR / "hl_std12_rn_f10_probs.npy", p_te_std12_rn_q)
    np.save(OUT_DIR / "hl_std12_w2.npy", m_std12.w2)
    np.save(OUT_DIR / "hl_std12_thresholds.npy", m_std12.thresholds)

    m_te_std12_f32 = evaluate_predictions(y_test, p_te_std12_f32, m_std12.thresholds, labels71, CRITICAL_CODES)
    m_te_std12_q = evaluate_predictions(y_test, p_te_std12_q, m_std12.thresholds, labels71, CRITICAL_CODES)
    m_te_std12_rn_q = evaluate_predictions(y_test, p_te_std12_rn_q, m_std12_rn.thresholds, labels71, CRITICAL_CODES)
    m_te_limb6_q = evaluate_predictions(y_test, p_te_limb6_q, m_limb6.thresholds, labels71, CRITICAL_CODES)
    m_te_blend = evaluate_predictions(y_test, p_te_blend_76, m_std12.thresholds, labels71, CRITICAL_CODES)

    # Measure pure Python single-ECG inference latency (feature extraction + quantized matmul)
    sig100 = np.load(SIG100_PATH, mmap_mode="r")
    t_lat = time.perf_counter()
    for i in range(50):
        fv = extract_single_ecg(sig100[i], mode="std12", version="v3")
        m_std12.predict_probs(fv[None, :], quantized=True)
    lat_std12_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    t_lat = time.perf_counter()
    for i in range(50):
        fv = extract_single_ecg(sig100[i], mode="limb6", version="v3")
        m_limb6.predict_probs(fv[None, :], quantized=True)
    lat_limb6_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    # Export compact binary .hlw asset containing BOTH std12 and limb6 quantized models!
    hlw_bytes = export_hlw_binary(ASSET_HLW_PATH, m_std12, m_limb6)
    print(f"[export] {ASSET_HLW_PATH} -> {hlw_bytes:,} bytes ({hlw_bytes / 1024.0:.1f} KiB) for BOTH Std12 + Limb6!", flush=True)

    # Load baseline report for side-by-side summary
    baseline = json.loads((OUT_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))

    for tag, tm in [
        ("HL-ECG Std12 v3 (FP32, Pure Code)", m_te_std12_f32),
        ("HL-ECG Std12 v3 (INT8, Pure Code)", m_te_std12_q),
        ("HL-ECG Std12 v3 + ResNet-5 (INT8)", m_te_std12_rn_q),
        ("HL-ECG Limb6 v3 (INT8, 6-Lead)", m_te_limb6_q),
        ("HL-ECG Std12 + ECGFounder Blend", m_te_blend),
    ]:
        print(
            f"  [FOLD-10 {tag:34s}] AUC71={tm['macro_auroc_all71']:.4f} | "
            f"AUC5={tm['macro_auroc_super5']:.4f} | F1_71={tm['macro_f1_all71_tuned']:.4f} | "
            f"F1_5={tm['macro_f1_super5_tuned']:.4f} | "
            f"AFIB={tm['critical_auroc'].get('AFIB',0):.4f} CLBBB={tm['critical_auroc'].get('CLBBB',0):.4f} "
            f"AMI={tm['critical_auroc'].get('AMI',0):.4f} IMI={tm['critical_auroc'].get('IMI',0):.4f} "
            f"STE_={tm['critical_auroc'].get('STE_',0):.4f} LNGQT={tm['critical_auroc'].get('LNGQT',0):.4f}",
            flush=True,
        )

    final_report = {
        "hlw_asset_bytes": hlw_bytes,
        "hlw_asset_kib": round(hlw_bytes / 1024.0, 2),
        "std12_dims": {"d_raw": d_raw_std12, "abs_limit_dim": abs_dim_std12, "p1": int(m_std12.w1.shape[0])},
        "limb6_dims": {"d_raw": d_raw_limb6, "abs_limit_dim": abs_dim_limb6, "p1": int(m_limb6.w1.shape[0])},
        "python_single_ecg_ms": {"std12": round(lat_std12_ms, 2), "limb6": round(lat_limb6_ms, 2)},
        "baselines_fold10": {
            "resnet_s23": baseline["resnet_s23"]["folds"]["fold10_test"],
            "resnet_s23_bytes": baseline["resnet_s23"]["size_bytes"],
            "ecg_founder_all71": baseline["ecg_founder_all71"]["folds"]["fold10_test"],
            "ecg_founder_bytes": baseline["ecg_founder_all71"]["size_bytes"],
        },
        "dev_fold9_v3": {
            "hl_std12_v3_int8": dev_m_std12,
            "hl_std12_v3_plus_resnet5": dev_m_std12_rn,
            "hl_limb6_v3_int8": dev_m_limb6,
        },
        "locked_fold10_final": {
            "hl_std12_v3_fp32": m_te_std12_f32,
            "hl_std12_v3_int8": m_te_std12_q,
            "hl_std12_v3_plus_resnet5_int8": m_te_std12_rn_q,
            "hl_limb6_v3_int8": m_te_limb6_q,
            "hl_std12_plus_ecgfounder_blend": m_te_blend,
        },
    }
    (OUT_DIR / "final_fold10_report.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[saved] {OUT_DIR / 'final_fold10_report.json'}", flush=True)

    # Export 8 diverse real Fold-10 golden parity cases for Android Kotlin JVM unit tests!
    test_indices = np.nonzero(test_mask)[0]
    pick_targets = ["NORM", "AFIB", "IMI", "AMI", "CLBBB", "CRBBB", "PVC", "LVH"]
    picked_rows: list[tuple[str, int]] = []
    used = set()
    for code in pick_targets:
        ci = l2i[code]
        cands = [int(r) for r in test_indices if y_all71[r, ci] == 1 and int(r) not in used]
        if cands:
            chosen = cands[0]
            used.add(chosen)
            picked_rows.append((code, chosen))

    golden_cases = []
    for tag, row_idx in picked_rows:
        sig = sig100[row_idx]  # [12, 1000] float32 mV
        f_s12 = extract_single_ecg(sig, mode="std12", version="v3")
        f_l6 = extract_single_ecg(sig, mode="limb6", version="v3")
        prob_s12 = m_std12.predict_probs(f_s12[None, :], quantized=True)[0]
        prob_l6 = m_limb6.predict_probs(f_l6[None, :], quantized=True)[0]
        # Store signal quantized to integer microvolts (exact HL7 XML rawUv unit!) to keep test JSON compact
        raw_uv = np.round(sig * 1000.0).astype(np.int32)
        # Re-run on exact microvolt-rounded mV so Python vs Kotlin parity compares IDENTICAL float inputs!
        sig_exact = (raw_uv.astype(np.float32) / 1000.0)
        f_s12_e = extract_single_ecg(sig_exact, mode="std12", version="v3")
        f_l6_e = extract_single_ecg(sig_exact, mode="limb6", version="v3")
        prob_s12_e = m_std12.predict_probs(f_s12_e[None, :], quantized=True)[0]
        prob_l6_e = m_limb6.predict_probs(f_l6_e[None, :], quantized=True)[0]
        golden_cases.append({
            "case_tag": tag,
            "ecg_id": int(ecg_ids[row_idx]),
            "true_codes": [labels71[c] for c in range(71) if y_all71[row_idx, c] == 1],
            "raw_uv_12x1000": raw_uv.tolist(),
            "std12_feat_first32": [round(float(v), 6) for v in f_s12_e[:32]],
            "std12_feat_sum": round(float(np.sum(f_s12_e)), 4),
            "std12_probs_76": [round(float(v), 6) for v in prob_s12_e],
            "limb6_feat_sum": round(float(np.sum(f_l6_e)), 4),
            "limb6_probs_76": [round(float(v), 6) for v in prob_l6_e],
        })

    GOLDEN_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_TEST_PATH.write_text(json.dumps({"cases": golden_cases}, separators=(",", ":")), encoding="utf-8")
    print(
        f"[export] {GOLDEN_TEST_PATH} ({GOLDEN_TEST_PATH.stat().st_size / 1024.0:.1f} KiB, {len(golden_cases)} cases)",
        flush=True,
    )


if __name__ == "__main__":
    main()
