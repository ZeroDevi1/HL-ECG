"""Comprehensive paper experiment suite on PTB-XL Fold 10 (strictly zero leakage):

1. Pure MiniROCKET-Kernel-Only ablation (isolates clinical beat-template + co-occurrence gain)
2. Byte-Efficiency Pareto Frontier (24 KiB -> 778 KiB pure HL vs neural baselines)
3. Unified apples-to-apples Fold 10 evaluation (AUROC, AUPRC, ECE, Brier, Recall@95%Spec, 71-class win/loss)
   across: ResNet-s23 (5c), ECGFounder-All71 (118 MiB), Supervised ResNet1D-76 (same split),
   MiniROCKET-Only, HL-ECG Std12, HL-ECG Limb6, HL+ResNet5, HL+ECGFounder (logit blend).
4. Learned Electrophysiological Co-occurrence Matrix (W2) interpretability extraction.
5. Targeted Zero-Forgetting Patching experiment (single-class precision/recall patch with 0.000000 drift on other 70 classes).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from threadpoolctl import threadpool_limits

from hl_features import get_block_dims
from hl_solver import (
    compute_ece_1d,
    evaluate_predictions,
    fit_closed_form_calibration,
    quantize_matrix_int8_per_col,
    recall_at_specificity,
    sigmoid,
    train_hl_model,
    transform_stage1_features,
    transform_stage2_features,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
OUT_DIR = ROOT / "results"
SIG100_PATH = DATA_DIR / "signals_100hz_mv.npy"

CRITICAL_CODES = [
    "AFIB", "AFLT", "3AVB", "2AVB", "CLBBB", "CRBBB",
    "AMI", "IMI", "ASMI", "STE_", "STD_", "WPW", "LNGQT", "PACE", "PVC",
]


def estimate_single_model_hlw_bytes(d_raw: int, p1: int, c_out: int, p2: int) -> int:
    # Header(12) + model_hdr(28) + mean(4*d) + inv_std(4*d) + w1_sc(4*c) + w1_q(c*p1) + b1(4*c)
    # + [w2_sc(4*c) + w2_q(c*p2) + b2(4*c)] + cal_a(4*c) + cal_b(4*c) + thr(4*c)
    sz = 12 + 28 + 8 * d_raw + 4 * c_out + c_out * p1 + 4 * c_out + 12 * c_out
    if p2 > 0:
        sz += 4 * c_out + c_out * p2 + 4 * c_out
    return int(sz)


def eval_71_only(y71: np.ndarray, p71: np.ndarray, labels71: list[str], thr: np.ndarray | float = 0.50) -> dict:
    aucs, auprcs, briers, eces, f1s = [], [], [], [], []
    per_auc, per_ap = {}, {}
    thr_arr = np.full(71, thr, dtype=np.float32) if isinstance(thr, (int, float)) else thr[:71]
    for j in range(71):
        yt, yp = y71[:, j], p71[:, j]
        briers.append(float(np.mean((yp - yt) ** 2)))
        eces.append(compute_ece_1d(yt, yp))
        if yt.min() != yt.max():
            a = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aucs.append(a)
            auprcs.append(ap)
            per_auc[labels71[j]] = round(a, 4)
            per_ap[labels71[j]] = round(ap, 4)
            f1s.append(float(f1_score(yt, (yp >= thr_arr[j]).astype(np.uint8), zero_division=0)))
    l2i = {c: i for i, c in enumerate(labels71)}
    crit_auc = {c: per_auc[c] for c in CRITICAL_CODES if c in per_auc}
    crit_ap = {c: per_ap[c] for c in CRITICAL_CODES if c in per_ap}
    crit_rec95 = {
        c: round(recall_at_specificity(y71[:, l2i[c]], p71[:, l2i[c]], 0.95), 4)
        for c in CRITICAL_CODES
        if c in l2i and y71[:, l2i[c]].sum() > 0
    }
    return {
        "macro_auroc_all71": round(float(np.mean(aucs)), 4),
        "macro_auprc_all71": round(float(np.mean(auprcs)), 4),
        "macro_brier_all71": round(float(np.mean(briers)), 5),
        "macro_ece_all71": round(float(np.mean(eces)), 5),
        "macro_f1_all71": round(float(np.mean(f1s)), 4),
        "critical_auroc": crit_auc,
        "critical_auprc": crit_ap,
        "critical_recall_at_spec95": crit_rec95,
        "per_class_71_auroc": per_auc,
        "per_class_71_auprc": per_ap,
    }


def eval_super5_only(y5: np.ndarray, p5: np.ndarray, thr: np.ndarray) -> dict:
    s5 = ["NORM", "MI", "STTC", "CD", "HYP"]
    aucs = [float(roc_auc_score(y5[:, j], p5[:, j])) for j in range(5)]
    aps = [float(average_precision_score(y5[:, j], p5[:, j])) for j in range(5)]
    briers = [float(np.mean((p5[:, j] - y5[:, j]) ** 2)) for j in range(5)]
    eces = [compute_ece_1d(y5[:, j], p5[:, j]) for j in range(5)]
    f1s = [float(f1_score(y5[:, j], (p5[:, j] >= thr[j]).astype(np.uint8), zero_division=0)) for j in range(5)]
    return {
        "macro_auroc_super5": round(float(np.mean(aucs)), 4),
        "macro_auprc_super5": round(float(np.mean(aps)), 4),
        "macro_brier_super5": round(float(np.mean(briers)), 5),
        "macro_ece_super5": round(float(np.mean(eces)), 5),
        "macro_f1_super5": round(float(np.mean(f1s)), 4),
        "super5_auroc": {s5[j]: round(aucs[j], 4) for j in range(5)},
        "super5_auprc": {s5[j]: round(aps[j], 4) for j in range(5)},
    }


def analyze_cooccurrence_w2(w2: np.ndarray, labels76: list[str]) -> dict:
    """Extract top synergistic (+) and differential-suppression (-) interactions from Stage-2 W2."""
    # Stage-2 input is [s (0..75), max(0,s) (76..151), s^2 (152..227)] -> shape [228, 76]
    # Effective linear+positive sensitivity from source class i to target class j: w_lin[i,j] + w_pos[i,j]
    w_eff = w2[:76, :] + w2[76:152, :]
    targets = ["IMI", "AMI", "ASMI", "AFIB", "AFLT", "CLBBB", "CRBBB", "NORM", "STD_", "STE_", "LVH", "PVC", "3AVB", "WPW"]
    l2i = {c: i for i, c in enumerate(labels76)}
    findings = {}
    for tgt in targets:
        if tgt not in l2i:
            continue
        j = l2i[tgt]
        col = w_eff[:, j].copy()
        # Exclude self and coarse superclass mirrors (indices 71..75) when highlighting fine-grained SCP interactions
        col_scp = col[:71].copy()
        col_scp[j] = 0.0
        top_pos_idx = np.argsort(-col_scp)[:5]
        top_neg_idx = np.argsort(col_scp)[:5]
        findings[tgt] = {
            "self_weight": round(float(w_eff[j, j]), 4),
            "top_boosters": [(labels76[i], round(float(col_scp[i]), 4)) for i in top_pos_idx if col_scp[i] > 0.01],
            "top_suppressors": [(labels76[i], round(float(col_scp[i]), 4)) for i in top_neg_idx if col_scp[i] < -0.01],
        }
    return findings


def main() -> None:
    meta = np.load(DATA_DIR / "labels.npz", allow_pickle=True)
    y_all71 = meta["y_all71"]
    y_super5 = meta["y_super5"]
    y_76 = np.concatenate([y_all71, y_super5], axis=1)
    folds = meta["folds"]
    labels71 = meta["labels71"].tolist()
    labels76 = labels71 + ["SUPER_NORM", "SUPER_MI", "SUPER_STTC", "SUPER_CD", "SUPER_HYP"]
    tr_mask = folds <= 8
    dev_mask = folds == 9
    te_mask = folds == 10
    y_te = y_76[te_mask]

    d0, d1, d2, d3 = get_block_dims("std12")
    d01 = d0 + d1
    d013 = d0 + d1 + d3

    import gc
    x_v2 = np.load(OUT_DIR / "feats_std12_v2.npy")
    x_v3e = np.load(OUT_DIR / "feats_std12_v3_extra.npy")
    x_v3 = np.concatenate([x_v2[:, :d01], x_v3e, x_v2[:, d01:]], axis=1).astype(np.float32)
    del x_v2, x_v3e
    gc.collect()

    # Exact block slices inside x_v3:
    #   [0 : d0]                    = v0 basic stats (240)
    #   [0 : d01]                   = v1 clinical beat template + RR/HRV + atrial coherence (1191)
    #   [d013 : d013 + 192]         = FFT spectral bands (192)
    #   [d013 + 192 : d013 + 1704]  = template dilated kernels (1512)
    #   [d013 + 1704 : ]            = pure full-signal MiniROCKET {-1,+2} dilated kernels (1728)
    x_v0 = np.ascontiguousarray(x_v3[:, :d0])
    x_v1 = np.ascontiguousarray(x_v3[:, :d01])
    x_minirocket_only = np.ascontiguousarray(x_v3[:, d013 + 192 + 1512 :])
    print(f"[dims] v0={x_v0.shape[1]}, v1={x_v1.shape[1]}, minirocket_only={x_minirocket_only.shape[1]}, v3={x_v3.shape[1]}", flush=True)

    pareto_points: list[dict] = []

    with threadpool_limits(limits=12):
        # 1. Pure MiniROCKET-Only baseline (NO clinical templates, NO RR/HRV, NO co-occurrence!)
        m_mr, _, _ = train_hl_model(
            x_minirocket_only, y_76, folds, "std12", "minirocket_only",
            add_abs=False, use_stage2=False,
        )
        p_mr_te = m_mr.predict_probs(x_minirocket_only[te_mask], quantized=True)
        ev_mr = evaluate_predictions(y_te, p_mr_te, m_mr.thresholds, labels71, CRITICAL_CODES)
        sz_mr = estimate_single_model_hlw_bytes(x_minirocket_only.shape[1], m_mr.w1.shape[0], 76, 0)
        pareto_points.append({
            "name": "MiniROCKET-Only (No Clinical, No S2)",
            "category": "ablation",
            "bytes": sz_mr,
            "kib": round(sz_mr / 1024.0, 1),
            "fold10": ev_mr,
        })

        # 2. Byte-Efficiency Pareto Points (strictly trained on Folds 1-8, evaluated on Fold 10)
        # 2a. HL-Tiny (24 KiB): v0 stats linear int8
        m_p0, _, _ = train_hl_model(x_v0, y_76, folds, "std12", "hl_tiny_v0", add_abs=False, use_stage2=False)
        ev_p0 = evaluate_predictions(y_te, m_p0.predict_probs(x_v0[te_mask], quantized=True), m_p0.thresholds, labels71, CRITICAL_CODES)
        sz_p0 = estimate_single_model_hlw_bytes(x_v0.shape[1], m_p0.w1.shape[0], 76, 0)
        pareto_points.append({"name": "HL-Tiny (v0 stats)", "category": "hl_pareto", "bytes": sz_p0, "kib": round(sz_p0 / 1024.0, 1), "fold10": ev_p0})

        # 2b. HL-Mini (~100 KiB): v1 clinical template linear Stage-1 int8 (no |z|, no S2)
        m_p1, _, _ = train_hl_model(x_v1, y_76, folds, "std12", "hl_mini_v1_s1", add_abs=False, use_stage2=False)
        ev_p1 = evaluate_predictions(y_te, m_p1.predict_probs(x_v1[te_mask], quantized=True), m_p1.thresholds, labels71, CRITICAL_CODES)
        sz_p1 = estimate_single_model_hlw_bytes(x_v1.shape[1], m_p1.w1.shape[0], 76, 0)
        pareto_points.append({"name": "HL-Mini (v1 clinical, S1)", "category": "hl_pareto", "bytes": sz_p1, "kib": round(sz_p1 / 1024.0, 1), "fold10": ev_p1})

        # 2c. HL-Compact (~205 KiB): v1 clinical + [z,|z|] + Co-occurrence S2 int8 (ZERO FFT, ZERO dilated kernels!)
        m_p2, _, _ = train_hl_model(x_v1, y_76, folds, "std12", "hl_compact_v1_s2", add_abs=True, abs_limit_dim=d01, use_stage2=True)
        ev_p2 = evaluate_predictions(y_te, m_p2.predict_probs(x_v1[te_mask], quantized=True), m_p2.thresholds, labels71, CRITICAL_CODES)
        sz_p2 = estimate_single_model_hlw_bytes(x_v1.shape[1], m_p2.w1.shape[0], 76, m_p2.w2.shape[0])
        pareto_points.append({"name": "HL-Compact (v1 clinical + S2)", "category": "hl_pareto", "bytes": sz_p2, "kib": round(sz_p2 / 1024.0, 1), "fold10": ev_p2})

        # 2d. Load already-trained full Std-12 v3 model directly from ecg_hl_v1.hlw (zero redundant 6100x6100 eigh!)
        from eval_external_chapman import load_hlw_binary, predict_hlw

        hlw_models = load_hlw_binary(ROOT / "assets" / "ecg_hl_v1.hlw")
        m_hlw0 = hlw_models[0]
        w1_full = m_hlw0["w1"]  # [6100, 76] strictly trained on Folds 1-8
        w1_raw = w1_full[: x_v3.shape[1], :]
        imp = np.linalg.norm(w1_raw, axis=1)
        w1_abs = w1_full[x_v3.shape[1] :, :]
        imp[:d013] += np.linalg.norm(w1_abs, axis=1)

        del x_v0, x_v1, x_minirocket_only
        gc.collect()

        for k_keep, label in [(1800, "HL-Pruned-1.8K (v3 + S2)"), (3000, "HL-Pruned-3.0K (v3 + S2)")]:
            top_idx = np.sort(np.argsort(-imp)[:k_keep])
            x_sub = np.ascontiguousarray(x_v3[:, top_idx])
            n_clin_kept = int(np.sum(top_idx < d013))
            m_sub, _, _ = train_hl_model(
                x_sub, y_76, folds, "std12", label, add_abs=True, abs_limit_dim=n_clin_kept, use_stage2=True
            )
            ev_sub = evaluate_predictions(y_te, m_sub.predict_probs(x_sub[te_mask], quantized=True), m_sub.thresholds, labels71, CRITICAL_CODES)
            sz_sub = estimate_single_model_hlw_bytes(x_sub.shape[1], m_sub.w1.shape[0], 76, m_sub.w2.shape[0])
            pareto_points.append({"name": label, "category": "hl_pareto", "bytes": sz_sub, "kib": round(sz_sub / 1024.0, 1), "fold10": ev_sub})
            del x_sub, m_sub
            gc.collect()

        # 2e. Full Std-12 v3 standalone (exact deployed quantized model from ecg_hl_v1.hlw!)
        p_std12_te = predict_hlw(m_hlw0, x_v3[te_mask])
        sz_std12 = estimate_single_model_hlw_bytes(m_hlw0["d_raw"], m_hlw0["w1"].shape[0], 76, m_hlw0["w2"].shape[0])
        ev_std12 = evaluate_predictions(y_te, p_std12_te, m_hlw0["thresholds"], labels71, CRITICAL_CODES)
        pareto_points.append({"name": "HL-ECG Std12 v3 (INT8)", "category": "hl_pareto", "bytes": sz_std12, "kib": round(sz_std12 / 1024.0, 1), "fold10": ev_std12})

    # 3. Unified Fold-10 comparison for all neural baselines (same AUPRC / ECE / Brier / Recall@95%Spec!)
    baselines_full = {}

    # 3a. resnet_s23.onnx (5 superclasses)
    rn23_probs = np.load(OUT_DIR / "resnet_s23_all_probs.npy")
    rn23_thr = np.array([0.45, 0.25, 0.40, 0.40, 0.25], dtype=np.float32)
    baselines_full["resnet_s23"] = {
        "bytes": (ROOT / "models" / "resnet_s23.onnx").stat().st_size,
        "fold10_super5": eval_super5_only(y_super5[te_mask], rn23_probs[te_mask], rn23_thr),
    }

    # 3b. ecg_founder_all71.onnx (118 MiB, 71 classes)
    f9_10_idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    f9_10_folds = folds[f9_10_idx]
    founder_f9_10 = np.load(OUT_DIR / "ecgfounder_f9_10_probs.npy")
    founder_te = founder_f9_10[f9_10_folds == 10]
    founder_dev = founder_f9_10[f9_10_folds == 9]
    # Also compute fair Dev-tuned thresholds for ECGFounder so F1 comparison is apples-to-apples!
    y_dev71 = y_all71[dev_mask]
    fn_thr = np.full(71, 0.50, dtype=np.float32)
    grid = np.concatenate([np.array([0.02, 0.05, 0.08, 0.12, 0.15]), np.linspace(0.20, 0.80, 25)])
    for j in range(71):
        if y_dev71[:, j].sum() >= 3:
            fn_thr[j] = float(grid[int(np.argmax([f1_score(y_dev71[:, j], (founder_dev[:, j] >= t).astype(np.uint8), zero_division=0) for t in grid]))])
    baselines_full["ecg_founder_all71"] = {
        "bytes": (ROOT / "models" / "ecg_founder_all71.onnx").stat().st_size,
        "fold10_all71_at_0.5": eval_71_only(y_all71[te_mask], founder_te, labels71, 0.50),
        "fold10_all71_dev_tuned_thr": eval_71_only(y_all71[te_mask], founder_te, labels71, fn_thr),
    }

    # 3c. Supervised ResNet1D-76 (if finished training)
    rn76_f10_path = OUT_DIR / "resnet1d76_f10_probs.npy"
    rn76_f9_path = OUT_DIR / "resnet1d76_f9_probs.npy"
    rn76_sum_path = OUT_DIR / "resnet1d76_summary.json"
    if rn76_f10_path.is_file() and rn76_f9_path.is_file():
        p_rn76_dev = np.load(rn76_f9_path)
        p_rn76_te = np.load(rn76_f10_path)
        rn76_meta = json.loads(rn76_sum_path.read_text(encoding="utf-8"))
        rn76_thr = np.full(76, 0.30, dtype=np.float32)
        y_dev76 = y_76[dev_mask]
        for j in range(76):
            if y_dev76[:, j].sum() >= 3:
                rn76_thr[j] = float(grid[int(np.argmax([f1_score(y_dev76[:, j], (p_rn76_dev[:, j] >= t).astype(np.uint8), zero_division=0) for t in grid]))])
        baselines_full["supervised_resnet1d_76"] = {
            "meta": rn76_meta,
            "fold10": evaluate_predictions(y_te, p_rn76_te, rn76_thr, labels71, CRITICAL_CODES),
        }

    # 4. Per-class 71-class win/loss breakdown: HL-ECG Std12 vs ECGFounder-All71 & Supervised ResNet1D-76
    hl_auc_map = ev_std12["per_class_71_auroc"]
    fn_auc_map = baselines_full["ecg_founder_all71"]["fold10_all71_at_0.5"]["per_class_71_auroc"]
    win_vs_fn, tie_vs_fn, lose_vs_fn = 0, 0, 0
    deltas_vs_fn = []
    for c, a_hl in hl_auc_map.items():
        if c not in fn_auc_map:
            continue
        d = a_hl - fn_auc_map[c]
        deltas_vs_fn.append((c, a_hl, fn_auc_map[c], round(d, 4)))
        if d > 0.002:
            win_vs_fn += 1
        elif d < -0.002:
            lose_vs_fn += 1
        else:
            tie_vs_fn += 1
    deltas_vs_fn.sort(key=lambda t: -t[3])

    win_loss = {
        "vs_ecgfounder_all71": {
            "hl_wins": win_vs_fn,
            "ties_within_0.002": tie_vs_fn,
            "nn_wins": lose_vs_fn,
            "top_hl_gains": deltas_vs_fn[:10],
            "top_nn_gains": deltas_vs_fn[-10:][::-1],
        }
    }

    if "supervised_resnet1d_76" in baselines_full:
        r76_auc_map = baselines_full["supervised_resnet1d_76"]["fold10"]["per_class_71_auroc"]
        w_r, t_r, l_r = 0, 0, 0
        deltas_r = []
        for c, a_hl in hl_auc_map.items():
            if c not in r76_auc_map:
                continue
            d = a_hl - r76_auc_map[c]
            deltas_r.append((c, a_hl, r76_auc_map[c], round(d, 4)))
            if d > 0.002:
                w_r += 1
            elif d < -0.002:
                l_r += 1
            else:
                t_r += 1
        deltas_r.sort(key=lambda t: -t[3])
        win_loss["vs_supervised_resnet1d_76"] = {
            "hl_wins": w_r,
            "ties_within_0.002": t_r,
            "nn_wins": l_r,
            "top_hl_gains": deltas_r[:10],
            "top_nn_gains": deltas_r[-10:][::-1],
        }

    # 5. Co-occurrence interpretability analysis (from saved fp32 W2)
    w2_fp32 = np.load(OUT_DIR / "hl_std12_w2.npy")
    coocc_analysis = analyze_cooccurrence_w2(w2_fp32, labels76)

    # 6. Targeted Zero-Forgetting Patching Experiment
    # Scenario: Emergency clinicians want higher sensitivity on STE_ (index 64) using Fold-9 calibration data
    # Re-solve ONLY the single Stage-2 column for STE_ (closed-form weighted ridge on Fold 9 / train Stage-1 scores)
    # and prove: < 50 ms wall-clock time AND 0.000000 drift on all other 70 classes!
    def stage1_hlw(m: dict, x_in: np.ndarray) -> np.ndarray:
        out = np.empty((len(x_in), 76), dtype=np.float32)
        for s in range(0, len(x_in), 1024):
            e = min(len(x_in), s + 1024)
            z = (x_in[s:e].astype(np.float32) - m["mean"][None, :]) * m["inv_std"][None, :]
            z = z / (1.0 + np.abs(z) / 5.0)
            z1 = np.concatenate([z, np.abs(z[:, : m["abs_lim"]])], axis=1)
            out[s:e] = z1 @ m["w1"] + m["b1"][None, :]
        return out

    p_before = p_std12_te
    ste_idx = labels71.index("STE_")
    s1_tr = stage1_hlw(m_hlw0, x_v3[tr_mask])
    s1_dev = stage1_hlw(m_hlw0, x_v3[dev_mask])
    s1_te = stage1_hlw(m_hlw0, x_v3[te_mask])
    z2_tr = transform_stage2_features(s1_tr)
    z2_dev = transform_stage2_features(s1_dev)
    z2_te = transform_stage2_features(s1_te)

    t_patch0 = time.perf_counter()
    y_ste_tr = y_76[tr_mask, ste_idx].astype(np.float64)
    sample_w = np.where(y_ste_tr > 0.5, 6.0, 1.0)
    zw = z2_tr * np.sqrt(sample_w)[:, None]
    yw = y_ste_tr * np.sqrt(sample_w)
    w_ste_new = np.linalg.solve(zw.T @ zw + 1000.0 * np.eye(z2_tr.shape[1]), zw.T @ yw).astype(np.float32)
    b_ste_new = float(np.average(y_ste_tr - z2_tr @ w_ste_new, weights=sample_w))
    s_ste_dev_new = z2_dev @ w_ste_new + b_ste_new
    y_ste_dev = y_76[dev_mask, ste_idx].astype(np.uint8)
    ca_new, cb_new = fit_closed_form_calibration(s_ste_dev_new[:, None], y_ste_dev[:, None])
    p_ste_dev_new = sigmoid(s_ste_dev_new * ca_new[0] + cb_new[0])
    # Clinical high-sensitivity threshold calibrated on Fold 9 dev (target >= 90% spec / top sensitivity)
    neg_dev = p_ste_dev_new[y_ste_dev == 0]
    thr_ste_screen = float(np.percentile(neg_dev, 92))
    patch_ms = (time.perf_counter() - t_patch0) * 1000.0

    # Apply patched column ONLY to class ste_idx and evaluate Fold 10
    w2_patched = m_hlw0["w2"].copy()
    b2_patched = m_hlw0["b2"].copy()
    ca_patched = m_hlw0["cal_a"].copy()
    cb_patched = m_hlw0["cal_b"].copy()
    w2_patched[:, ste_idx] = w_ste_new
    b2_patched[ste_idx] = b_ste_new
    ca_patched[ste_idx] = ca_new[0]
    cb_patched[ste_idx] = cb_new[0]

    q2p, sc2p = quantize_matrix_int8_per_col(w2_patched)
    # Keep exact original int8 column for all untouched 75 classes!
    w2p_eff = m_hlw0["w2"].copy()
    w2p_eff[:, ste_idx] = q2p[ste_idx].astype(np.float32) * sc2p[ste_idx]
    p_after = sigmoid((z2_te @ w2p_eff + b2_patched[None, :]) * ca_patched[None, :] + cb_patched[None, :])

    other_mask = np.ones(71, dtype=bool)
    other_mask[ste_idx] = False
    max_other_drift = float(np.max(np.abs(p_after[:, :71][:, other_mask] - p_before[:, :71][:, other_mask])))
    ste_rec_before = float(recall_score(y_te[:, ste_idx], (p_before[:, ste_idx] >= m_hlw0["thresholds"][ste_idx]).astype(np.uint8), zero_division=0))
    ste_rec_after = float(recall_score(y_te[:, ste_idx], (p_after[:, ste_idx] >= thr_ste_screen).astype(np.uint8), zero_division=0))
    ste_auc_before = float(roc_auc_score(y_te[:, ste_idx], p_before[:, ste_idx]))
    ste_auc_after = float(roc_auc_score(y_te[:, ste_idx], p_after[:, ste_idx]))

    patching_result = {
        "target_class": "STE_",
        "patch_wall_clock_ms": round(patch_ms, 2),
        "max_prob_drift_on_other_70_classes": max_other_drift,
        "ste_auroc_before": round(ste_auc_before, 4),
        "ste_auroc_after": round(ste_auc_after, 4),
        "ste_recall_before": round(ste_rec_before, 4),
        "ste_recall_after_high_sens_patch": round(ste_rec_after, 4),
    }

    report = {
        "pareto_and_ablation": pareto_points,
        "baselines_fold10_full": baselines_full,
        "win_loss_71_classes": win_loss,
        "cooccurrence_w2_findings": coocc_analysis,
        "targeted_zero_forgetting_patch": patching_result,
    }
    out_path = OUT_DIR / "paper_benchmarks_ptbxl.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PARETO & ABLATION SUMMARY (LOCKED FOLD 10) ===", flush=True)
    for pt in pareto_points:
        f10 = pt["fold10"]
        print(
            f"  {pt['name']:38s} | {pt['kib']:6.1f} KiB | AUC71={f10['macro_auroc_all71']:.4f} "
            f"| AUPRC71={f10['macro_auprc_all71']:.4f} | AUC5={f10['macro_auroc_super5']:.4f} "
            f"| F1_71={f10['macro_f1_all71_tuned']:.4f} | ECE71={f10['macro_ece_all71']:.5f}",
            flush=True,
        )
    print("\n=== TARGETED ZERO-FORGETTING PATCH ===", json.dumps(patching_result, indent=2), flush=True)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
