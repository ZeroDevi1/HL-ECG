"""Generate publication-grade vector PDF + 300-DPI PNG figures for the HL-ECG research paper,
incorporating both directly reproduced SOTA architectures (Inception1D, SE-xResNet1D, ResNet1D-76,
deployed ECGFounder-All71 ONNX) and published 2024-2026 foundation/SSM SOTA from ICLR 2026 (arXiv:2509.25095).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_HL = "#0072B2"       # Deep blue - Pure HL-ECG
C_HL_L6 = "#56B4E9"    # Sky blue - Limb-6 HL
C_BLEND = "#009E73"    # Teal green - HL + NN fusion
C_INC = "#7E2F8E"      # Royal purple - Inception1D (reproduced SOTA)
C_SE = "#E69F00"       # Amber - SE-xResNet1D (reproduced SOTA)
C_FOUNDER = "#D55E00"  # Vermilion - ECGFounder-All71
C_MR = "#CC79A7"       # Muted magenta - MiniROCKET-Only
C_LIT = "#4B5563"      # Slate gray - Literature SOTA (ICLR 2026)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[fig] saved {stem}.pdf / .png")


def make_fig1(dev_iters: list[dict], final_f10: dict, bench: dict, sota: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [0.95, 1.28]})

    # --- Panel (a): HL Iterative Trajectory on Fold 9 Dev ---
    iter_map = {d["experiment"]: d["dev_fold9"] for d in dev_iters}
    v3_dev = final_f10["dev_fold9_v3"]["hl_std12_v3_int8"]
    stages = [
        ("Iter 0\nBasic Stats", iter_map["Iter0_v0_stats_linear"]["macro_auroc_all71"], iter_map["Iter0_v0_stats_linear"]["macro_auroc_super5"]),
        ("Iter 1\nClinical Tpl\n+ RR/HRV", iter_map["Iter1_v1_clinical_tpl_abs"]["macro_auroc_all71"], iter_map["Iter1_v1_clinical_tpl_abs"]["macro_auroc_super5"]),
        ("Iter 1b\n+ Co-occ\nStage 2", iter_map["Iter1b_v1_cooccurrence_s2"]["macro_auroc_all71"], iter_map["Iter1b_v1_cooccurrence_s2"]["macro_auroc_super5"]),
        ("Iter 3\n+ FFT &\n{-1,+2} Kernels", iter_map["Iter3_v2_cooccurrence_s2_INT8"]["macro_auroc_all71"], iter_map["Iter3_v2_cooccurrence_s2_INT8"]["macro_auroc_super5"]),
        ("Iter 4 (v3)\n+ Targeted\nHeuristics", v3_dev["macro_auroc_all71"], v3_dev["macro_auroc_super5"]),
    ]
    xs = np.arange(len(stages))
    a71 = [s[1] for s in stages]
    a5 = [s[2] for s in stages]

    ax1.plot(xs, a71, "-o", color=C_HL, lw=2.3, ms=6.5, label="HL-ECG All-71 (Zero NN)")
    ax1.plot(xs, a5, "--s", color=C_HL_L6, lw=1.8, ms=5.5, label="HL-ECG Super-5 (Zero NN)")

    inc_dev = sota["inception1d_sota"]["dev_fold9_auc71"]
    se_dev = sota["se_xresnet1d_sota"]["dev_fold9_auc71"]
    fn_dev = json.loads((OUT_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))["ecg_founder_all71"]["folds"]["fold9_dev"]["macro_auroc_all71"]
    ax1.axhline(se_dev, color=C_SE, ls=":", lw=1.6, label=f"SE-xResNet1D Dev ({se_dev:.4f})")
    ax1.axhline(inc_dev, color=C_INC, ls="--", lw=1.3, alpha=0.85, label=f"Inception1D Dev ({inc_dev:.4f})")
    ax1.axhline(fn_dev, color=C_FOUNDER, ls="-.", lw=1.3, label=f"ECGFounder ONNX ({fn_dev:.4f})")

    for i, val in enumerate(a71):
        offs_y = -15 if i == 0 else (9 if i >= 2 else -15)
        ax1.annotate(f"{val:.4f}", (xs[i], val), xytext=(0, offs_y), textcoords="offset points",
                     ha="center", fontsize=7.8, fontweight="bold", color=C_HL)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([s[0] for s in stages], fontsize=7.6)
    ax1.set_ylabel("Macro AUROC (PTB-XL Fold 9 Dev)")
    ax1.set_ylim(0.855, 0.950)
    ax1.set_title("(a) Heuristic Learning Iterative Trajectory")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.2)

    # --- Panel (b): Byte-Efficiency Pareto Frontier vs. 2021-2026 SOTA Landscape (PTB-XL Fold 10) ---
    pareto = [p for p in bench["pareto_and_ablation"] if p["category"] == "hl_pareto"]
    pareto.sort(key=lambda p: p["kib"])
    pkib = [p["kib"] for p in pareto]
    pauc = [p["fold10"]["macro_auroc_all71"] for p in pareto]

    ax2.plot(pkib, pauc, "-o", color=C_HL, lw=2.4, ms=6.5, zorder=6, label="Pure-Code HL-ECG Pareto (INT8, Zero NN)")
    ax2.fill_between(pkib, 0.840, pauc, color=C_HL, alpha=0.06)

    hl_ann = {
        0: ("21 KiB\n(v0)", (8, -2), "left"),
        1: ("99 KiB\n(0.9171)", (-8, 7), "right"),
        3: ("262 KiB\n(0.9265)", (0, 10), "center"),
        5: ("509 KiB", (7, -11), "left"),
    }
    for idx, (txt, offs, ha) in hl_ann.items():
        ax2.annotate(txt, (pkib[idx], pauc[idx]), xytext=offs, textcoords="offset points",
                     ha=ha, fontsize=7.2, color=C_HL, fontweight="bold")

    # MiniROCKET-only ablation
    mr = next(p for p in bench["pareto_and_ablation"] if p["category"] == "ablation")
    ax2.scatter([mr["kib"]], [mr["fold10"]["macro_auroc_all71"]], marker="^", s=65, color=C_MR, zorder=6,
                label=f"MiniROCKET-Only ({mr['kib']:.0f} KiB, {mr['fold10']['macro_auroc_all71']:.4f})")

    # Directly reproduced SOTA deep architectures (filled markers)
    inc_kib = sota["inception1d_sota"]["fp32_bytes"] / 1024.0
    inc_auc = sota["inception1d_sota"]["locked_fold10"]["macro_auroc_all71"]
    se_kib = sota["se_xresnet1d_sota"]["fp32_bytes"] / 1024.0
    se_auc = sota["se_xresnet1d_sota"]["locked_fold10"]["macro_auroc_all71"]
    fn_kib = bench["baselines_fold10_full"]["ecg_founder_all71"]["bytes"] / 1024.0
    fn_auc = bench["baselines_fold10_full"]["ecg_founder_all71"]["fold10_all71_at_0.5"]["macro_auroc_all71"]

    ax2.scatter([inc_kib], [inc_auc], marker="s", s=72, color=C_INC, edgecolor="black", lw=0.6, zorder=7,
                label=f"Inception1D (reprod., 4.2 MiB, {inc_auc:.4f})")
    ax2.scatter([se_kib], [se_auc], marker="s", s=72, color=C_SE, edgecolor="black", lw=0.6, zorder=7,
                label=f"SE-xResNet1D (reprod., 10.2 MiB, {se_auc:.4f})")
    ax2.scatter([fn_kib], [fn_auc], marker="X", s=82, color=C_FOUNDER, edgecolor="black", lw=0.6, zorder=7,
                label=f"ECGFounder ONNX (118 MiB, {fn_auc:.4f})")

    # HL + Inception1D hybrid fusion (4.7 MiB total, zero pretraining!)
    bl_inc = sota["hl_plus_inception1d_blend"]["fold10_auc71"]
    ax2.scatter([inc_kib + 509.0], [bl_inc], marker="*", s=140, color=C_BLEND, edgecolor="black", lw=0.5, zorder=8,
                label=f"HL + Inception1D Blend (4.7 MiB, {bl_inc:.4f})")
    ax2.annotate(f"HL+Inc1D\n({bl_inc:.4f})", (inc_kib + 509.0, bl_inc), xytext=(-9, -2),
                 textcoords="offset points", ha="right", va="center", fontsize=7.2, color="#006B4E", fontweight="bold")

    # Published ICLR 2026 Foundation & SSM SOTA (hollow markers, FP32 size = params * 4 bytes)
    # Verified verbatim from Al-Masud et al., ICLR 2026 (arXiv:2509.25095v2, Table 2 & Table 3)
    lit_models = [
        ("S4 (2.2M)", 2.2e6 * 4 / 1024.0, 0.941, (-2, 8), "center"),
        ("ECG-CPC\n(3.8M, 10.7M pre)", 3.8e6 * 4 / 1024.0, 0.949, (8, -2), "left"),
        ("ECGFounder FT\n(33.8M)", 33.8e6 * 4 / 1024.0, 0.934, (-9, -6), "right"),
        ("ECG-JEPA\n(87.2M)", 87.2e6 * 4 / 1024.0, 0.940, (-8, 8), "right"),
        ("ECG-FM\n(93.9M)", 93.9e6 * 4 / 1024.0, 0.927, (-8, -5), "right"),
        ("HuBERT-ECG\n(97.2M, 9.1M pre)", 97.2e6 * 4 / 1024.0, 0.915, (-8, -7), "right"),
        ("ST-MEM\n(90.3M)", 90.3e6 * 4 / 1024.0, 0.908, (-8, -13), "right"),
    ]
    lx = [m[1] for m in lit_models]
    ly = [m[2] for m in lit_models]
    ax2.scatter(lx, ly, marker="o", s=58, facecolors="white", edgecolors=C_LIT, lw=1.4, zorder=6,
                label="ICLR 2026 Literature SOTA (FP32, fine-tuned)")
    for txt, xval, yval, offs, ha in lit_models:
        ax2.annotate(txt, (xval, yval), xytext=offs, textcoords="offset points",
                     ha=ha, fontsize=6.6, color="#374151")

    ax2.set_xscale("log")
    ax2.set_xlim(14, 900000)
    ax2.set_ylim(0.845, 0.959)
    ax2.set_xlabel("Model Artifact Size (KiB, log scale; FP32 for NN/FM, INT8 for HL)")
    ax2.set_ylabel("All-71 Macro AUROC (PTB-XL Fold 10)")
    ax2.set_title("(b) Byte-Efficiency vs. 2026 Deep Learning & Foundation SOTA")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.7)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig1_hl_evolution_and_pareto")


def make_fig2(final_f10: dict, bench: dict, sota: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.05, 1.15]})

    hl_map = final_f10["locked_fold10_final"]["hl_std12_v3_int8"]["per_class_71_auroc"]
    inc_map = sota["inception1d_sota"]["locked_fold10"]["per_class_71_auroc"]
    se_map = sota["se_xresnet1d_sota"]["locked_fold10"]["per_class_71_auroc"]
    fn_map = bench["baselines_fold10_full"]["ecg_founder_all71"]["fold10_all71_at_0.5"]["per_class_71_auroc"]

    # Panel (a): Per-class delta vs directly reproduced SOTA SE-xResNet1D (same 0.9250 macro AUROC!)
    common = sorted([(c, hl_map[c] - se_map[c]) for c in hl_map if c in se_map], key=lambda t: -t[1])
    ys = np.arange(len(common))
    vals = [t[1] for t in common]
    colors = [C_HL if v > 0.002 else (C_SE if v < -0.002 else "#6B7280") for v in vals]
    w_cnt = sum(1 for v in vals if v > 0.002)
    l_cnt = sum(1 for v in vals if v < -0.002)
    t_cnt = len(vals) - w_cnt - l_cnt

    ax1.bar(ys, vals, color=colors, width=0.82, edgecolor="none")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlim(-1, len(common))
    ax1.set_ylim(-0.22, 0.30)
    ax1.set_xlabel("71 PTB-XL SCP Classes (sorted by AUROC difference)")
    ax1.set_ylabel("AUROC Difference (HL-ECG − SE-xResNet1D)")
    ax1.set_title(f"(a) Per-Class vs. SE-xResNet1D (Both 0.9250: {w_cnt}W / {t_cnt}T / {l_cnt}L)")

    for idx in (0, 1, 2, 3):
        code, dv = common[idx]
        ax1.annotate(f"{code} (+{dv:.2f})", (idx, dv), xytext=(idx + 4 + idx * 1.5, dv + 0.006 - 0.01 * idx),
                     fontsize=7.2, color="#004D7A", fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#7F9CB0", lw=0.7))
    bot_pos = [
        (len(common) - 3, common[-3], (36, -0.10)),
        (len(common) - 2, common[-2], (36, -0.15)),
        (len(common) - 1, common[-1], (36, -0.20)),
    ]
    for idx, (code, dv), (tx, ty) in bot_pos:
        ax1.annotate(f"{code} ({dv:.2f})", (idx, dv), xytext=(tx, ty),
                     fontsize=7.2, color="#9C6500", fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#C9A25B", lw=0.7))

    p1 = mpatches.Patch(color=C_HL, label="HL-ECG wins (> +0.002)")
    p2 = mpatches.Patch(color=C_SE, label="SE-xResNet1D wins (< −0.002)")
    ax1.legend(handles=[p1, p2], loc="upper right", frameon=True, framealpha=0.94)

    # Panel (b): Critical Clinical Pathologies comparing HL-Std12, HL-Limb6, Inception1D, SE-xResNet1D, ECGFounder
    crit = ["AFIB", "3AVB", "CLBBB", "CRBBB", "AMI", "IMI", "ASMI", "STD_", "WPW", "LNGQT", "PACE", "PVC"]
    l6_map = final_f10["locked_fold10_final"]["hl_limb6_v3_int8"]["per_class_71_auroc"]
    x = np.arange(len(crit))
    w = 0.16

    ax2.bar(x - 2 * w, [hl_map[c] for c in crit], width=w, color=C_HL, label="HL-Std12 (0.5 MiB)")
    ax2.bar(x - 1 * w, [l6_map[c] for c in crit], width=w, color=C_HL_L6, label="HL-Limb6 (6-Lead)")
    ax2.bar(x + 0 * w, [inc_map[c] for c in crit], width=w, color=C_INC, label="Inception1D (4.2 MiB)")
    ax2.bar(x + 1 * w, [se_map[c] for c in crit], width=w, color=C_SE, label="SE-xResNet1D (10.2 MiB)")
    ax2.bar(x + 2 * w, [fn_map[c] for c in crit], width=w, color=C_FOUNDER, label="ECGFounder (118 MiB)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(crit, rotation=32, ha="right", fontsize=8)
    ax2.set_ylim(0.70, 1.09)
    ax2.set_ylabel("AUROC (Locked Fold 10)")
    ax2.set_title("(b) Critical Clinical Conditions & Limb-6 Degradation")
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=6.9)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig2_critical_and_71class_profile")


def make_fig3(ext: dict, sota: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [0.98, 1.24]})

    # --- Panel (a): Learned Electrophysiological Co-occurrence Matrix W2 ---
    labels71 = json.loads((ROOT / "assets" / "labels_all71.json").read_text(encoding="utf-8"))["labels"]
    w2 = np.load(OUT_DIR / "hl_std12_w2.npy")
    w_eff = w2[:76, :] + w2[76:152, :]
    sel = ["NORM", "SR", "AFIB", "AFLT", "1AVB", "CLBBB", "CRBBB", "WPW", "IMI", "AMI", "STD_", "LVH"]
    idx = [labels71.index(c) for c in sel]
    sub = w_eff[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub, np.nan)

    vmax = 0.16
    im = ax1.imshow(sub, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(sel)))
    ax1.set_yticks(np.arange(len(sel)))
    ax1.set_xticklabels(sel, rotation=40, ha="right", fontsize=7.8)
    ax1.set_yticklabels(sel, fontsize=7.8)
    ax1.set_xlabel("Target Class j (Verified Output)")
    ax1.set_ylabel("Source Class i (Stage-1 Evidence)")
    ax1.set_title("(a) Learned Stage-2 Co-occurrence Matrix (Off-Diagonal)")
    ax1.grid(False)

    for r in range(len(sel)):
        for c in range(len(sel)):
            if r == c:
                ax1.text(c, r, "—", ha="center", va="center", fontsize=7.5, color="#888888")
            else:
                val = sub[r, c]
                if abs(val) >= 0.03:
                    txt_col = "white" if abs(val) > 0.095 else "#111111"
                    ax1.text(c, r, f"{val:+.2f}", ha="center", va="center", fontsize=6.6, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
    cbar.set_label("Interaction Weight", fontsize=8)

    # --- Panel (b): Zero-Shot External Chinese Hospital Generalization (N = 4,000) ---
    ext_tasks = ["Macro(22)", "AFIB", "STACH", "CRBBB", "LVH", "RVH", "PVC", "PAC", "SVTAC", "LVOLT", "INVT", "AFLT", "CLBBB"]
    def vals_from(d: dict) -> list[float]:
        return [d["macro_auroc_shared_scp"]] + [d["per_class_auroc"][c] for c in ext_tasks[1:]]

    inc_ext = sota["inception1d_sota"]["external_chapman_zero_shot"]
    se_ext = sota["se_xresnet1d_sota"]["external_chapman_zero_shot"]

    x = np.arange(len(ext_tasks))
    w = 0.145
    ax2.bar(x - 2.5 * w, vals_from(ext["hl_std12_v3_int8"]), width=w, color=C_HL, label=f"HL-Std12 ({ext['hl_std12_v3_int8']['macro_auroc_shared_scp']:.4f})")
    ax2.bar(x - 1.5 * w, vals_from(ext["hl_limb6_v3_int8"]), width=w, color=C_HL_L6, label=f"HL-Limb6 ({ext['hl_limb6_v3_int8']['macro_auroc_shared_scp']:.4f})")
    ax2.bar(x - 0.5 * w, vals_from(inc_ext), width=w, color=C_INC, label=f"Inception1D ({inc_ext['macro_auroc_shared_scp']:.4f})")
    ax2.bar(x + 0.5 * w, vals_from(se_ext), width=w, color=C_SE, label=f"SE-xResNet1D ({se_ext['macro_auroc_shared_scp']:.4f})")
    ax2.bar(x + 1.5 * w, vals_from(ext["ecg_founder_all71"]), width=w, color=C_FOUNDER, label=f"ECGFounder ({ext['ecg_founder_all71']['macro_auroc_shared_scp']:.4f})")
    ax2.bar(x + 2.5 * w, vals_from(ext["hl_plus_ecgfounder_logit"]), width=w, color=C_BLEND, label=f"HL+Founder ({ext['hl_plus_ecgfounder_logit']['macro_auroc_shared_scp']:.4f})")

    ax2.axvline(0.5, color="#444444", ls="--", lw=0.9, alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ext_tasks, rotation=34, ha="right", fontsize=7.8)
    ax2.set_ylim(0.62, 1.11)
    ax2.set_ylabel("Zero-Shot External AUROC (N = 4,000)")
    ax2.set_title("(b) External Zero-Shot Generalization (Chapman-Shaoxing + Ningbo)")
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=6.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_cooccurrence_and_external")


def make_fig4(final_f10: dict, bench: dict, ext: dict, sota: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.12, 1.02]})

    # --- Panel (a): Long-Tail Macro AUPRC Across Both Cohorts ---
    models = [
        ("HL-Std12\n(0.5 MiB)", C_HL,
         final_f10["locked_fold10_final"]["hl_std12_v3_int8"]["macro_auprc_all71"],
         ext["hl_std12_v3_int8"]["macro_auprc_shared_scp"]),
        ("HL-Limb6\n(0.26 MiB)", C_HL_L6,
         final_f10["locked_fold10_final"]["hl_limb6_v3_int8"]["macro_auprc_all71"],
         ext["hl_limb6_v3_int8"]["macro_auprc_shared_scp"]),
        ("Inception1D\n(4.2 MiB)", C_INC,
         sota["inception1d_sota"]["locked_fold10"]["macro_auprc_all71"],
         sota["inception1d_sota"]["external_chapman_zero_shot"]["macro_auprc_shared_scp"]),
        ("SE-xResNet\n(10.2 MiB)", C_SE,
         sota["se_xresnet1d_sota"]["locked_fold10"]["macro_auprc_all71"],
         sota["se_xresnet1d_sota"]["external_chapman_zero_shot"]["macro_auprc_shared_scp"]),
        ("ECGFounder\n(118 MiB)", C_FOUNDER,
         bench["baselines_fold10_full"]["ecg_founder_all71"]["fold10_all71_at_0.5"]["macro_auprc_all71"],
         ext["ecg_founder_all71"]["macro_auprc_shared_scp"]),
        ("HL+SE-xRN\n(Blend)", C_BLEND,
         sota["hl_plus_se_xresnet1d_blend"]["fold10_auprc71"],
         sota["hl_plus_se_xresnet1d_blend"]["ext22_auprc"]),
    ]

    x = np.arange(len(models))
    w = 0.36
    b1 = ax1.bar(x - w / 2, [m[2] for m in models], width=w, color=[m[1] for m in models], edgecolor="black", lw=0.4, label="PTB-XL Fold 10 (All-71 AUPRC)")
    b2 = ax1.bar(x + w / 2, [m[3] for m in models], width=w, color=[m[1] for m in models], alpha=0.48, hatch="//", edgecolor="black", lw=0.4, label="External Chinese Hospitals (22-Class AUPRC)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=7.6)
    ax1.set_ylim(0.0, 0.48)
    ax1.set_ylabel("Macro AUPRC (Higher is Better)")
    ax1.set_title("(a) Long-Tail Precision-Recall Across Cohorts")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4)

    # --- Panel (b): On-Device Deployment Efficiency ---
    rt_models = [
        ("HL-Limb6\n(Pure Kotlin)", 6.20, 0.26, C_HL_L6, "Zero runtime"),
        ("HL-Std12\n(Pure Kotlin)", 11.69, 0.50, C_HL, "Zero runtime"),
        ("Inception1D\n(PyTorch CPU)", sota["inception1d_sota"]["cpu_single_ms"], 4.16, C_INC, "PyTorch/ORT"),
        ("SE-xResNet1D\n(PyTorch CPU)", sota["se_xresnet1d_sota"]["cpu_single_ms"], 10.15, C_SE, "PyTorch/ORT"),
        ("ECGFounder\n(ORT CPU)", 83.66, 118.0, C_FOUNDER, "ONNX Runtime"),
    ]
    y_pos = np.arange(len(rt_models))
    bars = ax2.barh(y_pos, [r[1] for r in rt_models], color=[r[3] for r in rt_models], height=0.52, edgecolor="black", lw=0.5)
    for bar, r in zip(bars, rt_models):
        ax2.text(bar.get_width() + 2.0, bar.get_y() + bar.get_height() / 2,
                 f"{r[1]:.1f} ms | {r[2]:.2f} MiB ({r[4]})",
                 va="center", fontsize=7.4, fontweight="bold", color="#222222")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rt_models], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 185)
    ax2.set_xlabel("Single-ECG CPU Inference Latency (ms)")
    ax2.set_title("(b) Edge Runtime Footprint (71-Class Models)")
    ax2.text(0.97, 0.95, "Python ↔ Kotlin Parity\nMax |Δp| = 3.0 × 10⁻⁶\n(8 Fold-10 golden ECGs)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F7FC", edgecolor=C_HL, lw=0.9))

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_auprc_and_edge_runtime")


def main() -> None:
    dev_iters = json.loads((OUT_DIR / "hl_dev_iterations_v2.json").read_text(encoding="utf-8"))
    final_f10 = json.loads((OUT_DIR / "final_fold10_report.json").read_text(encoding="utf-8"))
    bench = json.loads((OUT_DIR / "paper_benchmarks_ptbxl.json").read_text(encoding="utf-8"))
    ext = json.loads((OUT_DIR / "external_chapman_zero_shot.json").read_text(encoding="utf-8"))
    sota = json.loads((OUT_DIR / "sota_baselines_report.json").read_text(encoding="utf-8"))

    make_fig1(dev_iters, final_f10, bench, sota)
    make_fig2(final_f10, bench, sota)
    make_fig3(ext, sota)
    make_fig4(final_f10, bench, ext, sota)
    print("[done] All 4 SOTA-upgraded publication figures generated under", FIG_DIR)


if __name__ == "__main__":
    main()
