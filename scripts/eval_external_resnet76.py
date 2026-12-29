"""Evaluate trained Supervised ResNet1D-76 checkpoint zero-shot on Chapman-Shaoxing-Ningbo external cohort."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from train_supervised_resnet76 import ResNet1D76

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
LABELS71_PATH = ROOT / "assets" / "labels_all71.json"

EXT_TASK_NAMES = [
    ("AFIB", "AFIB"), ("AFLT", "AFLT"), ("SR", "SR"), ("SBRAD", "SBRAD"),
    ("STACH", "STACH"), ("SARRH", "SARRH"), ("1AVB", "1AVB"), ("2AVB", "2AVB"),
    ("3AVB", "3AVB"), ("CLBBB", "CLBBB"), ("CRBBB", "CRBBB"), ("IVCD", "IVCD"),
    ("LVH", "LVH"), ("RVH", "RVH"), ("LVOLT", "LVOLT"), ("PVC", "PVC"),
    ("PAC", "PAC"), ("WPW", "WPW"), ("LNGQT", "LNGQT"), ("STD_", "STD_"),
    ("STE_", "STE_"), ("INVT", "INVT"), ("TAB_", "TAB_"), ("QWAVE", "QWAVE"),
    ("SVTAC", "SVTAC"), ("BIGU", "BIGU"), ("SUPER_MI", "SUPER_MI"), ("SUPER_STTC", "SUPER_STTC"),
]


def recall_at_spec95(yt: np.ndarray, yp: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(yt, yp)
    m = fpr <= 0.05 + 1e-12
    return float(np.max(tpr[m])) if np.any(m) else 0.0


def main() -> None:
    ckpt = torch.load(OUT_DIR / "resnet1d76_ptbxl.pt", map_location="cpu", weights_only=False)
    model = ResNet1D76(in_leads=12, n_classes=76, base=64)
    model.load_state_dict(ckpt["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    mean = ckpt["mean"].astype(np.float32)
    std = ckpt["std"].astype(np.float32)
    sig100 = np.load(OUT_DIR / "ext_chapman_sig100.npy", mmap_mode="r")
    y_ext = np.load(OUT_DIR / "ext_chapman_y.npy")
    n = len(sig100)

    probs = np.empty((n, 76), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, 256):
            e = min(n, s + 256)
            xb = (np.array(sig100[s:e], dtype=np.float32) - mean) / std
            logits = model(torch.from_numpy(xb).to(device))
            probs[s:e] = torch.sigmoid(logits).cpu().numpy()

    np.save(OUT_DIR / "ext_chapman_p_resnet76.npy", probs)

    labels71 = json.loads(LABELS71_PATH.read_text(encoding="utf-8"))["labels"]
    l2i = {c: i for i, c in enumerate(labels71)}
    l2i.update({"SUPER_NORM": 71, "SUPER_MI": 72, "SUPER_STTC": 73, "SUPER_CD": 74, "SUPER_HYP": 75})

    per_auc, per_ap, per_r95 = {}, {}, {}
    for ti, (tname, ptb_code) in enumerate(EXT_TASK_NAMES):
        yt = y_ext[:, ti]
        if yt.sum() < 10 or yt.sum() == len(yt):
            continue
        yp = probs[:, l2i[ptb_code]]
        per_auc[tname] = round(float(roc_auc_score(yt, yp)), 4)
        per_ap[tname] = round(float(average_precision_score(yt, yp)), 4)
        per_r95[tname] = round(recall_at_spec95(yt, yp), 4)

    scp_auc = [v for k, v in per_auc.items() if not k.startswith("SUPER_")]
    scp_ap = [v for k, v in per_ap.items() if not k.startswith("SUPER_")]
    rn76_res = {
        "model": "Supervised ResNet1D-76 (PTB-XL F1-8, 7.6 MiB)",
        "n_tasks_evaluated": len(scp_auc),
        "macro_auroc_shared_scp": round(float(np.mean(scp_auc)), 4),
        "macro_auprc_shared_scp": round(float(np.mean(scp_ap)), 4),
        "macro_auroc_all_mapped": round(float(np.mean(list(per_auc.values()))), 4),
        "per_class_auroc": per_auc,
        "per_class_auprc": per_ap,
        "per_class_recall_at_spec95": per_r95,
    }

    ext_json_path = OUT_DIR / "external_chapman_zero_shot.json"
    ext_data = json.loads(ext_json_path.read_text(encoding="utf-8"))
    ext_data["supervised_resnet1d_76"] = rn76_res
    ext_json_path.write_text(json.dumps(ext_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[ext-rn76] Shared({rn76_res['n_tasks_evaluated']}) Macro AUROC={rn76_res['macro_auroc_shared_scp']:.4f} "
        f"| AUPRC={rn76_res['macro_auprc_shared_scp']:.4f} | AFIB={per_auc.get('AFIB',0):.4f} "
        f"3AVB={per_auc.get('3AVB',0):.4f} CLBBB={per_auc.get('CLBBB',0):.4f} "
        f"CRBBB={per_auc.get('CRBBB',0):.4f} MI={per_auc.get('SUPER_MI',0):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
