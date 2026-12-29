"""Train and evaluate two genuine SOTA supervised 1D ECG deep learning architectures
on the EXACT same PTB-XL Folds 1-8 -> Fold 9 (dev) -> Locked Fold 10 (test) split,
plus zero-shot external validation on the EXACT same 4,000 Chinese hospital ECGs
(PhysioNet Chapman-Shaoxing + Ningbo):

  1. Inception1D (InceptionTime-1D, Strodthoff et al. IEEE JBHI 2021 #1 CNN on PTB-XL All-71)
  2. SE-xResNet1D (Multi-scale Squeeze-and-Excitation xResNet1D, PhysioNet Challenge SOTA backbone)

Runs cleanly in root `.venv` (PyTorch fp32 on NVIDIA RTX 5060) with zero-RAM mmap loading.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
OUT_DIR = ROOT / "results"
LABELS71_PATH = ROOT / "assets" / "labels_all71.json"

CRITICAL_CODES = [
    "AFIB", "AFLT", "3AVB", "2AVB", "CLBBB", "CRBBB",
    "AMI", "IMI", "ASMI", "STE_", "STD_", "WPW", "LNGQT", "PACE", "PVC",
]

EXT_TASK_NAMES = [
    ("AFIB", "AFIB"), ("AFLT", "AFLT"), ("SR", "SR"), ("SBRAD", "SBRAD"),
    ("STACH", "STACH"), ("SARRH", "SARRH"), ("1AVB", "1AVB"), ("2AVB", "2AVB"),
    ("3AVB", "3AVB"), ("CLBBB", "CLBBB"), ("CRBBB", "CRBBB"), ("IVCD", "IVCD"),
    ("LVH", "LVH"), ("RVH", "RVH"), ("LVOLT", "LVOLT"), ("PVC", "PVC"),
    ("PAC", "PAC"), ("WPW", "WPW"), ("LNGQT", "LNGQT"), ("STD_", "STD_"),
    ("STE_", "STE_"), ("INVT", "INVT"), ("TAB_", "TAB_"), ("QWAVE", "QWAVE"),
    ("SVTAC", "SVTAC"), ("BIGU", "BIGU"), ("SUPER_MI", "SUPER_MI"), ("SUPER_STTC", "SUPER_STTC"),
]


# =============================================================================
# SOTA Architecture 1: Inception1D (InceptionTime-1D, Strodthoff JBHI 2021)
# =============================================================================
class InceptionBlock1D(nn.Module):
    def __init__(self, c_in: int, nb_filters: int = 32, bottleneck: int = 32, ks: tuple[int, ...] = (9, 19, 39)):
        super().__init__()
        self.use_bn = c_in > 1
        self.bottleneck = nn.Conv1d(c_in, bottleneck, kernel_size=1, bias=False) if self.use_bn else nn.Identity()
        b_in = bottleneck if self.use_bn else c_in
        self.convs = nn.ModuleList([
            nn.Conv1d(b_in, nb_filters, kernel_size=k, padding=k // 2, bias=False)
            for k in ks
        ])
        self.pool_conv = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(c_in, nb_filters, kernel_size=1, bias=False),
        )
        c_out = nb_filters * (len(ks) + 1)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.bottleneck(x)
        outs = [conv(xb) for conv in self.convs]
        outs.append(self.pool_conv(x))
        return self.act(self.bn(torch.cat(outs, dim=1)))


class Inception1D(nn.Module):
    """Exact 6-block InceptionTime-1D with residual shortcuts every 3 blocks + ConcatPool head."""

    def __init__(self, in_leads: int = 12, n_classes: int = 76, nb_filters: int = 48, depth: int = 6):
        super().__init__()
        c_mid = nb_filters * 4
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        c_cur = in_leads
        for d in range(depth):
            self.blocks.append(InceptionBlock1D(c_cur, nb_filters=nb_filters, bottleneck=nb_filters))
            if d % 3 == 2:
                sc_in = in_leads if d == 2 else c_mid
                self.shortcuts.append(nn.Sequential(
                    nn.Conv1d(sc_in, c_mid, kernel_size=1, bias=False),
                    nn.BatchNorm1d(c_mid),
                ))
            c_cur = c_mid
        self.act = nn.ReLU(inplace=True)
        self.head = nn.Sequential(
            nn.BatchNorm1d(c_mid * 2),
            nn.Dropout(0.3),
            nn.Linear(c_mid * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        res = x
        sc_i = 0
        for d, blk in enumerate(self.blocks):
            h = blk(h)
            if d % 3 == 2:
                h = self.act(h + self.shortcuts[sc_i](res))
                res = h
                sc_i += 1
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled)


# =============================================================================
# SOTA Architecture 2: SE-xResNet1D (Squeeze-and-Excitation Multi-Scale ResNet1D)
# =============================================================================
class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(ch, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1)
        return x * w


class SEResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 7, stride: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.se = SEBlock1D(c_out)
        if stride != 1:
            self.skip = nn.Sequential(
                nn.AvgPool1d(kernel_size=2, stride=stride, ceil_mode=True),
                nn.Conv1d(c_in, c_out, 1, bias=False),
                nn.BatchNorm1d(c_out),
            )
        elif c_in != c_out:
            self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, bias=False), nn.BatchNorm1d(c_out))
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return self.act(h + self.skip(x))


class SExResNet1D(nn.Module):
    """xResNet1D stem (3 stacked convs) + 4 SE-ResNet stages + ConcatPool head (PhysioNet SOTA design)."""

    def __init__(self, in_leads: int = 12, n_classes: int = 76, base: int = 64):
        super().__init__()
        # xResNet multi-layer stem
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, base // 2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(base // 2),
            nn.SiLU(inplace=True),
            nn.Conv1d(base // 2, base // 2, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(base // 2),
            nn.SiLU(inplace=True),
            nn.Conv1d(base // 2, base, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(base),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(SEResBlock1D(base, base, 9, 1), SEResBlock1D(base, base, 9, 1))
        self.layer2 = nn.Sequential(SEResBlock1D(base, base * 2, 7, 2), SEResBlock1D(base * 2, base * 2, 7, 1))
        self.layer3 = nn.Sequential(SEResBlock1D(base * 2, base * 3, 5, 2), SEResBlock1D(base * 3, base * 3, 5, 1))
        self.layer4 = nn.Sequential(SEResBlock1D(base * 3, base * 4, 5, 2), SEResBlock1D(base * 4, base * 4, 5, 1))
        self.head = nn.Sequential(
            nn.BatchNorm1d(base * 8),
            nn.Dropout(0.3),
            nn.Linear(base * 8, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        return self.head(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1))


def compute_ece_1d(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def recall_at_spec95(yt: np.ndarray, yp: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(yt, yp)
    m = fpr <= 0.05 + 1e-12
    return float(np.max(tpr[m])) if np.any(m) else 0.0


def eval_ptbxl_full(y_true: np.ndarray, p_dev: np.ndarray, y_dev: np.ndarray, p_te: np.ndarray, labels71: list[str]) -> dict:
    # Tune F1 thresholds strictly on Fold 9 Dev
    grid = np.concatenate([np.array([0.02, 0.05, 0.08, 0.12, 0.15]), np.linspace(0.20, 0.80, 25)])
    thrs = np.full(76, 0.30, dtype=np.float32)
    for j in range(76):
        if y_dev[:, j].sum() >= 3:
            thrs[j] = float(grid[int(np.argmax([f1_score(y_dev[:, j], (p_dev[:, j] >= t).astype(np.uint8), zero_division=0) for t in grid]))])

    aucs71, aps71, eces71, f1s71 = [], [], [], []
    per71 = {}
    for j in range(71):
        yt, yp = y_true[:, j], p_te[:, j]
        eces71.append(compute_ece_1d(yt, yp))
        if yt.min() != yt.max():
            a = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aucs71.append(a)
            aps71.append(ap)
            per71[labels71[j]] = round(a, 4)
            f1s71.append(float(f1_score(yt, (yp >= thrs[j]).astype(np.uint8), zero_division=0)))

    aucs5 = [float(roc_auc_score(y_true[:, 71 + j], p_te[:, 71 + j])) for j in range(5)]
    aps5 = [float(average_precision_score(y_true[:, 71 + j], p_te[:, 71 + j])) for j in range(5)]
    f1s5 = [float(f1_score(y_true[:, 71 + j], (p_te[:, 71 + j] >= thrs[71 + j]).astype(np.uint8), zero_division=0)) for j in range(5)]
    l2i = {c: i for i, c in enumerate(labels71)}
    return {
        "macro_auroc_all71": round(float(np.mean(aucs71)), 4),
        "macro_auprc_all71": round(float(np.mean(aps71)), 4),
        "macro_f1_all71": round(float(np.mean(f1s71)), 4),
        "macro_ece_all71": round(float(np.mean(eces71)), 5),
        "macro_auroc_super5": round(float(np.mean(aucs5)), 4),
        "macro_auprc_super5": round(float(np.mean(aps5)), 4),
        "macro_f1_super5": round(float(np.mean(f1s5)), 4),
        "critical_auroc": {c: per71[c] for c in CRITICAL_CODES if c in per71},
        "critical_recall_at_spec95": {
            c: round(recall_at_spec95(y_true[:, l2i[c]], p_te[:, l2i[c]]), 4)
            for c in CRITICAL_CODES if y_true[:, l2i[c]].sum() > 0
        },
        "per_class_71_auroc": per71,
    }


def eval_external_zero_shot(model: nn.Module, mean: np.ndarray, std: np.ndarray, device: torch.device, labels71: list[str]) -> tuple[dict, np.ndarray]:
    sig_ext = np.load(OUT_DIR / "ext_chapman_sig100.npy", mmap_mode="r")
    y_ext = np.load(OUT_DIR / "ext_chapman_y.npy")
    n = len(sig_ext)
    probs = np.empty((n, 76), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, n, 256):
            e = min(n, s + 256)
            xb = (np.array(sig_ext[s:e], dtype=np.float32) - mean) / std
            probs[s:e] = torch.sigmoid(model(torch.from_numpy(xb).to(device))).cpu().numpy()

    l2i = {c: i for i, c in enumerate(labels71)}
    l2i.update({"SUPER_NORM": 71, "SUPER_MI": 72, "SUPER_STTC": 73, "SUPER_CD": 74, "SUPER_HYP": 75})
    per_auc, per_ap = {}, {}
    for ti, (tname, ptb_code) in enumerate(EXT_TASK_NAMES):
        yt = y_ext[:, ti]
        if yt.sum() < 10 or yt.sum() == len(yt):
            continue
        yp = probs[:, l2i[ptb_code]]
        per_auc[tname] = round(float(roc_auc_score(yt, yp)), 4)
        per_ap[tname] = round(float(average_precision_score(yt, yp)), 4)
    scp_auc = [v for k, v in per_auc.items() if not k.startswith("SUPER_")]
    scp_ap = [v for k, v in per_ap.items() if not k.startswith("SUPER_")]
    return {
        "n_tasks_evaluated": len(scp_auc),
        "macro_auroc_shared_scp": round(float(np.mean(scp_auc)), 4),
        "macro_auprc_shared_scp": round(float(np.mean(scp_ap)), 4),
        "per_class_auroc": per_auc,
        "per_class_auprc": per_ap,
    }, probs


def to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def from_logit(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))).astype(np.float32)


def train_one(
    name: str,
    model_cls,
    sig100: np.ndarray,
    y_76: np.ndarray,
    folds: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    labels71: list[str],
    device: torch.device,
    epochs: int = 36,
    max_lr: float = 2e-3,
) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)

    tr_idx = np.nonzero(folds <= 8)[0]
    dev_idx = np.nonzero(folds == 9)[0]
    te_idx = np.nonzero(folds == 10)[0]
    y_dev = y_76[dev_idx]
    y_te = y_76[te_idx]

    class MmapEcgDataset(torch.utils.data.Dataset):
        def __init__(self, indices: np.ndarray, with_y: bool = True):
            self.indices = indices
            self.with_y = with_y
            self.m = mean[0]
            self.inv_s = 1.0 / std[0]

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, i: int):
            r = int(self.indices[i])
            x = (np.array(sig100[r], dtype=np.float32, copy=True) - self.m) * self.inv_s
            if self.with_y:
                return torch.from_numpy(x), torch.from_numpy(y_76[r])
            return (torch.from_numpy(x),)

    tr_loader = DataLoader(MmapEcgDataset(tr_idx, True), batch_size=128, shuffle=True)
    dev_loader = DataLoader(MmapEcgDataset(dev_idx, False), batch_size=256, shuffle=False)
    te_loader = DataLoader(MmapEcgDataset(te_idx, False), batch_size=256, shuffle=False)

    model = model_cls(in_leads=12, n_classes=76).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_bytes = n_params * 4
    print(f"\n[{name}] params={n_params:,} ({fp32_bytes / 1024 / 1024:.2f} MiB FP32)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=max_lr / 5.0, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs, steps_per_epoch=len(tr_loader), pct_start=0.15)
    loss_fn = nn.BCEWithLogitsLoss()

    best_dev = -1.0
    best_ep = 0
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if ep <= epochs - 5:
                scale = 0.90 + 0.20 * torch.rand((xb.size(0), 1, 1), device=device)
                xb = xb * scale + 0.015 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item()) * xb.size(0)

        model.eval()
        dp = []
        with torch.no_grad():
            for (xb,) in dev_loader:
                dp.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
        p_dev = np.vstack(dp)
        a71 = float(np.mean([roc_auc_score(y_dev[:, j], p_dev[:, j]) for j in range(71) if y_dev[:, j].min() != y_dev[:, j].max()]))
        a5 = float(np.mean([roc_auc_score(y_dev[:, 71 + j], p_dev[:, 71 + j]) for j in range(5)]))
        if a71 > best_dev:
            best_dev = a71
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 8, 16, 24, 30, epochs):
            print(f"  [{name}] ep {ep:2d}/{epochs} loss={tot_loss/len(tr_idx):.4f} dev_AUC71={a71:.4f} dev_AUC5={a5:.4f} ({time.time()-t0:.1f}s)", flush=True)

    train_s = time.time() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    dp, tp = [], []
    with torch.no_grad():
        for (xb,) in dev_loader:
            dp.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
        for (xb,) in te_loader:
            tp.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    p_dev = np.vstack(dp).astype(np.float32)
    p_te = np.vstack(tp).astype(np.float32)

    # External zero-shot evaluation
    ext_res, p_ext = eval_external_zero_shot(model, mean, std, device, labels71)

    # Single-sample CPU latency
    model_cpu = model.cpu().eval()
    sx = torch.from_numpy(((np.array(sig100[int(te_idx[0])], dtype=np.float32) - mean[0]) / std[0])[None, :, :])
    with torch.no_grad():
        for _ in range(5):
            model_cpu(sx)
        tl = time.perf_counter()
        for _ in range(50):
            model_cpu(sx)
        cpu_ms = (time.perf_counter() - tl) * 1000.0 / 50.0

    # Save predictions for blends & plots
    np.save(OUT_DIR / f"{name}_f9_probs.npy", p_dev)
    np.save(OUT_DIR / f"{name}_f10_probs.npy", p_te)
    np.save(OUT_DIR / f"{name}_ext_probs.npy", p_ext)

    f10_res = eval_ptbxl_full(y_te, p_dev, y_dev, p_te, labels71)
    print(
        f"  => [{name}] Fold-10: AUC71={f10_res['macro_auroc_all71']:.4f} AUPRC71={f10_res['macro_auprc_all71']:.4f} "
        f"AUC5={f10_res['macro_auroc_super5']:.4f} ECE71={f10_res['macro_ece_all71']:.5f} | "
        f"External(22): AUROC={ext_res['macro_auroc_shared_scp']:.4f} AUPRC={ext_res['macro_auprc_shared_scp']:.4f} | "
        f"CPU={cpu_ms:.2f}ms",
        flush=True,
    )
    return {
        "name": name,
        "n_params": n_params,
        "fp32_bytes": fp32_bytes,
        "fp32_mib": round(fp32_bytes / 1024 / 1024, 2),
        "train_seconds_rtx5060": round(train_s, 1),
        "best_epoch": best_ep,
        "cpu_single_ms": round(cpu_ms, 2),
        "dev_fold9_auc71": round(best_dev, 4),
        "locked_fold10": f10_res,
        "external_chapman_zero_shot": ext_res,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sota] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    meta = np.load(DATA_DIR / "labels.npz", allow_pickle=True)
    y_76 = np.concatenate([meta["y_all71"], meta["y_super5"]], axis=1).astype(np.float32)
    folds = meta["folds"]
    labels71 = json.loads(LABELS71_PATH.read_text(encoding="utf-8"))["labels"]
    sig100 = np.load(DATA_DIR / "signals_100hz_mv.npy", mmap_mode="r")

    tr_idx = np.nonzero(folds <= 8)[0]
    sum1 = np.zeros(12, dtype=np.float64)
    sum2 = np.zeros(12, dtype=np.float64)
    cnt = 0
    for s in range(0, len(tr_idx), 512):
        blk = np.asarray(sig100[tr_idx[s : s + 512]], dtype=np.float64)
        sum1 += blk.sum(axis=(0, 2))
        sum2 += (blk * blk).sum(axis=(0, 2))
        cnt += blk.shape[0] * blk.shape[2]
    mean = (sum1 / cnt).astype(np.float32).reshape(1, 12, 1)
    std = np.sqrt(np.maximum(sum2 / cnt - (sum1 / cnt) ** 2, 1e-12)).astype(np.float32).reshape(1, 12, 1)

    res_inc = train_one("inception1d_sota", Inception1D, sig100, y_76, folds, mean, std, labels71, device, epochs=36, max_lr=2.5e-3)
    res_se = train_one("se_xresnet1d_sota", SExResNet1D, sig100, y_76, folds, mean, std, labels71, device, epochs=36, max_lr=2.0e-3)

    # Evaluate HL-ECG + Inception1D logit fusion (fixed 0.50 / 0.50 neutral blend - zero extra tuning!)
    p_hl_f10 = np.load(OUT_DIR / "hl_std12_f10_probs.npy")
    p_hl_ext = np.load(OUT_DIR / "ext_chapman_p_hl_std12.npy")
    p_inc_f10 = np.load(OUT_DIR / "inception1d_sota_f10_probs.npy")
    p_inc_ext = np.load(OUT_DIR / "inception1d_sota_ext_probs.npy")
    p_se_f10 = np.load(OUT_DIR / "se_xresnet1d_sota_f10_probs.npy")
    p_se_ext = np.load(OUT_DIR / "se_xresnet1d_sota_ext_probs.npy")

    te_mask = folds == 10
    y_te = y_76[te_mask]
    y_ext = np.load(OUT_DIR / "ext_chapman_y.npy")
    l2i = {c: i for i, c in enumerate(labels71)}
    l2i.update({"SUPER_NORM": 71, "SUPER_MI": 72, "SUPER_STTC": 73, "SUPER_CD": 74, "SUPER_HYP": 75})

    def blend_summary(p_nn_f10: np.ndarray, p_nn_ext: np.ndarray, w_hl: float = 0.5) -> dict:
        bf10 = from_logit(w_hl * to_logit(p_hl_f10) + (1.0 - w_hl) * to_logit(p_nn_f10))
        bext = from_logit(w_hl * to_logit(p_hl_ext) + (1.0 - w_hl) * to_logit(p_nn_ext))
        a71 = float(np.mean([roc_auc_score(y_te[:, j], bf10[:, j]) for j in range(71) if y_te[:, j].min() != y_te[:, j].max()]))
        ap71 = float(np.mean([average_precision_score(y_te[:, j], bf10[:, j]) for j in range(71) if y_te[:, j].sum() > 0]))
        a5 = float(np.mean([roc_auc_score(y_te[:, 71 + j], bf10[:, 71 + j]) for j in range(5)]))
        ap5 = float(np.mean([average_precision_score(y_te[:, 71 + j], bf10[:, 71 + j]) for j in range(5)]))
        ext_aucs, ext_aps = [], []
        for ti, (tname, ptb_code) in enumerate(EXT_TASK_NAMES):
            yt = y_ext[:, ti]
            if yt.sum() < 10 or yt.sum() == len(yt) or tname.startswith("SUPER_"):
                continue
            ext_aucs.append(float(roc_auc_score(yt, bext[:, l2i[ptb_code]])))
            ext_aps.append(float(average_precision_score(yt, bext[:, l2i[ptb_code]])))
        return {
            "w_hl": w_hl,
            "fold10_auc71": round(a71, 4),
            "fold10_auprc71": round(ap71, 4),
            "fold10_auc5": round(a5, 4),
            "fold10_auprc5": round(ap5, 4),
            "ext22_auroc": round(float(np.mean(ext_aucs)), 4),
            "ext22_auprc": round(float(np.mean(ext_aps)), 4),
        }

    out = {
        "inception1d_sota": res_inc,
        "se_xresnet1d_sota": res_se,
        "hl_plus_inception1d_blend": blend_summary(p_inc_f10, p_inc_ext, 0.5),
        "hl_plus_se_xresnet1d_blend": blend_summary(p_se_f10, p_se_ext, 0.5),
    }
    out_path = OUT_DIR / "sota_baselines_report.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== HL + SOTA DEEP LEARNING BLENDS ===", flush=True)
    print("HL + Inception1D:", out["hl_plus_inception1d_blend"], flush=True)
    print("HL + SE-xResNet1D:", out["hl_plus_se_xresnet1d_blend"], flush=True)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
