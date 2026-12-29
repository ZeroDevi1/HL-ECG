"""Fair supervised deep learning baseline: 1D-ResNet (xResNet1D-style) trained strictly on PTB-XL Folds 1-8
for the EXACT same 76 targets (71 SCP codes + 5 superclasses), early-stopped on Fold 9, evaluated ONCE on Fold 10.

Runs in root `.venv` (PyTorch + CUDA RTX 5060). Also exports checkpoint for external zero-shot evaluation!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
OUT_DIR = ROOT / "results"


class ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 7, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (
            nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResNet1D76(nn.Module):
    """Standard 12-lead ECG 1D-ResNet (~1.9M params, ~7.6 MB FP32), matching PTB-XL benchmark conventions."""

    def __init__(self, in_leads: int = 12, n_classes: int = 76, base: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, base, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResBlock1D(base, base, 7, 1), ResBlock1D(base, base, 7, 1))
        self.layer2 = nn.Sequential(ResBlock1D(base, base * 2, 7, 2), ResBlock1D(base * 2, base * 2, 7, 1))
        self.layer3 = nn.Sequential(ResBlock1D(base * 2, base * 4, 5, 2), ResBlock1D(base * 4, base * 4, 5, 1))
        self.layer4 = nn.Sequential(ResBlock1D(base * 4, base * 4, 5, 2), ResBlock1D(base * 4, base * 4, 5, 1))
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(base * 8, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        gap = h.mean(dim=-1)
        gmp = h.amax(dim=-1)
        return self.head(torch.cat([gap, gmp], dim=-1))


def macro_auc_71_5(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    a71 = [roc_auc_score(y_true[:, j], y_prob[:, j]) for j in range(71) if y_true[:, j].min() != y_true[:, j].max()]
    a5 = [roc_auc_score(y_true[:, 71 + j], y_prob[:, 71 + j]) for j in range(5)]
    return float(np.mean(a71)), float(np.mean(a5))


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[resnet1d76] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    meta = np.load(DATA_DIR / "labels.npz", allow_pickle=True)
    y_76 = np.concatenate([meta["y_all71"], meta["y_super5"]], axis=1).astype(np.float32)
    folds = meta["folds"]
    sig100 = np.load(DATA_DIR / "signals_100hz_mv.npy", mmap_mode="r")  # [N, 12, 1000] zero-RAM mmap!

    tr_idx = np.nonzero(folds <= 8)[0]
    dev_idx = np.nonzero(folds == 9)[0]
    te_idx = np.nonzero(folds == 10)[0]

    # Strict train-only per-lead mean/std computed in small chunks (low RAM)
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

    tr_loader = DataLoader(MmapEcgDataset(tr_idx, True), batch_size=128, shuffle=True, drop_last=False)
    dev_loader = DataLoader(MmapEcgDataset(dev_idx, False), batch_size=256, shuffle=False)
    te_loader = DataLoader(MmapEcgDataset(te_idx, False), batch_size=256, shuffle=False)
    y_dev = y_76[dev_idx]
    y_te = y_76[te_idx]

    model = ResNet1D76(in_leads=12, n_classes=76, base=64).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_bytes = n_params * 4
    print(f"[resnet1d76] params={n_params:,} ({fp32_bytes / 1024 / 1024:.2f} MiB FP32)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    epochs = 32
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1.5e-3, epochs=epochs, steps_per_epoch=len(tr_loader), pct_start=0.15
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_dev_auc71 = -1.0
    best_state = None
    best_epoch = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            # Clean mild amplitude + noise augmentation in fp32 (no fp16 underflow!)
            if ep <= epochs - 5:
                scale = 0.92 + 0.16 * torch.rand((xb.size(0), 1, 1), device=device)
                xb = xb * scale + 0.015 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item()) * xb.size(0)

        model.eval()
        dev_preds = []
        with torch.no_grad():
            for (xb,) in dev_loader:
                logits = model(xb.to(device))
                dev_preds.append(torch.sigmoid(logits).cpu().numpy())
        p_dev = np.vstack(dev_preds)
        a71, a5 = macro_auc_71_5(y_dev, p_dev)
        if a71 > best_dev_auc71:
            best_dev_auc71 = a71
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 25, epochs):
            print(f"  ep {ep:2d}/{epochs} loss={tot_loss/len(tr_idx):.4f} dev_AUC71={a71:.4f} dev_AUC5={a5:.4f} ({time.time()-t0:.1f}s)", flush=True)

    train_sec = time.time() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Final locked Fold 10 inference
    te_preds = []
    with torch.no_grad():
        for (xb,) in te_loader:
            te_preds.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    p_te = np.vstack(te_preds).astype(np.float32)

    dev_preds = []
    with torch.no_grad():
        for (xb,) in dev_loader:
            dev_preds.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    p_dev = np.vstack(dev_preds).astype(np.float32)

    te_a71, te_a5 = macro_auc_71_5(y_te, p_te)
    te_ap71 = float(np.mean([average_precision_score(y_te[:, j], p_te[:, j]) for j in range(71) if y_te[:, j].sum() > 0]))
    te_ap5 = float(np.mean([average_precision_score(y_te[:, 71 + j], p_te[:, 71 + j]) for j in range(5)]))

    # Single-sample CPU latency
    model_cpu = model.cpu().eval()
    sample_x = torch.from_numpy(((np.array(sig100[int(te_idx[0])], dtype=np.float32) - mean[0]) / std[0])[None, :, :])
    with torch.no_grad():
        for _ in range(5):
            model_cpu(sample_x)
        t_lat = time.perf_counter()
        for _ in range(50):
            model_cpu(sample_x)
        cpu_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    ckpt_path = OUT_DIR / "resnet1d76_ptbxl.pt"
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "n_params": n_params}, ckpt_path)
    np.save(OUT_DIR / "resnet1d76_f9_probs.npy", p_dev)
    np.save(OUT_DIR / "resnet1d76_f10_probs.npy", p_te)

    summary = {
        "model": "Supervised ResNet1D-76 (PyTorch, same Folds 1-8 split)",
        "n_params": n_params,
        "fp32_bytes": fp32_bytes,
        "int8_equiv_bytes": n_params,
        "train_seconds_rtx5060": round(train_sec, 1),
        "best_epoch": best_epoch,
        "cpu_single_ms": round(cpu_ms, 2),
        "dev_fold9": {"macro_auroc_all71": round(best_dev_auc71, 4)},
        "locked_fold10": {
            "macro_auroc_all71": round(te_a71, 4),
            "macro_auprc_all71": round(te_ap71, 4),
            "macro_auroc_super5": round(te_a5, 4),
            "macro_auprc_super5": round(te_ap5, 4),
        },
    }
    (OUT_DIR / "resnet1d76_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[done]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
