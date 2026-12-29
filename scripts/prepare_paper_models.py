"""Select the ECGFounder blend on fold 9 only, using fixed assets and cached features."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

from eval_external_chapman import HLW_PATH, load_hlw_binary, predict_hlw
from hl_features import get_block_dims
from train_and_export_v3 import DATA_DIR, OUT_DIR

ANALYSIS = OUT_DIR / "matched"
VARIANTS = ("Tiny", "Mini", "Kernels", "Compact", "Pruned1800", "Pruned3000")


def mix(hl, nn, weight):
    def logit(p):
        q = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
        return np.log(q / (1 - q))
    z = weight * logit(hl) + (1 - weight) * logit(nn)
    return (1 / (1 + np.exp(-z))).astype(np.float32)


def main():
    ANALYSIS.mkdir(exist_ok=True)
    meta = np.load(DATA_DIR / "labels.npz")
    y = np.column_stack([meta["y_all71"], meta["y_super5"]])
    folds = meta["folds"]
    dev = folds == 9
    d0, d1, _, _ = get_block_dims("std12")
    v2 = np.load(OUT_DIR / "feats_std12_v2.npy", mmap_mode="r")
    extra = np.load(OUT_DIR / "feats_std12_v3_extra.npy")
    x = np.column_stack([v2[:, :d0 + d1], extra, v2[:, d0 + d1:]])
    del v2, extra
    full = load_hlw_binary(HLW_PATH)[0]
    hl_dev = predict_hlw(full, x[dev])[:, :71]
    idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    founder = np.load(OUT_DIR / "ecgfounder_f9_10_probs.npy")[folds[idx] == 9]
    valid = np.ptp(y[dev, :71], axis=0) > 0
    grid = {}
    for w in (0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8):
        grid[w] = float(roc_auc_score(y[dev, :71][:, valid], mix(hl_dev, founder, w)[:, valid]))
    print("Fold 9", grid, flush=True)
    (ANALYSIS / "fusion.json").write_text(json.dumps({"w": max(grid, key=grid.get), "dev": grid}, indent=2))


if __name__ == "__main__":
    main()
