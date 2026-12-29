"""Closed-form Spectral Ridge + Class Co-occurrence Secondary Verification solver (Zero NN, Zero GD).

Implements:
  - Standardization + smooth bounded nonlinear basis [z, |z|] (enables V-shaped clinical thresholds)
  - Exact 8-fold patient-stratified OOF per-class alpha selection via spectral eigendecomposition
  - Stage 2 ImageNet-style class co-occurrence ridge verification (inspired by beating-neural-nets)
  - 1D monotonic probability calibration + Fold-9 threshold calibration
  - Compact per-class int8 quantization with exact dequantization parity for Android Kotlin
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score, roc_curve

ALPHA_GRID = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
STAGE2_ALPHA_GRID = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def soft_bound(z: np.ndarray, limit: float = 5.0) -> np.ndarray:
    """Smooth outlier-resistant bounding: z / (1 + |z| / limit), strictly in (-limit, +limit)."""
    return z / (1.0 + np.abs(z) / limit)


def transform_stage1_features(
    x: np.ndarray,
    mean: np.ndarray,
    inv_std: np.ndarray,
    add_abs: bool = True,
    abs_limit_dim: int | None = None,
) -> np.ndarray:
    z = (x.astype(np.float32) - mean[None, :]) * inv_std[None, :]
    z = soft_bound(z, 5.0)
    if not add_abs:
        return z
    if abs_limit_dim is not None and abs_limit_dim < z.shape[1]:
        return np.concatenate([z, np.abs(z[:, :abs_limit_dim])], axis=1).astype(np.float32)
    return np.concatenate([z, np.abs(z)], axis=1).astype(np.float32)


def transform_stage2_features(
    s1: np.ndarray,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Co-occurrence basis from Stage-1 scores: [s, max(0, s), s^2_clamped] (+ optional auxiliary)."""
    sc = np.clip(s1, -2.5, 2.5).astype(np.float32)
    parts = [sc, np.maximum(sc, 0.0), sc * sc]
    if extra is not None:
        parts.append(extra.astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def _solve_ridge_grid_spectral(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    alphas: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Solve centered closed-form ridge for ALL alphas & ALL classes using ONE eigendecomposition.

    Returns:
      ws: float32 [len(alphas), P, C]
      bs: float32 [len(alphas), C]
    """
    n, p = x_tr.shape
    c = y_tr.shape[1]
    x_mean = x_tr.mean(axis=0, dtype=np.float64)
    y_mean = y_tr.mean(axis=0, dtype=np.float64)

    if n >= p:
        gram = np.zeros((p, p), dtype=np.float64)
        xty = np.zeros((p, c), dtype=np.float64)
        chunk = 2048
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            xb = x_tr[s:e].astype(np.float64) - x_mean[None, :]
            yb = y_tr[s:e].astype(np.float64) - y_mean[None, :]
            gram += xb.T @ xb
            xty += xb.T @ yb
        eigvals, q = eigh(gram, driver="evd", check_finite=False)
        eigvals = np.maximum(eigvals, 0.0)
        qtxty = q.T @ xty  # [P, C]

        ws = np.empty((len(alphas), p, c), dtype=np.float32)
        bs = np.empty((len(alphas), c), dtype=np.float32)
        for ai, alpha in enumerate(alphas):
            inv_d = 1.0 / (eigvals + alpha)
            w = q @ (inv_d[:, None] * qtxty)  # [P, C]
            b = y_mean - x_mean @ w
            ws[ai] = w.astype(np.float32)
            bs[ai] = b.astype(np.float32)
        return ws, bs
    else:
        xc = x_tr.astype(np.float64) - x_mean[None, :]
        yc = y_tr.astype(np.float64) - y_mean[None, :]
        # Dual form when P > N
        kmat = xc @ xc.T  # [N, N]
        eigvals, u = eigh(kmat, driver="evd", check_finite=False)
        eigvals = np.maximum(eigvals, 0.0)
        uty = u.T @ yc
        ws = np.empty((len(alphas), p, c), dtype=np.float32)
        bs = np.empty((len(alphas), c), dtype=np.float32)
        for ai, alpha in enumerate(alphas):
            inv_d = 1.0 / (eigvals + alpha)
            dual = u @ (inv_d[:, None] * uty)
            w = xc.T @ dual
            b = y_mean - x_mean @ w
            ws[ai] = w.astype(np.float32)
            bs[ai] = b.astype(np.float32)
        return ws, bs


def fit_closed_form_calibration(scores: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale-invariant 1D Platt calibration via damped Newton-Raphson on Folds 1-8 OOF.

    Standardizes each class's raw ridge score s_c -> z_c = (s_c - mu) / sd before solving
    strictly convex regularized 1D logistic calibration, avoiding slope saturation on
    ultra-rare classes (e.g., 3AVB, 2AVB, STE_, LNGQT) whose ridge output variance is tiny.
    Folds back cleanly to sigmoid(cal_a * s_c + cal_b) with zero binary format change.
    """
    c = y_true.shape[1]
    cal_a = np.empty(c, dtype=np.float32)
    cal_b = np.empty(c, dtype=np.float32)
    for j in range(c):
        yt = y_true[:, j].astype(np.float64)
        sc = scores[:, j].astype(np.float64)
        n_pos = float(yt.sum())
        n_neg = float(len(yt) - n_pos)
        if n_pos < 2 or n_neg < 2:
            cal_a[j] = 4.0
            cal_b[j] = -2.0
            continue
        mu = float(sc.mean())
        sd = float(sc.std())
        if sd < 1e-8:
            cal_a[j] = 1.0
            cal_b[j] = float(math.log((n_pos + 0.5) / (n_neg + 0.5)))
            continue
        sz = (sc - mu) / sd

        # Laplace-smoothed targets (Platt 1999) prevent infinite slopes on separable classes
        t_pos = (n_pos + 1.0) / (n_pos + 2.0)
        t_neg = 1.0 / (n_neg + 2.0)
        t = np.where(yt > 0.5, t_pos, t_neg)

        az = 1.0
        bz = math.log((n_pos + 0.5) / (n_neg + 0.5))
        reg = 1e-2  # gentle L2 on standardized slope prevents blowup on rare classes

        def loss_fn(a_val: float, b_val: float) -> float:
            z = np.clip(a_val * sz + b_val, -35.0, 35.0)
            # Stable log(1 + exp(z)) - t * z
            nll = np.sum(np.logaddexp(0.0, z) - t * z)
            return float(nll + 0.5 * reg * a_val * a_val)

        cur_loss = loss_fn(az, bz)
        for _ in range(25):
            z = np.clip(az * sz + bz, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-z))
            w = np.maximum(p * (1.0 - p), 1e-9)
            r = p - t
            g_a = float(np.dot(r, sz)) + reg * az
            g_b = float(np.sum(r))
            h_aa = float(np.dot(w, sz * sz)) + reg
            h_ab = float(np.dot(w, sz))
            h_bb = float(np.sum(w)) + 1e-6
            det = h_aa * h_bb - h_ab * h_ab
            if det <= 1e-12:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (h_aa * g_b - h_ab * g_a) / det

            step = 1.0
            accepted = False
            for _ls in range(10):
                na = max(0.05, min(20.0, az - step * da))
                nb = max(-20.0, min(20.0, bz - step * db))
                nl = loss_fn(na, nb)
                if nl <= cur_loss + 1e-9:
                    az, bz, cur_loss = na, nb, nl
                    accepted = True
                    break
                step *= 0.5
            if not accepted or (abs(step * da) + abs(step * db)) < 1e-6:
                break

        cal_a[j] = float(az / sd)
        cal_b[j] = float(bz - az * mu / sd)
    return cal_a, cal_b


def quantize_matrix_int8_per_col(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class symmetric int8 quantization: w[P, C] -> q[C, P] int8 + scale[C] float32."""
    wt = np.ascontiguousarray(w.T, dtype=np.float32)  # [C, P]
    max_abs = np.max(np.abs(wt), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(wt / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


@dataclass
class HLModelArtifacts:
    mode: str
    version: str
    add_abs: bool
    abs_limit_dim: int
    use_stage2: bool
    has_extra_s2: bool
    mean: np.ndarray        # [D] float32
    inv_std: np.ndarray     # [D] float32
    w1: np.ndarray          # [P, C] float32
    b1: np.ndarray          # [C] float32
    best_alphas1: np.ndarray
    w2: np.ndarray | None   # [P2, C] float32
    b2: np.ndarray | None   # [C] float32
    best_alphas2: np.ndarray | None
    cal_a: np.ndarray       # [C] float32
    cal_b: np.ndarray       # [C] float32
    thresholds: np.ndarray  # [C] float32 (tuned on Fold 9 dev)

    def predict_stage1(self, x: np.ndarray, quantized: bool = False) -> np.ndarray:
        z1 = transform_stage1_features(
            x, self.mean, self.inv_std, add_abs=self.add_abs, abs_limit_dim=self.abs_limit_dim
        )
        if quantized:
            q1, sc1 = quantize_matrix_int8_per_col(self.w1)
            w1_eff = (q1.astype(np.float32) * sc1[:, None]).T
        else:
            w1_eff = self.w1
        return (z1 @ w1_eff + self.b1[None, :]).astype(np.float32)

    def predict_probs(
        self,
        x: np.ndarray,
        extra_s2: np.ndarray | None = None,
        quantized: bool = False,
    ) -> np.ndarray:
        s1 = self.predict_stage1(x, quantized=quantized)

        if self.use_stage2 and self.w2 is not None and self.b2 is not None:
            z2 = transform_stage2_features(s1, extra=extra_s2 if self.has_extra_s2 else None)
            if quantized:
                q2, sc2 = quantize_matrix_int8_per_col(self.w2)
                w2_eff = (q2.astype(np.float32) * sc2[:, None]).T
            else:
                w2_eff = self.w2
            s_final = z2 @ w2_eff + self.b2[None, :]
        else:
            s_final = s1

        logits = s_final * self.cal_a[None, :] + self.cal_b[None, :]
        return sigmoid(logits).astype(np.float32)


def _solve_ridge_grid_from_stats(
    s_xx: np.ndarray,
    s_xy: np.ndarray,
    s_x: np.ndarray,
    s_y: np.ndarray,
    n_fit: int,
    alphas: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Solve centered closed-form ridge directly from sufficient statistics (zero large matrix copies!)."""
    p = s_xx.shape[0]
    c = s_xy.shape[1]
    x_mean = s_x / float(n_fit)
    y_mean = s_y / float(n_fit)
    gram = s_xx - float(n_fit) * np.outer(x_mean, x_mean)
    xty = s_xy - float(n_fit) * np.outer(x_mean, y_mean)
    eigvals, q = eigh(gram, driver="evd", check_finite=False)
    eigvals = np.maximum(eigvals, 0.0)
    qtxty = q.T @ xty

    ws = np.empty((len(alphas), p, c), dtype=np.float32)
    bs = np.empty((len(alphas), c), dtype=np.float32)
    for ai, alpha in enumerate(alphas):
        inv_d = 1.0 / (eigvals + alpha)
        w = q @ (inv_d[:, None] * qtxty)
        b = y_mean - x_mean @ w
        ws[ai] = w.astype(np.float32)
        bs[ai] = b.astype(np.float32)
    return ws, bs


def fit_stage1(
    x_all: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    add_abs: bool = True,
    abs_limit_dim: int | None = None,
    alpha_grid1: tuple[float, ...] = ALPHA_GRID,
) -> dict:
    """Fit Stage-1 spectral ridge once on Folds 1-8 with exact 8-fold patient OOF (ultra-low RAM)."""
    t0 = time.time()
    tr_idx = np.nonzero(folds <= 8)[0]
    n_tr = len(tr_idx)
    d_raw = x_all.shape[1]
    y_tr = y_all[tr_idx].astype(np.float32)
    f_tr = folds[tr_idx]
    c = y_tr.shape[1]
    eff_abs_limit = d_raw if (abs_limit_dim is None or abs_limit_dim > d_raw) else abs_limit_dim
    p1 = d_raw + (eff_abs_limit if add_abs else 0)

    # Chunked mean & std strictly over Folds 1-8 (zero large float64 temporary!)
    sum1 = np.zeros(d_raw, dtype=np.float64)
    sum2 = np.zeros(d_raw, dtype=np.float64)
    for s in range(0, n_tr, 2048):
        blk = np.asarray(x_all[tr_idx[s : s + 2048]], dtype=np.float64)
        sum1 += blk.sum(axis=0)
        sum2 += (blk * blk).sum(axis=0)
    mean64 = sum1 / float(n_tr)
    var64 = np.maximum(sum2 / float(n_tr) - mean64 * mean64, 0.0)
    mean = mean64.astype(np.float32)
    std = np.sqrt(var64).astype(np.float32)
    inv_std = np.where(std > 1e-6, 1.0 / std, 0.0).astype(np.float32)

    # Accumulate per-fold sufficient statistics directly (zero full Z1 copy needed!)
    s_xx_tot = np.zeros((p1, p1), dtype=np.float64)
    s_xy_tot = np.zeros((p1, c), dtype=np.float64)
    s_x_tot = np.zeros(p1, dtype=np.float64)
    s_y_tot = np.zeros(c, dtype=np.float64)

    fold_stats: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]] = {}
    for k in range(1, 9):
        val_local = np.nonzero(f_tr == k)[0]
        val_global = tr_idx[val_local]
        zk = transform_stage1_features(x_all[val_global], mean, inv_std, add_abs=add_abs, abs_limit_dim=eff_abs_limit)
        yk = y_tr[val_local].astype(np.float64)
        zk64 = zk.astype(np.float64)
        fk_xx = zk64.T @ zk64
        fk_xy = zk64.T @ yk
        fk_x = zk64.sum(axis=0)
        fk_y = yk.sum(axis=0)
        s_xx_tot += fk_xx
        s_xy_tot += fk_xy
        s_x_tot += fk_x
        s_y_tot += fk_y
        # Store only compact stats (fk_xx is freed per fold? Actually 8*297MB would be huge -> recompute zk64 in fold loop! Only 100MB!)
        fold_stats[k] = (fk_x, fk_y, val_local, val_global, len(val_local), None)  # type: ignore[assignment]
        del zk, zk64, fk_xx, fk_xy

    oof_s1_grid = np.empty((len(alpha_grid1), n_tr, c), dtype=np.float32)
    for k in range(1, 9):
        fk_x, fk_y, val_local, val_global, nk, _ = fold_stats[k]
        zk = transform_stage1_features(x_all[val_global], mean, inv_std, add_abs=add_abs, abs_limit_dim=eff_abs_limit)
        zk64 = zk.astype(np.float64)
        yk64 = y_tr[val_local].astype(np.float64)
        fk_xx = zk64.T @ zk64
        fk_xy = zk64.T @ yk64
        ws, bs = _solve_ridge_grid_from_stats(
            s_xx_tot - fk_xx,
            s_xy_tot - fk_xy,
            s_x_tot - fk_x,
            s_y_tot - fk_y,
            n_tr - nk,
            alpha_grid1,
        )
        for ai in range(len(alpha_grid1)):
            oof_s1_grid[ai, val_local] = zk @ ws[ai] + bs[ai][None, :]
        del zk, zk64, fk_xx, fk_xy, ws, bs

    best_a1_idx = np.zeros(c, dtype=np.int32)
    oof_s1 = np.empty((n_tr, c), dtype=np.float32)
    for j in range(c):
        yt = y_tr[:, j]
        if yt.min() == yt.max():
            best_a1_idx[j] = len(alpha_grid1) // 2
        else:
            aucs = [roc_auc_score(yt, oof_s1_grid[ai, :, j]) for ai in range(len(alpha_grid1))]
            best_a1_idx[j] = int(np.argmax(aucs))
        oof_s1[:, j] = oof_s1_grid[best_a1_idx[j], :, j]
    del oof_s1_grid

    ws_full, bs_full = _solve_ridge_grid_from_stats(s_xx_tot, s_xy_tot, s_x_tot, s_y_tot, n_tr, alpha_grid1)
    w1 = np.empty((p1, c), dtype=np.float32)
    b1 = np.empty(c, dtype=np.float32)
    for j in range(c):
        ai = best_a1_idx[j]
        w1[:, j] = ws_full[ai, :, j]
        b1[j] = bs_full[ai, j]
    best_alphas1 = np.array([alpha_grid1[i] for i in best_a1_idx], dtype=np.float32)

    return {
        "mean": mean,
        "inv_std": inv_std,
        "add_abs": add_abs,
        "abs_limit_dim": eff_abs_limit,
        "w1": w1,
        "b1": b1,
        "best_alphas1": best_alphas1,
        "oof_s1": oof_s1,
        "elapsed": time.time() - t0,
    }


def train_hl_model(
    x_all: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    mode: str,
    version: str,
    add_abs: bool = True,
    abs_limit_dim: int | None = None,
    use_stage2: bool = True,
    extra_s2_all: np.ndarray | None = None,
    stage1_cache: dict | None = None,
    alpha_grid1: tuple[float, ...] = ALPHA_GRID,
    alpha_grid2: tuple[float, ...] = STAGE2_ALPHA_GRID,
    verbose: bool = True,
) -> tuple[HLModelArtifacts, np.ndarray, dict]:
    """Strictly train on Folds 1-8 (8-fold internal patient CV), tune thresholds on Fold 9."""
    t0 = time.time()
    tr_mask = folds <= 8
    dev_mask = folds == 9
    y_tr = y_all[tr_mask].astype(np.float32)
    f_tr = folds[tr_mask]
    n_tr, c = y_tr.shape

    s1_info = stage1_cache if stage1_cache is not None else fit_stage1(
        x_all, y_all, folds, add_abs=add_abs, abs_limit_dim=abs_limit_dim, alpha_grid1=alpha_grid1
    )
    mean = s1_info["mean"]
    inv_std = s1_info["inv_std"]
    eff_abs_limit = s1_info["abs_limit_dim"]
    w1 = s1_info["w1"]
    b1 = s1_info["b1"]
    best_alphas1 = s1_info["best_alphas1"]
    oof_s1 = s1_info["oof_s1"]
    p1 = w1.shape[0]

    # 2. Stage 2: Class Co-occurrence Secondary Verification
    w2 = None
    b2 = None
    best_alphas2 = None
    oof_final = oof_s1

    if use_stage2:
        ex_tr = extra_s2_all[tr_mask] if extra_s2_all is not None else None
        z2_tr = transform_stage2_features(oof_s1, extra=ex_tr)
        p2 = z2_tr.shape[1]
        oof_s2_grid = np.empty((len(alpha_grid2), n_tr, c), dtype=np.float32)
        for k in range(1, 9):
            val_m = f_tr == k
            fit_m = ~val_m
            ws2, bs2 = _solve_ridge_grid_spectral(z2_tr[fit_m], y_tr[fit_m], alpha_grid2)
            xv = z2_tr[val_m]
            for ai in range(len(alpha_grid2)):
                oof_s2_grid[ai, val_m] = xv @ ws2[ai] + bs2[ai][None, :]

        best_a2_idx = np.zeros(c, dtype=np.int32)
        oof_s2 = np.empty((n_tr, c), dtype=np.float32)
        for j in range(c):
            yt = y_tr[:, j]
            if yt.min() == yt.max():
                best_a2_idx[j] = len(alpha_grid2) // 2
            else:
                aucs = [roc_auc_score(yt, oof_s2_grid[ai, :, j]) for ai in range(len(alpha_grid2))]
                best_a2_idx[j] = int(np.argmax(aucs))
            oof_s2[:, j] = oof_s2_grid[best_a2_idx[j], :, j]

        ws2_full, bs2_full = _solve_ridge_grid_spectral(z2_tr, y_tr, alpha_grid2)
        w2 = np.empty((p2, c), dtype=np.float32)
        b2 = np.empty(c, dtype=np.float32)
        for j in range(c):
            ai = best_a2_idx[j]
            w2[:, j] = ws2_full[ai, :, j]
            b2[j] = bs2_full[ai, j]
        best_alphas2 = np.array([alpha_grid2[i] for i in best_a2_idx], dtype=np.float32)
        oof_final = oof_s2

    cal_a, cal_b = fit_closed_form_calibration(oof_final, y_tr.astype(np.uint8))

    # Tune per-class F1 thresholds strictly on Folds 1-8 OOF (17,418 ECGs -> rock-solid even for rare classes!)
    # Include fine low-prevalence thresholds [0.02..0.15] so ultra-rare critical classes (3AVB, 2AVB, STE_) never collapse to 0 recall.
    oof_probs = sigmoid(oof_final * cal_a[None, :] + cal_b[None, :])
    thresholds = np.full(c, 0.35, dtype=np.float32)
    thr_candidates = np.concatenate([
        np.array([0.02, 0.03, 0.05, 0.07, 0.09, 0.12, 0.15], dtype=np.float64),
        np.linspace(0.18, 0.85, 35),
    ])
    for j in range(c):
        yt = y_tr[:, j].astype(np.uint8)
        if yt.sum() < 3:
            thresholds[j] = 0.20
            continue
        best_f1 = -1.0
        best_t = 0.35
        for t in thr_candidates:
            f1 = f1_score(yt, (oof_probs[:, j] >= t).astype(np.uint8), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        thresholds[j] = best_t

    art_tmp = HLModelArtifacts(
        mode=mode,
        version=version,
        add_abs=s1_info["add_abs"],
        abs_limit_dim=eff_abs_limit,
        use_stage2=use_stage2,
        has_extra_s2=extra_s2_all is not None,
        mean=mean,
        inv_std=inv_std,
        w1=w1,
        b1=b1,
        best_alphas1=best_alphas1,
        w2=w2,
        b2=b2,
        best_alphas2=best_alphas2,
        cal_a=cal_a,
        cal_b=cal_b,
        thresholds=thresholds,
    )
    dev_probs = art_tmp.predict_probs(
        x_all[dev_mask],
        extra_s2=extra_s2_all[dev_mask] if extra_s2_all is not None else None,
        quantized=False,
    )
    if verbose:
        oof_auc71 = np.nanmean([
            roc_auc_score(y_tr[:, j], oof_final[:, j])
            for j in range(71)
            if y_tr[:, j].min() != y_tr[:, j].max()
        ])
        oof_auc5 = np.nanmean([roc_auc_score(y_tr[:, 71 + j], oof_final[:, 71 + j]) for j in range(5)])
        print(
            f"[train] {mode}/{version} (abs_dim={eff_abs_limit if s1_info['add_abs'] else 0}, "
            f"s2={use_stage2}, extra={extra_s2_all is not None}) "
            f"P1={p1} -> F1-8 OOF AUC71={oof_auc71:.4f} AUC5={oof_auc5:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return art_tmp, dev_probs, s1_info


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


def recall_at_specificity(y_true: np.ndarray, y_prob: np.ndarray, min_spec: float = 0.95) -> float:
    if y_true.min() == y_true.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = fpr <= (1.0 - min_spec) + 1e-12
    return float(np.max(tpr[valid])) if np.any(valid) else 0.0


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
    labels71: list[str],
    critical_codes: list[str],
) -> dict:
    """Evaluate all71 (cols 0..70) and super5 (cols 71..75) with AUROC, AUPRC, F1, Recall@95%Spec, Brier, ECE."""
    auc71_list = []
    auprc71_list = []
    brier71_list = []
    ece71_list = []
    for j in range(71):
        yt = y_true[:, j]
        yp = probs[:, j]
        brier71_list.append(float(np.mean((yp - yt) ** 2)))
        ece71_list.append(compute_ece_1d(yt, yp))
        if yt.min() == yt.max():
            auc71_list.append(float("nan"))
            auprc71_list.append(float("nan"))
        else:
            auc71_list.append(float(roc_auc_score(yt, yp)))
            auprc71_list.append(float(average_precision_score(yt, yp)))

    auc5_list = [float(roc_auc_score(y_true[:, 71 + j], probs[:, 71 + j])) for j in range(5)]
    auprc5_list = [float(average_precision_score(y_true[:, 71 + j], probs[:, 71 + j])) for j in range(5)]
    brier5_list = [float(np.mean((probs[:, 71 + j] - y_true[:, 71 + j]) ** 2)) for j in range(5)]
    ece5_list = [compute_ece_1d(y_true[:, 71 + j], probs[:, 71 + j]) for j in range(5)]

    pred_tuned = (probs >= thresholds[None, :]).astype(np.uint8)
    pred_50 = (probs >= 0.50).astype(np.uint8)

    f1_71_tuned = [float(f1_score(y_true[:, j], pred_tuned[:, j], zero_division=0)) for j in range(71) if y_true[:, j].sum() > 0]
    f1_71_50 = [float(f1_score(y_true[:, j], pred_50[:, j], zero_division=0)) for j in range(71) if y_true[:, j].sum() > 0]
    f1_5_tuned = [float(f1_score(y_true[:, 71 + j], pred_tuned[:, 71 + j], zero_division=0)) for j in range(5)]
    rec_5_tuned = [float(recall_score(y_true[:, 71 + j], pred_tuned[:, 71 + j], zero_division=0)) for j in range(5)]

    l2i = {c: i for i, c in enumerate(labels71)}
    super5 = ["NORM", "MI", "STTC", "CD", "HYP"]
    crit_auc = {c: round(auc71_list[l2i[c]], 4) for c in critical_codes if c in l2i and np.isfinite(auc71_list[l2i[c]])}
    crit_auprc = {c: round(auprc71_list[l2i[c]], 4) for c in critical_codes if c in l2i and np.isfinite(auprc71_list[l2i[c]])}
    crit_rec = {
        c: round(float(recall_score(y_true[:, l2i[c]], pred_tuned[:, l2i[c]], zero_division=0)), 4)
        for c in critical_codes
        if c in l2i and y_true[:, l2i[c]].sum() > 0
    }
    crit_rec_spec95 = {
        c: round(recall_at_specificity(y_true[:, l2i[c]], probs[:, l2i[c]], 0.95), 4)
        for c in critical_codes
        if c in l2i and y_true[:, l2i[c]].sum() > 0
    }
    per_class_71_auc = {
        labels71[j]: round(auc71_list[j], 4)
        for j in range(71)
        if np.isfinite(auc71_list[j])
    }
    per_class_71_auprc = {
        labels71[j]: round(auprc71_list[j], 4)
        for j in range(71)
        if np.isfinite(auprc71_list[j])
    }
    return {
        "macro_auroc_all71": round(float(np.nanmean(auc71_list)), 4),
        "macro_auprc_all71": round(float(np.nanmean(auprc71_list)), 4),
        "macro_brier_all71": round(float(np.mean(brier71_list)), 5),
        "macro_ece_all71": round(float(np.mean(ece71_list)), 5),
        "macro_auroc_super5": round(float(np.mean(auc5_list)), 4),
        "macro_auprc_super5": round(float(np.mean(auprc5_list)), 4),
        "macro_brier_super5": round(float(np.mean(brier5_list)), 5),
        "macro_ece_super5": round(float(np.mean(ece5_list)), 5),
        "super5_auroc": {super5[j]: round(auc5_list[j], 4) for j in range(5)},
        "super5_auprc": {super5[j]: round(auprc5_list[j], 4) for j in range(5)},
        "super5_f1_tuned": {super5[j]: round(f1_5_tuned[j], 4) for j in range(5)},
        "super5_recall_tuned": {super5[j]: round(rec_5_tuned[j], 4) for j in range(5)},
        "macro_f1_super5_tuned": round(float(np.mean(f1_5_tuned)), 4),
        "macro_f1_all71_tuned": round(float(np.mean(f1_71_tuned)), 4),
        "macro_f1_all71_at_0.5": round(float(np.mean(f1_71_50)), 4),
        "critical_auroc": crit_auc,
        "critical_auprc": crit_auprc,
        "critical_recall_tuned": crit_rec,
        "critical_recall_at_spec95": crit_rec_spec95,
        "per_class_71_auroc": per_class_71_auc,
        "per_class_71_auprc": per_class_71_auprc,
    }


def export_hlw_binary(
    path: Path,
    std12_model: HLModelArtifacts,
    limb6_model: HLModelArtifacts,
) -> int:
    """Pack both Std-12 and Limb-6 quantized HL models into a single compact binary asset (.hlw).

    Little-endian binary layout:
      Header:
        magic: 4 bytes b'HLE1'
        version: uint32 (1)
        n_models: uint32 (2: model0=std12, model1=limb6)
      For each model:
        mode_id: uint32 (0=std12, 1=limb6)
        flags: uint32 (bit0=add_abs, bit1=use_stage2, bit2=has_extra_s2)
        d_raw: uint32 (raw feature count D)
        p1: uint32 (stage1 input dim)
        c_out: uint32 (76 = 71 all71 + 5 super5)
        p2: uint32 (stage2 input dim, 0 if !use_stage2)
        mean: float32[d_raw]
        inv_std: float32[d_raw]
        w1_scale: float32[c_out]
        w1_q: int8[c_out * p1]          (row-major by class c, fast dot product in Kotlin!)
        b1: float32[c_out]
        if use_stage2:
          w2_scale: float32[c_out]
          w2_q: int8[c_out * p2]
          b2: float32[c_out]
        cal_a: float32[c_out]
        cal_b: float32[c_out]
        thresholds: float32[c_out]
    """
    buf = bytearray()
    buf += b"HLE1"
    buf += struct.pack("<II", 1, 2)

    for mode_id, m in ((0, std12_model), (1, limb6_model)):
        flags = (1 if m.add_abs else 0) | (2 if m.use_stage2 else 0) | (4 if m.has_extra_s2 else 0)
        d_raw = len(m.mean)
        p1, c_out = m.w1.shape
        p2 = m.w2.shape[0] if (m.use_stage2 and m.w2 is not None) else 0
        buf += struct.pack("<IIIIIII", mode_id, flags, d_raw, m.abs_limit_dim, p1, c_out, p2)
        buf += np.ascontiguousarray(m.mean, dtype="<f4").tobytes()
        buf += np.ascontiguousarray(m.inv_std, dtype="<f4").tobytes()

        q1, sc1 = quantize_matrix_int8_per_col(m.w1)
        buf += np.ascontiguousarray(sc1, dtype="<f4").tobytes()
        buf += np.ascontiguousarray(q1, dtype=np.int8).tobytes()
        buf += np.ascontiguousarray(m.b1, dtype="<f4").tobytes()

        if m.use_stage2 and m.w2 is not None and m.b2 is not None:
            q2, sc2 = quantize_matrix_int8_per_col(m.w2)
            buf += np.ascontiguousarray(sc2, dtype="<f4").tobytes()
            buf += np.ascontiguousarray(q2, dtype=np.int8).tobytes()
            buf += np.ascontiguousarray(m.b2, dtype="<f4").tobytes()

        buf += np.ascontiguousarray(m.cal_a, dtype="<f4").tobytes()
        buf += np.ascontiguousarray(m.cal_b, dtype="<f4").tobytes()
        buf += np.ascontiguousarray(m.thresholds, dtype="<f4").tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return len(buf)
