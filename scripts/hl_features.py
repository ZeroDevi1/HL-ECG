"""Pure-code Heuristic Learning (HL) ECG feature extractor.

Design principles:
  1. ZERO neural networks, ZERO gradient descent, ZERO external runtime dependencies at inference.
  2. Every operation (prefix-sum moving average, greedy-NMS R-peak detector, beat-aligned median
     & outlier templates, RR/Poincare/atrial-coherence heuristics, radix-2 1024-pt FFT band power,
     and MiniROCKET-style {-1, +2} dilated 1D kernels) is deliberately formulated with elementary
     float32 loops so it ports 1-to-1 to pure Kotlin with < 1e-4 numerical drift.
  3. Supports both:
     - mode="std12": Standard 12 leads (I, II, III, aVR, aVL, aVF, V1..V6)
     - mode="limb6": Limb 6 leads only (I, II, III, aVR, aVL, aVF) — unlocks real waveform
       classification for right-precordial / posterior extended 12-lead ECGs!
  4. Feature sets are staged cleanly for iterative HL ablation:
     - v0: Basic per-lead amplitude/derivative statistics
     - v1: v0 + Beat-synchronized median/IQR/outlier templates + RR/HRV + atrial coherence + clinical landmarks
     - v2: v1 + 1024-pt FFT spectral bands + Multi-scale {-1, +2} dilated 1D matched-filter kernels
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Literal

import numpy as np

Mode = Literal["std12", "limb6"]

# Canonical 84 MiniROCKET length-9 kernels: 3 positions with weight +2, 6 positions with weight -1 (zero-sum).
ALL_84_KERNELS = list(combinations(range(9), 3))

# Deterministic stride-selected subsets (zero-sum, balanced across left/mid/right asymmetries)
TEMPLATE_KERNELS_28 = [ALL_84_KERNELS[i * 3] for i in range(28)]  # 28 kernels for aligned beat template
SIGNAL_KERNELS_42 = [ALL_84_KERNELS[i * 2] for i in range(42)]    # 42 kernels for full 10s signal

TEMPLATE_DILATIONS = (1, 2, 4, 8)         # 90ms .. 650ms on 76-sample beat template
SIGNAL_DILATIONS = (1, 2, 4, 8, 16, 32)   # 90ms .. 2.57s on 1000-sample full 10s signal

# Clinical spatial channels derived linearly from raw cleaned leads (zero extra params)
# Each entry is list of (lead_idx, coeff)
SPATIAL_CHANNELS_STD12: list[tuple[tuple[int, float], ...]] = [
    ((0, 1.0),),   # I
    ((1, 1.0),),   # II
    ((2, 1.0),),   # III
    ((3, 1.0),),   # aVR
    ((4, 1.0),),   # aVL
    ((5, 1.0),),   # aVF
    ((6, 1.0),),   # V1
    ((7, 1.0),),   # V2
    ((8, 1.0),),   # V3
    ((9, 1.0),),   # V4
    ((10, 1.0),),  # V5
    ((11, 1.0),),  # V6
    # Cross-lead clinical contrasts (reciprocal ST, R progression, BBB discordance, territorial sums)
    ((1, 0.5), (2, 0.5), (5, 0.5)),          # Inferior territory (II+III+aVF)/2
    ((6, 0.5), (7, 0.5), (8, 0.5)),          # Anteroseptal (V1+V2+V3)/2
    ((9, 0.5), (10, 0.5), (11, 0.5)),        # Anterolateral (V4+V5+V6)/2
    ((1, 0.7), (4, -0.7)),                   # Inferior vs High-lateral reciprocal (II - aVL)
    ((6, 0.7), (11, -0.7)),                  # V1 - V6 (RBBB vs LBBB polarity)
    ((6, 0.7), (11, 0.7)),                   # V1 + V6 (concordance / LVH)
    ((7, -0.7), (9, 0.7)),                   # V4 - V2 (precordial R progression)
    ((8, -0.7), (10, 0.7)),                  # V5 - V3 (lateral progression)
    ((0, 0.7), (5, 0.7)),                    # Frontal diagonal (I + aVF)
    ((0, 0.7), (5, -0.7)),                   # Frontal anti-diagonal (I - aVF, axis shift)
    ((1, 0.7), (6, 0.7)),                    # Atrial P/f emphasis (II + V1)
    ((3, 0.7), (10, 0.7)),                   # aVR + V5 (subendocardial ischemia / left main)
]

SPATIAL_CHANNELS_LIMB6: list[tuple[tuple[int, float], ...]] = [
    ((0, 1.0),),   # I
    ((1, 1.0),),   # II
    ((2, 1.0),),   # III
    ((3, 1.0),),   # aVR
    ((4, 1.0),),   # aVL
    ((5, 1.0),),   # aVF
    ((1, 0.5), (2, 0.5), (5, 0.5)),  # Inferior sum
    ((0, 0.7), (4, 0.7)),            # High-lateral sum (I + aVL)
    ((1, 0.7), (4, -0.7)),           # Inferior - High-lateral reciprocal
    ((0, 0.7), (5, 0.7)),            # Frontal diagonal (I + aVF)
    ((0, 0.7), (5, -0.7)),           # Frontal anti-diagonal (I - aVF)
    ((1, 0.7), (3, -0.7)),           # II - aVR (main frontal axis)
]

# Fixed 1024-pt FFT frequency bands (at fs=100 Hz, bin df = 100/1024 = 0.09765625 Hz)
SPECTRAL_BANDS_HZ = (
    (0.5, 2.0),   # T-wave / baseline
    (2.0, 4.0),   # T-wave / slow flutter
    (4.0, 6.5),   # Atrial flutter (240-390 bpm) / f-waves
    (6.5, 9.5),   # AFIB fibrillatory band (390-570 bpm)
    (9.5, 15.0),  # QRS low / wide QRS
    (15.0, 22.0), # QRS core
    (22.0, 32.0), # Sharp QRS / notching
    (32.0, 45.0), # High-freq / pacing spikes / EMG
)


def moving_average_1d(x: np.ndarray, radius: int) -> np.ndarray:
    """Exact prefix-sum symmetric moving average with clamped edges (1-to-1 Kotlin portable)."""
    n = x.shape[-1]
    if radius <= 0 or n == 0:
        return x.copy()
    if x.ndim == 1:
        cs = np.empty(n + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(x, dtype=np.float64, out=cs[1:])
        idx = np.arange(n)
        lo = np.maximum(0, idx - radius)
        hi = np.minimum(n, idx + radius + 1)
        return ((cs[hi] - cs[lo]) / (hi - lo)).astype(np.float32)
    else:
        cs = np.empty((x.shape[0], n + 1), dtype=np.float64)
        cs[:, 0] = 0.0
        np.cumsum(x, axis=1, dtype=np.float64, out=cs[:, 1:])
        idx = np.arange(n)
        lo = np.maximum(0, idx - radius)
        hi = np.minimum(n, idx + radius + 1)
        return ((cs[:, hi] - cs[:, lo]) / (hi - lo)[None, :]).astype(np.float32)


def compute_derivatives(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central 1st and 2nd differences along axis=-1."""
    dx = np.empty_like(x)
    dx[:, 1:-1] = 0.5 * (x[:, 2:] - x[:, :-2])
    dx[:, 0] = x[:, 1] - x[:, 0]
    dx[:, -1] = x[:, -1] - x[:, -2]

    ddx = np.zeros_like(x)
    ddx[:, 1:-1] = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    return dx, ddx


def detect_r_peaks_100hz(x_clean: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Deterministic multi-lead R-peak detector at 100 Hz (greedy NMS + energy refinement)."""
    n = x_clean.shape[1]
    sv = np.sqrt(np.mean(dx * dx, axis=0))
    sv_env = moving_average_1d(sv, 3)  # 70 ms smoothing
    v_energy = np.sqrt(np.mean(x_clean * x_clean, axis=0))

    p98 = float(np.percentile(sv_env, 98))
    med = float(np.median(sv_env))
    thr = max(0.30 * p98, 2.6 * med, 0.012)

    # Local maxima above threshold
    cand = []
    for t in range(2, n - 2):
        v = float(sv_env[t])
        if v >= thr and v >= float(sv_env[t - 1]) and v >= float(sv_env[t + 1]):
            cand.append((v, t))
    cand.sort(key=lambda pair: -pair[0])

    # Greedy NMS with 26-sample (260 ms) refractory period
    blocked = np.zeros(n, dtype=np.bool_)
    peaks = []
    for _, t in cand:
        if blocked[t]:
            continue
        # Refine to local max of multi-lead amplitude envelope within +-4 samples (40 ms)
        lo = max(1, t - 4)
        hi = min(n - 1, t + 5)
        best = lo + int(np.argmax(v_energy[lo:hi]))
        peaks.append(best)
        b_lo = max(0, best - 26)
        b_hi = min(n, best + 27)
        blocked[b_lo:b_hi] = True

    peaks.sort()
    return np.array(peaks, dtype=np.int32)


def _extract_v0_stats(x_raw: np.ndarray, x_clean: np.ndarray, dx: np.ndarray, ddx: np.ndarray) -> np.ndarray:
    """Per-lead distributional & derivative statistics (20 dims per lead)."""
    L, T = x_clean.shape
    feats = np.empty((L, 20), dtype=np.float32)
    drift = x_raw - x_clean
    for i in range(L):
        xc = x_clean[i]
        d1 = dx[i]
        d2 = ddx[i]
        q = np.percentile(xc, [2, 10, 25, 50, 75, 90, 98])
        std = float(np.std(xc))
        inv_s = 1.0 / (std + 1e-4)
        z = xc * inv_s
        skew = float(np.mean(z * z * z))
        kurt = float(np.mean(z * z * z * z))
        zc_x = float(np.sum((xc[:-1] * xc[1:]) < 0.0)) / T
        zc_d = float(np.sum((d1[:-1] * d1[1:]) < 0.0)) / T
        feats[i] = (
            float(np.mean(xc)),
            std,
            float(np.mean(np.abs(xc))),
            float(np.sqrt(np.mean(xc * xc))),
            float(np.max(xc)),
            float(np.min(xc)),
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
            float(q[4]),
            float(q[5]),
            float(q[6]),
            math.copysign(math.log1p(abs(skew)), skew),
            math.log1p(max(0.0, kurt)),
            float(np.sqrt(np.mean(d1 * d1))),
            float(np.max(np.abs(d1))),
            float(np.sqrt(np.mean(d2 * d2))),
            zc_x,
            float(np.std(drift[i])),
        )
    return feats.ravel()


def _extract_v1_clinical(
    x_clean: np.ndarray,
    dx: np.ndarray,
    peaks: np.ndarray,
    mode: Mode,
) -> tuple[np.ndarray, np.ndarray]:
    """Beat-synchronized template, RR/HRV, ectopic beat delta, atrial coherence & clinical morphology.

    Returns:
      feats: 1D float32 feature vector
      tpl:   float32 [L, 76] median beat template (offset -30..+45 around R) for v2 template kernels
    """
    L, T = x_clean.shape
    PRE = 30
    POST = 45
    W = PRE + POST + 1  # 76 samples (-300ms .. +450ms)

    # 1. RR & Rhythm dynamics (30 dims)
    n_beats = len(peaks)
    rhythm = np.zeros(30, dtype=np.float32)
    rhythm[0] = float(n_beats)
    rr_med = 80.0  # default 75 bpm = 80 samples at 100 Hz

    if n_beats >= 2:
        rr = np.diff(peaks).astype(np.float64) * 10.0  # ms
        rr_med = float(np.median(rr)) / 10.0
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
        rr_min = float(np.min(rr))
        rr_max = float(np.max(rr))
        rr_q25, rr_q75 = np.percentile(rr, [25, 75])
        rr_iqr = float(rr_q75 - rr_q25)
        hr_med = 60000.0 / max(rr_med * 10.0, 150.0)
        hr_mean = 60000.0 / max(rr_mean, 150.0)
        hr_min = 60000.0 / max(rr_max, 150.0)
        hr_max = 60000.0 / max(rr_min, 150.0)

        rhythm[1] = hr_mean
        rhythm[2] = hr_med
        rhythm[3] = hr_min
        rhythm[4] = hr_max
        rhythm[5] = rr_mean
        rhythm[6] = rr_med * 10.0
        rhythm[7] = rr_std
        rhythm[8] = rr_iqr
        rhythm[9] = rr_min
        rhythm[10] = rr_max
        rhythm[11] = rr_max - rr_min
        rhythm[12] = rr_std / (rr_mean + 1e-3)
        rhythm[13] = rr_iqr / (rr_med * 10.0 + 1e-3)
        rhythm[14] = rr_min / (rr_med * 10.0 + 1e-3)
        rhythm[15] = rr_max / (rr_med * 10.0 + 1e-3)

        med_ms = rr_med * 10.0
        short80 = rr < 0.80 * med_ms
        short88 = rr < 0.88 * med_ms
        long118 = rr > 1.18 * med_ms
        long130 = rr > 1.30 * med_ms
        rhythm[16] = float(np.mean(short80))
        rhythm[17] = float(np.mean(short88))
        rhythm[18] = float(np.mean(long118))
        rhythm[19] = float(np.mean(long130))

        if len(rr) >= 2:
            drr = np.diff(rr)
            rmssd = float(np.sqrt(np.mean(drr * drr)))
            sd1 = rmssd / math.sqrt(2.0)
            s_val = 2.0 * rr_std * rr_std - 0.5 * rmssd * rmssd
            sd2 = math.sqrt(max(0.0, s_val))
            rhythm[20] = rmssd
            rhythm[21] = rmssd / (rr_mean + 1e-3)
            rhythm[22] = float(np.mean(np.abs(drr) > 20.0))
            rhythm[23] = float(np.mean(np.abs(drr) > 50.0))
            rhythm[24] = float(np.mean(np.abs(drr) > 100.0))
            rhythm[25] = sd1
            rhythm[26] = sd2
            rhythm[27] = sd1 / (sd2 + 1.0)
            # Short followed by compensatory pause (PVC/PAC hallmark)
            rhythm[28] = float(np.mean(short88[:-1] & long118[1:]))
            # Lag-1 autocorrelation (negative in bigeminy, ~0 in AFIB, positive in respiratory sinus arrhythmia)
            if len(rr) >= 4 and rr_std > 1e-3:
                rc = rr - rr_mean
                denom = float(np.dot(rc, rc)) + 1e-6
                rhythm[29] = float(np.dot(rc[:-1], rc[1:]) / denom)

    # 2. Extract aligned beats (interior beats padded if needed)
    valid_peaks = [int(p) for p in peaks if p >= PRE and p + POST < T]
    if not valid_peaks and n_beats > 0:
        valid_peaks = [int(p) for p in peaks]

    if valid_peaks:
        beats = np.empty((len(valid_peaks), L, W), dtype=np.float32)
        for bi, p in enumerate(valid_peaks):
            s0 = p - PRE
            s1 = p + POST + 1
            if s0 >= 0 and s1 <= T:
                seg = x_clean[:, s0:s1]
            else:
                seg = np.zeros((L, W), dtype=np.float32)
                dst0 = max(0, -s0)
                src0 = max(0, s0)
                src1 = min(T, s1)
                seg[:, dst0 : dst0 + (src1 - src0)] = x_clean[:, src0:src1]
            # Local PR-segment baseline subtraction (samples PRE-12..PRE-7 = -120ms..-70ms)
            pr_base = np.median(seg[:, PRE - 12 : PRE - 6], axis=1, keepdims=True)
            beats[bi] = seg - pr_base

        tpl = np.median(beats, axis=0).astype(np.float32)  # [L, W]
        if len(valid_peaks) >= 3:
            q25 = np.percentile(beats, 25, axis=0)
            q75 = np.percentile(beats, 75, axis=0)
            tpl_iqr = (q75 - q25).astype(np.float32)
        else:
            tpl_iqr = np.zeros((L, W), dtype=np.float32)
    else:
        beats = np.zeros((1, L, W), dtype=np.float32)
        tpl = np.zeros((L, W), dtype=np.float32)
        tpl_iqr = np.zeros((L, W), dtype=np.float32)

    # 3. Inter-beat morphology stability & Ectopic (outlier) beat detection (14 dims + 6*L outlier deltas)
    stability = np.zeros(14, dtype=np.float32)
    outlier_delta_summary = np.zeros((L, 6), dtype=np.float32)
    qrs_slice = slice(PRE - 8, PRE + 13)  # -80ms .. +120ms
    tpl_qrs = tpl[:, qrs_slice].ravel()
    tpl_qrs_norm = float(np.linalg.norm(tpl_qrs)) + 1e-6

    if len(valid_peaks) >= 2:
        corrs = np.empty(len(valid_peaks), dtype=np.float32)
        amp_ratios = np.empty(len(valid_peaks), dtype=np.float32)
        for bi in range(len(valid_peaks)):
            bq = beats[bi, :, qrs_slice].ravel()
            bn = float(np.linalg.norm(bq)) + 1e-6
            corrs[bi] = float(np.dot(bq, tpl_qrs) / (bn * tpl_qrs_norm))
            amp_ratios[bi] = bn / tpl_qrs_norm

        worst_idx = int(np.argmin(corrs))
        stability[0] = float(np.min(corrs))
        stability[1] = float(np.percentile(corrs, 10))
        stability[2] = float(np.percentile(corrs, 25))
        stability[3] = float(np.median(corrs))
        stability[4] = float(np.mean(corrs))
        stability[5] = float(np.std(corrs))
        stability[6] = float(np.mean(corrs < 0.85))
        stability[7] = float(np.mean(corrs < 0.70))
        stability[8] = float(np.std(amp_ratios))
        stability[9] = float(np.max(amp_ratios) - np.min(amp_ratios))

        # Outlier beat difference vs median template in 6 physiological sub-windows
        diff_out = beats[worst_idx] - tpl  # [L, W]
        sub_wins = ((6, 22), (22, 28), (28, 34), (34, 42), (42, 54), (54, 74))
        for wi, (a, b) in enumerate(sub_wins):
            outlier_delta_summary[:, wi] = np.sqrt(np.mean(diff_out[:, a:b] ** 2, axis=1))

    # 4. Atrial / P-wave coherence & TQ-masked fibrillatory oscillation (crucial for AFIB/AFLT/SR/AVB)
    # P window: PRE-24 .. PRE-8 (-240ms .. -80ms)
    p_tpl = tpl[:, PRE - 24 : PRE - 7]
    p_coh_energy = float(np.mean(p_tpl * p_tpl))
    p_iqr_energy = float(np.mean(tpl_iqr[:, PRE - 24 : PRE - 7] ** 2))
    stability[10] = p_coh_energy
    stability[11] = p_iqr_energy
    stability[12] = p_coh_energy / (p_iqr_energy + 1e-5)  # High in SR, low in AFIB!

    # TQ mask over full 10s (exclude [peak-8 .. peak+26]) -> f-wave roughness
    tq_mask = np.ones(T, dtype=np.bool_)
    for p in peaks:
        tq_mask[max(0, int(p) - 8) : min(T, int(p) + 27)] = False
    if int(np.sum(tq_mask)) >= 50:
        # Use II (1), aVF (5), and V1 (6 if std12 else III=2)
        atrial_leads = [1, 5, 6] if mode == "std12" else [1, 5, 2]
        tq_seg = x_clean[atrial_leads][:, tq_mask]
        tq_d = dx[atrial_leads][:, tq_mask]
        stability[13] = float(np.sqrt(np.mean(tq_d * tq_d)) / (np.sqrt(np.mean(tq_seg * tq_seg)) + 1e-4))

    # 5. Compact temporal profile of median beat + IQR + RR-warped T wave
    # 30 bins per lead:
    #   P-PR region (6 bins, 3-4 samples avg): [0..21]
    #   QRS-J high-res (16 raw samples, 10ms resolution): [22..37] (-80ms .. +70ms)
    #   ST-T region (8 bins, 4-5 samples avg): [38..75] (+80ms .. +450ms)
    p_edges = (0, 4, 8, 12, 16, 19, 22)
    st_edges = (38, 42, 46, 50, 55, 60, 65, 70, 76)
    tpl_profile = np.empty((L, 30), dtype=np.float32)
    for k in range(6):
        tpl_profile[:, k] = np.mean(tpl[:, p_edges[k] : p_edges[k + 1]], axis=1)
    tpl_profile[:, 6:22] = tpl[:, 22:38]
    for k in range(8):
        tpl_profile[:, 22 + k] = np.mean(tpl[:, st_edges[k] : st_edges[k + 1]], axis=1)

    # Inter-beat IQR across 6 windows per lead
    iqr_wins = ((6, 22), (22, 28), (28, 34), (34, 42), (42, 55), (55, 75))
    iqr_profile = np.empty((L, 6), dtype=np.float32)
    for k, (a, b) in enumerate(iqr_wins):
        iqr_profile[:, k] = np.mean(tpl_iqr[:, a:b], axis=1)

    # RR-normalized T-wave phase profile (6 bins across [0.14*RR .. 0.56*RR] after R) -> HR-invariant QT/T!
    rr_t_profile = np.zeros((L, 6), dtype=np.float32)
    rr_clamped = max(35.0, min(130.0, rr_med))
    for k in range(6):
        frac = 0.14 + k * (0.42 / 5.0)
        off = int(round(PRE + frac * rr_clamped))
        lo = max(PRE + 4, min(W - 2, off - 1))
        hi = min(W, lo + 3)
        rr_t_profile[:, k] = np.mean(tpl[:, lo:hi], axis=1)

    # 6. Per-lead clinical ECG measurements (24 dims per lead)
    lead_meas = np.empty((L, 24), dtype=np.float32)
    qrs_widths = np.empty(L, dtype=np.float32)
    r_amps = np.empty(L, dtype=np.float32)
    s_amps = np.empty(L, dtype=np.float32)
    q_amps = np.empty(L, dtype=np.float32)
    st60s = np.empty(L, dtype=np.float32)
    t_areas = np.empty(L, dtype=np.float32)
    p_areas = np.empty(L, dtype=np.float32)
    qrs_areas = np.empty(L, dtype=np.float32)

    for i in range(L):
        y = tpl[i]
        # P wave: [-24..-7] -> [6..23]
        p_seg = y[6:23]
        p_max = float(np.max(p_seg))
        p_min = float(np.min(p_seg))
        p_area = float(np.sum(p_seg))
        p_pk_idx = int(np.argmax(np.abs(p_seg)))  # PR proxy (distance from R = 24 - p_pk_idx)

        # QRS core: [-8..+11] -> [22..41]
        qrs_seg = y[22:41]
        r_rel = int(np.argmax(qrs_seg))
        r_idx = 22 + r_rel
        r_max = float(qrs_seg[r_rel])
        q_seg = y[22 : max(23, r_idx)]
        q_min = float(np.min(q_seg))
        s_seg = y[min(40, r_idx + 1) : 42]
        s_min = float(np.min(s_seg)) if len(s_seg) > 0 else 0.0
        qrs_min = float(np.min(qrs_seg))
        qrs_p2p = r_max - qrs_min
        qrs_area = float(np.sum(y[24:38]))

        # QRS width estimate: samples in [22..42] exceeding 15% of peak abs
        qrs_abs = np.abs(y[22:42])
        qrs_pk_abs = float(np.max(qrs_abs)) + 1e-5
        active = np.nonzero(qrs_abs >= 0.15 * qrs_pk_abs)[0]
        qrs_w = float((active[-1] - active[0] + 1) * 10.0) if len(active) > 0 else 80.0
        # QRS notch count (number of local extrema in QRS above 10% amplitude -> fQRS / BBB!)
        q_d = np.diff(y[23:40])
        notches = float(np.sum((q_d[:-1] * q_d[1:]) < 0.0))

        # Q width
        q_w = float(np.sum(q_seg <= -0.04) * 10.0)
        qr_ratio = abs(min(0.0, q_min)) / (max(0.05, r_max))
        rs_ratio = max(0.0, r_max) / (abs(min(0.0, s_min)) + 0.05)

        # ST measurements around J-point (use fixed +6..+14 after R, plus relative to detected QRS end)
        j_idx = min(44, max(33, 22 + (int(active[-1]) if len(active) > 0 else 12)))
        st_j = float(y[j_idx])
        st_j20 = float(y[min(W - 1, j_idx + 2)])
        st_j40 = float(y[min(W - 1, j_idx + 4)])
        st_j60 = float(y[min(W - 1, j_idx + 6)])
        st_j80 = float(y[min(W - 1, j_idx + 8)])
        st_slope = st_j80 - st_j
        st_arch = st_j40 - 0.5 * (st_j + st_j80)

        # T wave: [j_idx+6 .. min(W, PRE+45)]
        t_start = min(W - 5, j_idx + 5)
        t_seg = y[t_start:W]
        t_max = float(np.max(t_seg))
        t_min = float(np.min(t_seg))
        t_area = float(np.sum(t_seg))
        t_pk_pos = float(np.argmax(np.abs(t_seg))) * 10.0  # QT proxy offset from t_start

        qrs_widths[i] = qrs_w
        r_amps[i] = r_max
        s_amps[i] = abs(min(0.0, s_min))
        q_amps[i] = min(0.0, q_min)
        st60s[i] = st_j60
        t_areas[i] = t_area
        p_areas[i] = p_area
        qrs_areas[i] = qrs_area

        lead_meas[i] = (
            p_max, p_min, p_area, float(24 - p_pk_idx),
            q_min, q_w, qr_ratio,
            r_max, s_min, rs_ratio, qrs_p2p, qrs_area, qrs_w, notches,
            st_j, st_j20, st_j40, st_j60, st_j80, st_slope, st_arch,
            t_max, t_min, t_area + 0.001 * t_pk_pos,
        )

    # 7. Cross-lead physiological composite features
    # Frontal axes from I (0) and aVF (5)
    def axis_cos_sin(v_i: float, v_avf: float) -> tuple[float, float]:
        ang = math.atan2(2.0 * v_avf, math.sqrt(3.0) * v_i + 1e-7)
        return math.cos(ang), math.sin(ang)

    p_ax_c, p_ax_s = axis_cos_sin(float(p_areas[0]), float(p_areas[5]))
    qrs_ax_c, qrs_ax_s = axis_cos_sin(float(qrs_areas[0]), float(qrs_areas[5]))
    t_ax_c, t_ax_s = axis_cos_sin(float(t_areas[0]), float(t_areas[5]))
    qrs_t_cos = qrs_ax_c * t_ax_c + qrs_ax_s * t_ax_s  # Frontal QRS-T angle cosine!

    limb_p2p = lead_meas[:6, 10]
    inf_st_max = float(np.max(st60s[[1, 2, 5]]))
    inf_st_min = float(np.min(st60s[[1, 2, 5]]))
    hlat_st_max = float(np.max(st60s[[0, 4]]))
    hlat_st_min = float(np.min(st60s[[0, 4]]))

    composites = [
        p_ax_c, p_ax_s, qrs_ax_c, qrs_ax_s, t_ax_c, t_ax_s, qrs_t_cos,
        float(np.median(qrs_widths)),
        float(np.max(qrs_widths)),
        float(np.min(limb_p2p)),
        float(np.max(limb_p2p)),
        float(np.mean(limb_p2p)),
        inf_st_max, inf_st_min, hlat_st_max, hlat_st_min,
        inf_st_max - hlat_st_min,  # Inferior elevation + high-lateral reciprocal depression!
        hlat_st_max - inf_st_min,
        float(st60s[3]),           # aVR ST
        float(np.sum(q_amps[[1, 2, 5]] <= -0.10)),  # Inferior Q count
    ]

    if mode == "std12":
        prec_p2p = lead_meas[6:12, 10]
        sokolow = float(s_amps[6] + max(r_amps[10], r_amps[11]))
        cornell = float(r_amps[4] + s_amps[8])
        ant_st_max = float(np.max(st60s[6:10]))
        ant_st_min = float(np.min(st60s[6:10]))
        lat_st_max = float(np.max(st60s[[0, 4, 10, 11]]))
        lat_st_min = float(np.min(st60s[[0, 4, 10, 11]]))
        # Precordial R progression ratios V1..V6
        rs_prog = [float(r_amps[6 + k] / (r_amps[6 + k] + s_amps[6 + k] + 0.05)) for k in range(6)]
        # RBBB / LBBB discordance indicators
        v1_net = float(qrs_areas[6])
        v6_net = float(qrs_areas[11])
        composites.extend([
            float(np.min(prec_p2p)),
            float(np.max(prec_p2p)),
            float(np.mean(prec_p2p)),
            sokolow,
            cornell,
            ant_st_max, ant_st_min, lat_st_max, lat_st_min,
            ant_st_max - inf_st_min,
            float(np.sum(st60s <= -0.07)),
            float(np.sum(st60s >= 0.08)),
            float(np.sum(q_amps[6:12] <= -0.10)),
            v1_net, v6_net, v1_net * v6_net,
            float(np.median(qrs_widths[6:12])),
            *rs_prog,
        ])

    comp_arr = np.array(composites, dtype=np.float32)

    feats = np.concatenate([
        rhythm,
        stability,
        tpl_profile.ravel(),
        iqr_profile.ravel(),
        rr_t_profile.ravel(),
        outlier_delta_summary.ravel(),
        lead_meas.ravel(),
        comp_arr,
    ])
    return feats, tpl


def _extract_v2_spectral_and_kernels(
    x_clean: np.ndarray,
    tpl: np.ndarray,
    mode: Mode,
) -> np.ndarray:
    """Radix-2 1024-pt FFT spectral band powers + Multi-scale {-1, +2} dilated 1D kernels."""
    L, T = x_clean.shape

    # 1. Spectral band power via zero-padded 1024-pt real FFT (exact match to 1024-pt radix-2 FFT in Kotlin)
    padded = np.zeros((L, 1024), dtype=np.float32)
    padded[:, :T] = x_clean
    spec = np.fft.rfft(padded, axis=1)
    pwr = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float64)  # [L, 513]
    df = 100.0 / 1024.0
    tot_lo = int(math.ceil(0.5 / df))
    tot_hi = int(math.floor(45.0 / df)) + 1
    tot_pwr = np.sum(pwr[:, tot_lo:tot_hi], axis=1, keepdims=True) + 1e-8

    n_bands = len(SPECTRAL_BANDS_HZ)
    spec_feats = np.empty((L, n_bands * 2), dtype=np.float32)
    for bi, (f0, f1) in enumerate(SPECTRAL_BANDS_HZ):
        k0 = int(math.ceil(f0 / df))
        k1 = int(math.floor(f1 / df)) + 1
        bp = np.sum(pwr[:, k0:k1], axis=1)
        spec_feats[:, bi] = np.log1p(bp).astype(np.float32)
        spec_feats[:, n_bands + bi] = (bp / tot_pwr[:, 0]).astype(np.float32)

    # 2. Multi-scale {-1, +2} dilated 1D kernels on aligned median beat template [L, 76]
    # Apply to each lead's template (captures exact multi-scale QRS/ST/T/P morphology, notching, slurring)
    # Use 12 spatial template channels (all L leads) x 14 kernels x 3 dilations (1,2,4) -> compact & super expressive
    # Wait: even cleaner & faster: vectorized over all L leads at once!
    tpl_k_list = TEMPLATE_KERNELS_28[:14]  # 14 canonical length-9 zero-sum kernels
    tpl_dils = (1, 2, 4)
    W = tpl.shape[1]
    n_tk = len(tpl_k_list) * len(tpl_dils)
    tpl_conv_feats = np.empty((L, n_tk, 3), dtype=np.float32)  # max, min, mean_pos (energy)
    col = 0
    for d in tpl_dils:
        span = 8 * d
        out_len = W - span
        # Sum of all 9 dilated taps at each output position
        base_sum = np.zeros((L, out_len), dtype=np.float32)
        for tap in range(9):
            off = tap * d
            base_sum += tpl[:, off : off + out_len]
        for i0, i1, i2 in tpl_k_list:
            # z = 3*(x[i0] + x[i1] + x[i2]) - sum_all_9 (exact {-1, +2} kernel!)
            z = (
                3.0 * (
                    tpl[:, i0 * d : i0 * d + out_len]
                    + tpl[:, i1 * d : i1 * d + out_len]
                    + tpl[:, i2 * d : i2 * d + out_len]
                )
                - base_sum
            )
            tpl_conv_feats[:, col, 0] = np.max(z, axis=1)
            tpl_conv_feats[:, col, 1] = np.min(z, axis=1)
            tpl_conv_feats[:, col, 2] = np.mean(np.maximum(z, 0.0), axis=1)
            col += 1

    return np.concatenate([spec_feats.ravel(), tpl_conv_feats.ravel(), extract_signal_kernels(x_clean, mode)])


def extract_signal_kernels(x_clean: np.ndarray, mode: Mode) -> np.ndarray:
    """Full-record kernel block shared with the standalone timing ablation."""
    T = x_clean.shape[1]
    # Construct clinical spatial projections [C_sp, T]
    sp_spec = SPATIAL_CHANNELS_STD12 if mode == "std12" else SPATIAL_CHANNELS_LIMB6
    C_sp = len(sp_spec)
    sp = np.zeros((C_sp, T), dtype=np.float32)
    for ci, terms in enumerate(sp_spec):
        for ld, coeff in terms:
            sp[ci] += coeff * x_clean[ld]

    # For each spatial channel, assign a deterministic subset of kernels across 6 dilations (1,2,4,8,16,32)
    # 6 dilations x 3 kernels per (channel, dilation) -> 18 filters per spatial channel
    # Each filter outputs 4 pooling stats: PPV(>0.05), PPV(>0.25), max, mean_relu -> 72 dims/ch
    # std12: 24 * 72 = 1728 dims; limb6: 12 * 72 = 864 dims (ultra-fast in Kotlin!)
    n_k_per_d = 3
    sig_conv_feats = np.empty((C_sp, len(SIGNAL_DILATIONS), n_k_per_d, 4), dtype=np.float32)
    for di, d in enumerate(SIGNAL_DILATIONS):
        span = 8 * d
        out_len = T - span
        base_sum = np.zeros((C_sp, out_len), dtype=np.float32)
        for tap in range(9):
            off = tap * d
            base_sum += sp[:, off : off + out_len]
        for ki in range(n_k_per_d):
            for ci in range(C_sp):
                k_idx = (ci * 7 + di * 5 + ki * 13) % len(SIGNAL_KERNELS_42)
                i0, i1, i2 = SIGNAL_KERNELS_42[k_idx]
                z = (
                    3.0 * (
                        sp[ci, i0 * d : i0 * d + out_len]
                        + sp[ci, i1 * d : i1 * d + out_len]
                        + sp[ci, i2 * d : i2 * d + out_len]
                    )
                    - base_sum[ci]
                )
                sig_conv_feats[ci, di, ki, 0] = float(np.mean(z > 0.05))
                sig_conv_feats[ci, di, ki, 1] = float(np.mean(z > 0.25))
                sig_conv_feats[ci, di, ki, 2] = float(np.max(z))
                sig_conv_feats[ci, di, ki, 3] = float(np.mean(np.maximum(z, 0.0)))

    return sig_conv_feats.ravel()


def _extract_v3_targeted(
    x_raw: np.ndarray,
    x_clean: np.ndarray,
    peaks: np.ndarray,
    mode: Mode,
) -> np.ndarray:
    """Iteration-4 HL targeted clinical heuristics motivated by Fold-9 error analysis:
      1. Wide-baseline (1.61s) undistorted ST & digitalis scooping (STE_, STD_, DIG, ISC*, INJ*)
      2. Extended +580ms T-wave tail + Bazett/Fridericia QTc estimation (LNGQT, TAB_)
      3. P-terminal force in V1 & P-wave duration/notching in II (LAO/LAE, RAO/RAE)
      4. TQ-masked 3.5-6.5Hz narrowband flutter peakiness vs 6.5-10Hz AFIB energy (AFLT vs AFIB)
      5. Short-PR & early-QRS delta-wave upstroke slur ratio (WPW, IVCD, ABQRS)
    """
    L, T = x_raw.shape
    # 1. Wide 1.61s baseline (radius=80) preserves low-frequency ST elevation/depression without distortion
    wide_base = moving_average_1d(x_raw, 80)
    x_wide = x_raw - wide_base

    PRE = 30
    POST_EXT = 58  # +580 ms to capture long QT even at HR=55-60 bpm!
    W_EXT = PRE + POST_EXT + 1  # 89 samples

    valid_peaks = [int(p) for p in peaks if p >= PRE and p + POST_EXT < T]
    if not valid_peaks and len(peaks) > 0:
        valid_peaks = [int(p) for p in peaks]

    if valid_peaks:
        beats_w = np.empty((len(valid_peaks), L, W_EXT), dtype=np.float32)
        for bi, p in enumerate(valid_peaks):
            s0 = p - PRE
            s1 = p + POST_EXT + 1
            if s0 >= 0 and s1 <= T:
                seg = x_wide[:, s0:s1]
            else:
                seg = np.zeros((L, W_EXT), dtype=np.float32)
                dst0 = max(0, -s0)
                src0 = max(0, s0)
                src1 = min(T, s1)
                seg[:, dst0 : dst0 + (src1 - src0)] = x_wide[:, src0:src1]
            # Use TP/PR quiet reference [-14..-8] on wide-baseline signal
            pr_ref = np.median(seg[:, PRE - 14 : PRE - 7], axis=1, keepdims=True)
            beats_w[bi] = seg - pr_ref
        tpl_w = np.median(beats_w, axis=0).astype(np.float32)  # [L, 89]
    else:
        tpl_w = np.zeros((L, W_EXT), dtype=np.float32)

    # RR median for QTc
    if len(peaks) >= 2:
        rr_sec = float(np.median(np.diff(peaks))) / 100.0
    else:
        rr_sec = 0.80
    rr_sec = max(0.30, min(1.80, rr_sec))

    # Per-lead undistorted ST, scooping, late T tail, and QRS upstroke slur (10 dims/lead)
    lead_v3 = np.empty((L, 10), dtype=np.float32)
    st_j20_all = np.empty(L, dtype=np.float32)
    st_j60_all = np.empty(L, dtype=np.float32)
    for i in range(L):
        y = tpl_w[i]
        # Undistorted ST at fixed clinical offsets from R-peak (+60ms, +80ms, +100ms, +120ms)
        st20 = float(y[PRE + 6])
        st40 = float(y[PRE + 8])
        st60 = float(y[PRE + 10])
        st80 = float(y[PRE + 12])
        # Scooping / concavity index (DIG = negative scoop, acute STEMI = positive convex arch)
        scoop = st40 - 0.5 * (st20 + st80)
        # Extended late T-wave tail energy [+400ms .. +580ms] (elevated in LNGQT!)
        late_t_mean = float(np.mean(y[PRE + 40 : W_EXT]))
        late_t_abs = float(np.mean(np.abs(y[PRE + 40 : W_EXT])))
        # Early QRS slur vs core QRS slope (WPW delta wave: broad low-slope ramp in [-8..-3] before R)
        early_slope = float(np.max(np.abs(np.diff(y[PRE - 8 : PRE - 2]))))
        core_slope = float(np.max(np.abs(np.diff(y[PRE - 3 : PRE + 4])))) + 1e-4
        slur_ratio = early_slope / core_slope
        # P-wave negative terminal force (depth * duration of negative P in [-18..-7])
        p_tail = y[PRE - 18 : PRE - 6]
        p_neg_area = float(np.sum(np.minimum(p_tail, 0.0)))

        st_j20_all[i] = st20
        st_j60_all[i] = st60
        lead_v3[i] = (
            st20, st40, st60, st80, scoop,
            late_t_mean, late_t_abs,
            early_slope, slur_ratio, p_neg_area,
        )

    # Global QT / QTc heuristic via multi-lead RMS envelope on extended template [0..89]
    rms_env = np.sqrt(np.mean(tpl_w * tpl_w, axis=0))
    # QRS onset: first point in [PRE-12..PRE] >= 12% of QRS peak
    qrs_pk = float(np.max(rms_env[PRE - 5 : PRE + 6])) + 1e-5
    qrs_on = PRE - 4
    for k in range(PRE - 12, PRE + 1):
        if rms_env[k] >= 0.12 * qrs_pk:
            qrs_on = k
            break
    # QRS offset: last point in [PRE..PRE+14] >= 12% of QRS peak
    qrs_off = PRE + 5
    for k in range(PRE + 14, PRE - 1, -1):
        if rms_env[k] >= 0.12 * qrs_pk:
            qrs_off = k
            break
    # T-wave peak in [qrs_off+6 .. min(W_EXT-4, PRE + int(0.62*rr_sec*100))]
    t_lo = min(W_EXT - 6, qrs_off + 6)
    t_hi = min(W_EXT - 2, max(t_lo + 8, PRE + int(round(0.64 * rr_sec * 100.0))))
    t_pk_idx = t_lo + int(np.argmax(rms_env[t_lo:t_hi]))
    t_pk_val = float(rms_env[t_pk_idx]) + 1e-5
    # T-end: steepest downward tangent intersection + 20%-threshold fallback
    t_end_idx = min(W_EXT - 1, t_pk_idx + 12)
    tail_end = min(W_EXT - 1, t_pk_idx + 22)
    if tail_end > t_pk_idx + 2:
        diffs = np.diff(rms_env[t_pk_idx : tail_end + 1])
        steep_rel = int(np.argmin(diffs))
        steep_slope = float(diffs[steep_rel])
        if steep_slope < -1e-4:
            k_steep = t_pk_idx + steep_rel
            base_tail = float(np.min(rms_env[k_steep : tail_end + 1]))
            t_end_est = k_steep + (float(rms_env[k_steep]) - base_tail) / (-steep_slope)
            t_end_idx = int(round(max(t_pk_idx + 2.0, min(float(W_EXT - 1), t_end_est))))

    qt_ms = float(max(200, (t_end_idx - qrs_on) * 10))
    qt_peak_ms = float(max(150, (t_pk_idx - qrs_on) * 10))
    qtc_bazett = qt_ms / math.sqrt(rr_sec)
    qtc_frid = qt_ms / (rr_sec ** (1.0 / 3.0))
    qrs_global_ms = float((qrs_off - qrs_on) * 10)
    # P-peak to QRS-onset (PR proxy on II=1)
    p_ii = tpl_w[1, PRE - 26 : PRE - 4]
    p_ii_pk = (PRE - 26) + int(np.argmax(np.abs(p_ii)))
    pr_ms_proxy = float(max(60, (qrs_on - p_ii_pk) * 10))
    p_ii_dur = float(np.sum(np.abs(p_ii) >= 0.25 * (float(np.max(np.abs(p_ii))) + 1e-5)) * 10.0)
    # P notching in II (LAO/LAE P-mitrale)
    p_ii_d = np.diff(p_ii)
    p_ii_notches = float(np.sum((p_ii_d[:-1] * p_ii_d[1:]) < 0.0))

    # TQ-masked narrowband flutter spectral peakiness (3.5-6.5 Hz vs 6.5-10 Hz)
    tq_sig = x_clean.copy()
    for p in peaks:
        lo = max(0, int(p) - 8)
        hi = min(T, int(p) + 25)
        tq_sig[:, lo:hi] = 0.0
    atrial_idx = [1, 2, 5, 6] if mode == "std12" else [1, 2, 5]
    pad_a = np.zeros((len(atrial_idx), 1024), dtype=np.float32)
    pad_a[:, :T] = tq_sig[atrial_idx]
    sp_a = np.fft.rfft(pad_a, axis=1)
    pw_a = (sp_a.real * sp_a.real + sp_a.imag * sp_a.imag).astype(np.float64)
    df = 100.0 / 1024.0
    k_fl0, k_fl1 = int(math.ceil(3.5 / df)), int(math.floor(6.5 / df)) + 1
    k_af0, k_af1 = int(math.ceil(6.5 / df)), int(math.floor(10.5 / df)) + 1
    fl_band = pw_a[:, k_fl0:k_fl1]
    af_band = pw_a[:, k_af0:k_af1]
    fl_sum = float(np.sum(fl_band)) + 1e-8
    af_sum = float(np.sum(af_band)) + 1e-8
    fl_peakiness = float(np.mean(np.max(fl_band, axis=1) / (np.mean(fl_band, axis=1) + 1e-8)))
    af_peakiness = float(np.mean(np.max(af_band, axis=1) / (np.mean(af_band, axis=1) + 1e-8)))
    fl_to_af_ratio = math.log((fl_sum + 1e-5) / (af_sum + 1e-5))

    # Undistorted global ST extremes & contiguous-lead STE/STD counts
    st_max_j20 = float(np.max(st_j20_all))
    st_min_j20 = float(np.min(st_j20_all))
    st_max_j60 = float(np.max(st_j60_all))
    st_min_j60 = float(np.min(st_j60_all))
    st_cnt_elev = float(np.sum(st_j60_all >= 0.08))
    st_cnt_depr = float(np.sum(st_j60_all <= -0.06))
    # Contiguous inferior STE (min of top-2 among II, III, aVF)
    inf_sorted = np.sort(st_j60_all[[1, 2, 5]])
    inf_ste_2nd = float(inf_sorted[-2])

    globals_v3 = [
        qt_ms, qt_peak_ms, qtc_bazett, qtc_frid, qrs_global_ms,
        pr_ms_proxy, p_ii_dur, p_ii_notches,
        math.log1p(fl_sum), math.log1p(af_sum), fl_peakiness, af_peakiness, fl_to_af_ratio,
        st_max_j20, st_min_j20, st_max_j60, st_min_j60, st_cnt_elev, st_cnt_depr, inf_ste_2nd,
    ]
    if mode == "std12":
        # PTF-V1 (classic LAO/LAE index), anterior contiguous STE, V1-V3 max STE
        ptf_v1 = float(lead_v3[6, 9])
        ant_sorted = np.sort(st_j60_all[6:10])
        ant_ste_2nd = float(ant_sorted[-2])
        lat_sorted = np.sort(st_j60_all[[0, 4, 10, 11]])
        lat_ste_2nd = float(lat_sorted[-2])
        globals_v3.extend([ptf_v1, ant_ste_2nd, lat_ste_2nd])

    return np.concatenate([lead_v3.ravel(), np.array(globals_v3, dtype=np.float32)]).astype(np.float32)


def extract_single_ecg(
    sig_mv: np.ndarray,
    mode: Mode = "std12",
    version: Literal["v0", "v1", "v2", "v3"] = "v3",
) -> np.ndarray:
    """Extract deterministic HL feature vector from a single 100 Hz 10s ECG [12, 1000] or [6, 1000]."""
    x_raw = sig_mv[:6] if mode == "limb6" else sig_mv[:12]
    x_raw = np.ascontiguousarray(x_raw, dtype=np.float32)

    # Zero-phase baseline removal (0.61s symmetric moving average)
    baseline = moving_average_1d(x_raw, 30)
    x_clean = x_raw - baseline
    dx, ddx = compute_derivatives(x_clean)

    f0 = _extract_v0_stats(x_raw, x_clean, dx, ddx)
    if version == "v0":
        return np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    peaks = detect_r_peaks_100hz(x_clean, dx)
    f1, tpl = _extract_v1_clinical(x_clean, dx, peaks, mode)
    if version == "v1":
        out = np.concatenate([f0, f1])
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    f2 = _extract_v2_spectral_and_kernels(x_clean, tpl, mode)
    if version == "v2":
        out = np.concatenate([f0, f1, f2])
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    f3 = _extract_v3_targeted(x_raw, x_clean, peaks, mode)
    # Place signed clinical v3 right after v1 so [0 : d0+d1+d3] is a single contiguous abs-expanded block!
    out = np.concatenate([f0, f1, f3, f2])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_v3_extra_only(sig_mv: np.ndarray, mode: Mode = "std12") -> np.ndarray:
    """Fast incremental helper: compute ONLY the v3 targeted block to append onto cached v2 features."""
    x_raw = sig_mv[:6] if mode == "limb6" else sig_mv[:12]
    x_raw = np.ascontiguousarray(x_raw, dtype=np.float32)
    x_clean = x_raw - moving_average_1d(x_raw, 30)
    dx, _ = compute_derivatives(x_clean)
    peaks = detect_r_peaks_100hz(x_clean, dx)
    f3 = _extract_v3_targeted(x_raw, x_clean, peaks, mode)
    return np.nan_to_num(f3, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def get_block_dims(mode: Mode = "std12") -> tuple[int, int, int, int]:
    """Return exact feature lengths (d_v0, d_v1_extra, d_v2_extra, d_v3_extra) for slicing."""
    dummy = np.zeros((12, 1000), dtype=np.float32)
    f0 = extract_single_ecg(dummy, mode=mode, version="v0")
    f1 = extract_single_ecg(dummy, mode=mode, version="v1")
    f2 = extract_single_ecg(dummy, mode=mode, version="v2")
    f3 = extract_single_ecg(dummy, mode=mode, version="v3")
    return len(f0), len(f1) - len(f0), len(f2) - len(f1), len(f3) - len(f2)


def _worker_slice(args: tuple[str, int, int, Mode, str]) -> np.ndarray:
    npy_path, start, end, mode, version = args
    sigs = np.load(npy_path, mmap_mode="r")
    if version == "v3_extra":
        first = extract_v3_extra_only(sigs[start], mode=mode)
        out = np.empty((end - start, len(first)), dtype=np.float32)
        out[0] = first
        for i in range(1, end - start):
            out[i] = extract_v3_extra_only(sigs[start + i], mode=mode)
        return out
    first = extract_single_ecg(sigs[start], mode=mode, version=version)  # type: ignore[arg-type]
    out = np.empty((end - start, len(first)), dtype=np.float32)
    out[0] = first
    for i in range(1, end - start):
        out[i] = extract_single_ecg(sigs[start + i], mode=mode, version=version)  # type: ignore[arg-type]
    return out


def extract_dataset_parallel(
    npy_path: str,
    n_total: int,
    mode: Mode = "std12",
    version: str = "v3",
    n_workers: int = 6,
) -> np.ndarray:
    if n_total <= 128 or n_workers <= 1:
        return _worker_slice((npy_path, 0, n_total, mode, version))

    chunk_size = max(256, (n_total + n_workers * 3 - 1) // (n_workers * 3))
    tasks = []
    for s in range(0, n_total, chunk_size):
        e = min(n_total, s + chunk_size)
        tasks.append((npy_path, s, e, mode, version))

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        parts = list(pool.map(_worker_slice, tasks))
    return np.vstack(parts)
