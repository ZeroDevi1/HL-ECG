"""Batch-one matched CPU timing. Requires the frozen models and cached ablations."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import json
import platform
from time import perf_counter_ns
import numpy as np
import onnxruntime as ort
import scipy
from scipy.signal import butter, sosfiltfilt
import torch
from threadpoolctl import threadpool_limits

from eval_baselines import RESNET_LEAD_MEAN_MV, RESNET_LEAD_STD_MV, RESNET_ONNX, FOUNDER_ONNX, sigmoid
from eval_external_chapman import HLW_PATH, load_hlw_binary
from hl_features import extract_single_ecg, extract_signal_kernels, moving_average_1d
from hl_solver import transform_stage1_features, transform_stage2_features
from prepare_paper_models import ANALYSIS, DATA_DIR, OUT_DIR, VARIANTS, mix
from public_ecg_models import FrozenECG, PUBLIC
from train_supervised_resnet76 import ResNet1D76

SEED = 20261229
WARMUP, N = 20, 256


def onnx(path):
    config = ort.SessionOptions()
    config.intra_op_num_threads = 1
    config.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=config, providers=["CPUExecutionProvider"])
    x_name = session.get_inputs()[0].name
    return lambda x: sigmoid(session.run(None, {x_name: x})[0])


def resnet_pair(path):
    # The local ResNet checkpoint includes two NumPy normalization arrays.
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                                           np.dtypes.Float32DType]):
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
    net = ResNet1D76().eval()
    net.load_state_dict(ckpt["state_dict"])
    mu, sd = np.asarray(ckpt["mean"]), np.asarray(ckpt["std"])
    return (lambda x: torch.from_numpy((x - mu) / sd),
            lambda x: torch.sigmoid(net(x)).numpy())


def hl_pair(name, model):
    mode = "limb6" if name == "Limb6" else "std12"
    version = {"Tiny": "v0", "Mini": "v1", "Compact": "v1"}.get(name, "v3")
    def features(x):
        if name == "Kernels":
            return extract_signal_kernels(x - moving_average_1d(x, 30), "std12")[None, :]
        f = extract_single_ecg(x, mode=mode, version=version)
        if name.startswith("Pruned"):
            f = f[model["keep"]]
        return f[None, :]

    def score(f):
        z = transform_stage1_features(f, model["mean"], model["inv_std"],
                                      bool(model["flags"] & 1), int(model["abs_lim"]))
        s = z @ model["w1"] + model["b1"]
        if model.get("w2") is not None:
            z2 = transform_stage2_features(s)
            s = z2 @ model["w2"] + model["b2"]
        return sigmoid(s * model["cal_a"] + model["cal_b"])
    return features, score


def make_models():
    combos = json.loads((ANALYSIS / "fusion.json").read_text())
    models = {}
    s23 = (lambda x: ((x - RESNET_LEAD_MEAN_MV[:, None]) / RESNET_LEAD_STD_MV[:, None])[None],
           onnx(RESNET_ONNX))
    models["S23"] = s23
    hp, lp = [butter(2, hz, btype=kind, fs=500, output="sos") for hz, kind in [(0.5, "highpass"), (50, "lowpass")]]

    def founder(x):
        z = sosfiltfilt(lp, sosfiltfilt(hp, x.astype(np.float64), axis=-1), axis=-1)
        sd = z.std(axis=-1, keepdims=True)
        return ((z-z.mean(axis=-1, keepdims=True)) / np.where(sd > 1e-8, sd, 1.)).astype(np.float32)[None]

    models["Founder"] = founder, onnx(FOUNDER_ONNX)
    models["ResNet"] = resnet_pair(OUT_DIR / "resnet1d76_ptbxl.pt")
    for name in PUBLIC:
        net = FrozenECG(name)
        models[name] = (lambda x: torch.from_numpy(x[None]), lambda t, m=net: m(t).numpy())
    packed = ANALYSIS / "public_hl.hlw"
    hlw_src = packed if packed.exists() else HLW_PATH
    if packed.exists() and packed.read_bytes() != HLW_PATH.read_bytes():
        raise ValueError("Published HL asset differs from the original")
    hlw = load_hlw_binary(hlw_src)
    for i, name in enumerate(("HL", "Limb6")):
        models[name] = hl_pair(name, hlw[i])
    for name in VARIANTS:
        with np.load(ANALYSIS / f"{name}.npz") as artifact:
            params = {k: artifact[k] for k in artifact.files if k != "probs"}
        models[name] = hl_pair(name, params)

    def mixed_score(x):
        return mix(models["HL"][1](x[0])[:, :71], models["Founder"][1](x[1]), combos["w"])
    models["HL+Founder"] = (lambda x: (models["HL"][0](x[0]), founder(x[1])), mixed_score)
    return models


def timed(name, pair, raw, native=None):
    pre, score = pair
    start = perf_counter_ns()
    if name == "Founder":
        data = raw
    else:
        small = native if native is not None else raw.reshape(12, 1000, 5).mean(axis=2)
        data = (small, raw) if name == "HL+Founder" else small
    features = pre(data)
    split = perf_counter_ns()
    p = score(features)
    end = perf_counter_ns()
    return p, (split-start, end-split, end-start)


def native_check(models, raw, picked, fold_positions):
    # Compare on the official 100 Hz files used for accuracy, before timing the 500 Hz pipeline.
    native = np.load(DATA_DIR / "signals_100hz_mv.npy", mmap_mode="r")
    files = {"ResNet":"resnet1d76_f10_probs", "HL":"hl_std12_f10_probs", "Limb6":"hl_limb6_f10_probs"}
    idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    gaps = {}
    for name, pair in models.items():
        if name in files:
            ref = np.load(OUT_DIR / (files[name]+".npy"))[fold_positions]
        elif name == "S23":
            ref = np.load(OUT_DIR / "resnet_s23_all_probs.npy")[idx[picked]]
        elif name == "Founder":
            ref = np.load(OUT_DIR / "ecgfounder_f9_10_probs.npy")[picked]
        elif name in PUBLIC:
            ref = np.load(ANALYSIS / f"{name}_ptb.npy")[fold_positions]
        elif name in VARIANTS:
            ref = np.load(ANALYSIS / f"{name}.npz")["probs"][fold_positions]
        else:
            continue
        pred = np.vstack([timed(name, pair, x, native[idx[k]].copy())[0] for x, k in zip(raw, picked)])
        gaps[name] = float(np.max(np.abs(ref - pred)))
    print("Native probability max absolute differences", gaps, flush=True)
    return gaps


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = make_models()
    idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    meta = np.load(DATA_DIR / "labels.npz")
    test = np.flatnonzero(meta["folds"][idx] == 10)
    rng = np.random.default_rng(SEED)
    positions = rng.choice(len(test), WARMUP+N, replace=False)
    chosen = test[positions]
    inputs = np.load(DATA_DIR / "signals_500hz_f9_10_mv.npy", mmap_mode="r")[chosen].copy()
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "numpy": np.__version__, "scipy": scipy.__version__, "torch": str(torch.__version__),
              "ort": ort.__version__, "threads": 1, "seed": SEED, "warmup": WARMUP, "n": N,
              "cpu": platform.processor()}
    gaps = native_check(models, inputs[:WARMUP], chosen[:WARMUP], positions[:WARMUP])
    report["native_max_abs_diff"] = gaps
    if not np.isfinite(list(gaps.values())).all() or max(gaps.values()) > 1e-3:
        raise ValueError("Review native probability alignment before timing")
    samples = {k: [] for k in models}
    names = list(models)
    for i, raw in enumerate(inputs):
        rng.shuffle(names)
        for name in names:
            p, dt = timed(name, models[name], raw)
            if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise ValueError(f"Invalid output from {name}")
            if i >= WARMUP:
                samples[name].append(dt)
        if (i+1) % 64 == 0:
            print("Records including warm-up:", i+1, flush=True)
    report["ms"] = {}
    for name, times in samples.items():
        a = np.asarray(times) * 1e-6
        report["ms"][name] = {
            part: dict(zip(["mean", "p50", "p95"], [v.mean(), *np.quantile(v, [0.5, 0.95])]))
            for part, v in zip(["prepare", "score", "total"], a.T)
        }
        print(name, report["ms"][name]["total"])
    np.savez(ANALYSIS / "latency_ns.npz", **samples)
    (ANALYSIS / "latency.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
