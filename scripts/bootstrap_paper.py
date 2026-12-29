"""Paired cluster bootstrap for PTB-XL and the 4,000-record external evaluation."""
import argparse
import json
import zipfile

import numpy as np
from numba import njit
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_external_chapman import EXT_TASKS, EXT_ZIP, parse_chapman_hea
from prepare_paper_models import ANALYSIS, DATA_DIR, OUT_DIR, VARIANTS, mix
from public_ecg_models import PUBLIC

B = 5000
SEED = 20261229


def external_units(y):
    # Reproduce the original sampling order. The external headers have no patient linkage.
    rows = []
    with zipfile.ZipFile(EXT_ZIP) as archive:
        files = set(archive.namelist())
        for header in sorted(k for k in files if k.endswith(".hea") and k[:-4]+".mat" in files):
            parsed = parse_chapman_hea(archive.read(header).decode("utf-8", errors="ignore"))
            if parsed and parsed[-1]:
                rows.append((header, parsed[-1]))
    sample = np.sort(np.random.default_rng(2026).choice(len(rows), 4000, replace=False))
    expected = [[bool(rows[j][1] & ids) for _, ids, _ in EXT_TASKS] for j in sample]
    if not np.array_equal(expected, y):
        raise ValueError("External label order differs from the seed-2026 sample")
    units = np.array([rows[j][0].split("/")[-1] for j in sample])
    if len(np.unique(units)) != len(y):
        raise ValueError("Repeated external record IDs")
    print(f"External: {len(rows)} eligible, {len(units)} distinct sampled records")
    return units


def draws(units, seed):
    ids, inverse = np.unique(units, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = np.empty((B+1, len(units)), dtype=np.int16)
    weights[0] = 1
    for i in range(1, B+1):
        counts = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        weights[i] = counts[inverse]
    return weights


@njit
def ranks(y, scores, weights):
    # One descending sort per column. Apply each patient's multiplicity to all its rows.
    out = np.empty((len(weights), y.shape[1], 2))
    for j in range(y.shape[1]):
        order = np.argsort(-scores[:, j])
        ends = np.empty(len(order), dtype=np.bool_)
        for i, k in enumerate(order):
            ends[i] = i == len(order)-1 or scores[k, j] != scores[order[i+1], j]
        for b in range(len(weights)):
            pos = neg = tp = fp = 0
            discordant = ap = 0.
            for i, k in enumerate(order):
                cnt = weights[b, k]
                if y[k, j]:
                    pos += cnt
                else:
                    neg += cnt
                if ends[i]:
                    if pos:
                        # Half credit for ties, and precision at the end of the whole tie block.
                        discordant += pos * (fp + neg * 0.5)
                        ap += pos * (tp + pos) / (tp + fp + pos + neg)
                    tp += pos
                    fp += neg
                    pos = neg = 0
            if tp and fp:
                out[b, j, 0] = 1. - discordant / (tp * fp)
                out[b, j, 1] = ap / tp
            else:
                out[b, j, :] = np.nan
    return out


def ci(a):
    lo, hi = np.quantile(a[1:], [0.025, 0.975], axis=0)
    return {name: [float(a[0, i]), float(lo[i]), float(hi[i])] for i, name in enumerate(("auc", "ap"))}


def summarize(y, predictions, labels, units, weights):
    support = np.array([len(np.unique(units[y[:, j] > 0])) for j in range(len(labels))])
    common = support >= 10
    table, sens = {}, {}
    retained = None
    for name, p in predictions.items():
        if p.shape != y.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError(f"Invalid probabilities: {name}")
        raw = ranks(np.ascontiguousarray(y), np.ascontiguousarray(p), weights)
        # Verify the original estimate and a nonuniform cluster draw against scikit-learn.
        for b in (0, 1):
            for j in np.flatnonzero(np.isfinite(raw[b, :, 0])):
                ref = [metric(y[:, j], p[:, j], sample_weight=weights[b].astype(float))
                       for metric in (roc_auc_score, average_precision_score)]
                if not np.allclose(raw[b, j], ref, atol=1e-10, rtol=0):
                    raise ValueError((name, b, j, ref, raw[b, j]))
        retained = np.isfinite(raw[1:, :, 0]).sum(axis=1)
        table[name] = np.nanmean(raw, axis=1)
        if not common.all():
            stable = raw[:, common].mean(axis=1)
            sens[name] = stable
        print(name, np.round(table[name][0], 6), flush=True)

    def comparison(results):
        paired = {}
        for lhs, rhs in [("HL", "Inception"), ("HL", "SE"), ("HL", "Limb6"),
                         ("HL", "HHI-XR"), ("HL", "HHI-Inc"),
                         ("Pruned1800", "HL"), ("Pruned3000", "HL"), ("HL", "Kernels"),
                         ("HL+Inception", "Inception"), ("HL+SE", "SE"), ("HL+Founder", "Founder"),
                         ("HL+Inception", "HL"), ("HL+SE", "HL"), ("HL+Founder", "HL")]:
            if lhs in results and rhs in results:
                paired[lhs+" minus "+rhs] = ci(results[lhs] - results[rhs])
        return {"scores": {k: ci(v) for k, v in results.items()}, "paired": paired}

    summary = {"records": len(units), "units": len(np.unique(units)),
               "positive_units": dict(zip(labels, support.tolist())),
               "retained_min_median_max": np.quantile(retained, [0, 0.5, 1]).tolist(),
               "complete_draws": int((retained == len(labels)).sum()), **comparison(table)}
    if sens:
        summary["sensitivity"] = {"labels": int(common.sum()), **comparison(sens)}
        # A second sensitivity analysis conditions on all labels being estimable.
        full = np.r_[True, retained == len(labels)]
        if full.sum() > 100:
            summary["complete_only"] = comparison({k: v[full] for k, v in table.items()})
    return summary


def load(stem):
    return np.load(OUT_DIR / (stem + ".npy"))


def blends(pred, weight):
    for n in ("SE", "Inception"):
        pred["HL+"+n] = mix(pred["HL"], pred[n], 0.5)
    pred["HL+Founder"] = mix(pred["HL"][:, :71], pred["Founder"], weight)


def ptb(meta, weight):
    test = meta["folds"] == 10
    units = meta["patient_ids"][test]
    if np.intersect1d(units, meta["patient_ids"][~test]).size:
        raise ValueError("PTB-XL patient overlap")
    idx = np.load(DATA_DIR / "signals_500hz_f9_10_idx.npy")
    if not np.array_equal(idx[test[idx]], np.flatnonzero(test)):
        raise ValueError("ECGFounder record order")
    p = {"HL": load("hl_std12_f10_probs"), "Limb6": load("hl_limb6_f10_probs"),
         "Founder": load("ecgfounder_f9_10_probs")[test[idx]], "ResNet": load("resnet1d76_f10_probs"),
         "Inception": load("inception1d_sota_f10_probs"), "SE": load("se_xresnet1d_sota_f10_probs"),
         "HL+S23": load("hl_std12_rn_f10_probs")}
    blends(p, weight)
    for name in PUBLIC:
        p[name] = np.load(ANALYSIS / f"{name}_ptb.npy")
    for name in VARIANTS:
        p[name] = np.load(ANALYSIS / f"{name}.npz")["probs"]
    w = draws(units, SEED)
    fine = summarize(meta["y_all71"][test], {k: v[:, :71] for k, v in p.items()},
                     meta["labels71"].tolist(), units, w)
    groups = {k: v[:, 71:] for k, v in p.items() if v.shape[1] == 76}
    groups["S23"] = load("resnet_s23_all_probs")[test]
    broad = summarize(meta["y_super5"][test], groups, meta["super5"].tolist(), units, w)
    return {"ptb71": fine, "ptb5": broad}


def external(meta, weight):
    y = load("ext_chapman_y")
    units = external_units(y)
    labels = meta["labels71"].tolist()
    keep = [i for i, (_, _, code) in enumerate(EXT_TASKS)
            if not code.startswith("SUPER_") and 10 <= y[:, i].sum() < len(y)]
    codes = [EXT_TASKS[i][2] for i in keep]
    cols = [labels.index(c) for c in codes]
    p = {"HL": load("ext_chapman_p_hl_std12"), "Limb6": load("ext_chapman_p_hl_limb6"),
         "Founder": load("ext_chapman_p_founder"), "ResNet": load("ext_chapman_p_resnet76"),
         "Inception": load("inception1d_sota_ext_probs"), "SE": load("se_xresnet1d_sota_ext_probs")}
    blends(p, weight)
    p["HL+Founder065"] = mix(p["HL"][:, :71], p["Founder"], 0.65)
    for name in PUBLIC:
        p[name] = np.load(ANALYSIS / f"{name}_external.npy")
    return summarize(y[:, keep], {k: v[:, cols] for k, v in p.items()}, codes, units, draws(units, SEED+1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["ptb", "external", "both"], default="both")
    cohort = parser.parse_args().cohort
    meta = np.load(DATA_DIR / "labels.npz")
    weight = json.loads((ANALYSIS / "fusion.json").read_text())["w"]
    for task in ("external", "ptb"):
        if cohort not in ("both", task):
            continue
        results = {"replicates": B, "seed": SEED + int(task == "external"), "w_hl": weight,
                   "interval": "point, percentile 2.5%, percentile 97.5%"}
        if task == "external":
            results["unit"] = "distinct record (one per patient assumed)"
            results["external"] = external(meta, weight)
        else:
            results["unit"] = "patient_id"
            results.update(ptb(meta, weight))
        (ANALYSIS / f"bootstrap_{task}.json").write_text(json.dumps(results, indent=2, allow_nan=False))
