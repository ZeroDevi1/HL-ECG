"""Pack PTB-XL 1.0.3 directly from the official PhysioNet zip without extracting 43k files to NTFS.

Produces:
  data/ptb-xl/ptbxl_database.csv
  data/ptb-xl/scp_statements.csv
  data/ptb-xl/signals_100hz_mv.npy       float32 [N, 12, 1000]  (exact lead order I..aVF, V1..V6)
  data/ptb-xl/signals_500hz_f9_10_mv.npy float32 [N_9_10, 12, 5000] (Folds 9 & 10 for ECGFounder eval)
  data/ptb-xl/signals_500hz_f9_10_idx.npy int32  [N_9_10]       (row indices into signals_100hz_mv)
  data/ptb-xl/labels.npz                 y_all71, y_super5, folds, ecg_ids, patient_ids, ages, sexes
"""

from __future__ import annotations

import ast
import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ptb-xl"
ZIP_PATH = DATA_DIR / "ptb-xl-1.0.3.zip"
LABELS_71_PATH = ROOT / "assets" / "labels_all71.json"

STANDARD_12_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPER5_CODES = ["NORM", "MI", "STTC", "CD", "HYP"]


def parse_wfdb_from_bytes(hea_bytes: bytes, dat_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WFDB format-16 12-lead ECG directly from .hea + .dat bytes -> float32 [12, T] in mV."""
    lines = [
        ln.strip()
        for ln in hea_bytes.decode("ascii", errors="ignore").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    header0 = lines[0].split()
    n_sig = int(header0[1])
    fs = int(float(header0[2].split("/")[0]))
    n_samples = int(header0[3])

    gains = np.empty(n_sig, dtype=np.float32)
    baselines = np.empty(n_sig, dtype=np.float32)
    lead_names: list[str] = []

    for i in range(n_sig):
        parts = lines[1 + i].split()
        fmt = parts[1]
        if not fmt.startswith("16"):
            raise ValueError(f"Unsupported WFDB format: {fmt}")
        gain_field = parts[2]
        # Format: gain(baseline)/units or gain/units or gain
        baseline = 0.0
        if "(" in gain_field:
            g_str, rest = gain_field.split("(", 1)
            b_str = rest.split(")", 1)[0]
            gain = float(g_str)
            baseline = float(b_str)
        else:
            gain = float(gain_field.split("/", 1)[0])
        if gain == 0.0:
            gain = 200.0
        gains[i] = gain
        baselines[i] = baseline
        lead_names.append(parts[-1].upper())

    raw = np.frombuffer(dat_bytes, dtype="<i2")
    raw = raw.reshape(n_samples, n_sig)
    # Physical value in mV = (adc - baseline) / gain
    sig_mv = (raw.astype(np.float32) - baselines[None, :]) / gains[None, :]  # [T, n_sig]

    name_to_idx = {name: idx for idx, name in enumerate(lead_names)}
    order = [name_to_idx[ld] for ld in STANDARD_12_LEADS]
    out = np.ascontiguousarray(sig_mv[:, order].T, dtype=np.float32)  # [12, T]
    return out, fs


def verify_against_wfdb(zf: zipfile.ZipFile, prefix: str, df: pd.DataFrame, sig100: np.ndarray) -> None:
    import wfdb

    rng = np.random.default_rng(42)
    sample_rows = rng.choice(len(df), size=5, replace=False)
    max_err = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for row_idx in sample_rows:
            rel = df.iloc[row_idx]["filename_lr"]
            for ext in (".hea", ".dat"):
                src = f"{prefix}{rel}{ext}"
                dst = tmp_path / (Path(rel).name + ext)
                dst.write_bytes(zf.read(src))
            rec = wfdb.rdrecord(str(tmp_path / Path(rel).name))
            ref_names = [s.upper() for s in rec.sig_name]
            ref_order = [ref_names.index(ld) for ld in STANDARD_12_LEADS]
            ref = rec.p_signal[:, ref_order].T.astype(np.float32)
            err = float(np.max(np.abs(ref - sig100[row_idx])))
            max_err = max(max_err, err)
    print(f"[verify] Max abs diff vs wfdb.rdrecord across 5 random records: {max_err:.2e} mV")
    if max_err > 1e-4:
        raise RuntimeError(f"WFDB parity check failed: max_err={max_err}")


def main() -> None:
    t0 = time.time()
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Missing {ZIP_PATH}")

    labels71 = json.loads(LABELS_71_PATH.read_text(encoding="utf-8"))["labels"]
    assert len(labels71) == 71, f"Expected 71 labels, got {len(labels71)}"
    label71_to_idx = {c: i for i, c in enumerate(labels71)}
    super5_to_idx = {c: i for i, c in enumerate(SUPER5_CODES)}

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        db_member = next(n for n in names if n.endswith("ptbxl_database.csv"))
        scp_member = next(n for n in names if n.endswith("scp_statements.csv"))
        prefix = db_member[: -len("ptbxl_database.csv")]
        print(f"[zip] Detected prefix: '{prefix}', entries: {len(names)}")

        db_bytes = zf.read(db_member)
        scp_bytes = zf.read(scp_member)
        (DATA_DIR / "ptbxl_database.csv").write_bytes(db_bytes)
        (DATA_DIR / "scp_statements.csv").write_bytes(scp_bytes)

        df = pd.read_csv(io.BytesIO(db_bytes))
        scp_df = pd.read_csv(io.BytesIO(scp_bytes), index_col=0)
        diag_scp = scp_df[scp_df["diagnostic"] == 1.0]
        scp_to_super = diag_scp["diagnostic_class"].to_dict()

        # Verify all 71 codes exist in scp_statements.csv
        missing_71 = [c for c in labels71 if c not in scp_df.index]
        if missing_71:
            print(f"[warn] Codes in labels_all71 not in scp_statements.csv: {missing_71}")

        n = len(df)
        print(f"[meta] Records: {n}, folds distribution: {df['strat_fold'].value_counts().sort_index().to_dict()}")

        y_all71 = np.zeros((n, 71), dtype=np.uint8)
        y_super5 = np.zeros((n, 5), dtype=np.uint8)
        for i, raw_codes in enumerate(df["scp_codes"]):
            code_dict = ast.literal_eval(raw_codes)
            for code in code_dict.keys():
                idx71 = label71_to_idx.get(code)
                if idx71 is not None:
                    y_all71[i, idx71] = 1
                sc = scp_to_super.get(code)
                if sc in super5_to_idx:
                    y_super5[i, super5_to_idx[sc]] = 1

        folds = df["strat_fold"].to_numpy(dtype=np.uint8)
        ecg_ids = df["ecg_id"].to_numpy(dtype=np.int32)
        patient_ids = df["patient_id"].to_numpy(dtype=np.int32)
        ages = df["age"].fillna(-1).to_numpy(dtype=np.float32)
        sexes = df["sex"].fillna(-1).to_numpy(dtype=np.int8)

        # Verify patient-level disjointness across folds
        f_train_p = set(patient_ids[folds <= 8])
        f_dev_p = set(patient_ids[folds == 9])
        f_test_p = set(patient_ids[folds == 10])
        print(
            f"[split] Train={int((folds<=8).sum())}, Dev(F9)={int((folds==9).sum())}, "
            f"Test(F10)={int((folds==10).sum())} | patient overlaps: "
            f"tr∩dev={len(f_train_p & f_dev_p)}, tr∩te={len(f_train_p & f_test_p)}, dev∩te={len(f_dev_p & f_test_p)}"
        )

        # Pack 100 Hz signals (all 21,799 records)
        sig100_path = DATA_DIR / "signals_100hz_mv.npy"
        sig100 = np.empty((n, 12, 1000), dtype=np.float32)
        t_pack = time.time()
        for i, rel in enumerate(df["filename_lr"]):
            hea = zf.read(f"{prefix}{rel}.hea")
            dat = zf.read(f"{prefix}{rel}.dat")
            arr, fs = parse_wfdb_from_bytes(hea, dat)
            if fs != 100 or arr.shape != (12, 1000):
                raise ValueError(f"Unexpected 100Hz shape {arr.shape} fs={fs} for {rel}")
            sig100[i] = arr
            if (i + 1) % 5000 == 0 or i + 1 == n:
                print(f"  packed 100Hz: {i + 1}/{n} ({time.time() - t_pack:.1f}s)", flush=True)

        verify_against_wfdb(zf, prefix, df, sig100)
        np.save(sig100_path, sig100)
        print(f"[save] {sig100_path} ({sig100_path.stat().st_size / 1e6:.1f} MB)")

        # Pack 500 Hz signals for Folds 9 & 10 (needed for native ECGFounder-All71 500Hz evaluation)
        f9_10_idx = np.nonzero(folds >= 9)[0].astype(np.int32)
        sig500 = np.empty((len(f9_10_idx), 12, 5000), dtype=np.float32)
        t_500 = time.time()
        for k, row_idx in enumerate(f9_10_idx):
            rel = df.iloc[row_idx]["filename_hr"]
            hea = zf.read(f"{prefix}{rel}.hea")
            dat = zf.read(f"{prefix}{rel}.dat")
            arr, fs = parse_wfdb_from_bytes(hea, dat)
            if fs != 500 or arr.shape != (12, 5000):
                raise ValueError(f"Unexpected 500Hz shape {arr.shape} fs={fs} for {rel}")
            sig500[k] = arr
            if (k + 1) % 1000 == 0 or k + 1 == len(f9_10_idx):
                print(f"  packed 500Hz (F9+F10): {k + 1}/{len(f9_10_idx)} ({time.time() - t_500:.1f}s)", flush=True)

        sig500_path = DATA_DIR / "signals_500hz_f9_10_mv.npy"
        np.save(sig500_path, sig500)
        np.save(DATA_DIR / "signals_500hz_f9_10_idx.npy", f9_10_idx)
        print(f"[save] {sig500_path} ({sig500_path.stat().st_size / 1e6:.1f} MB)")

        labels_path = DATA_DIR / "labels.npz"
        np.savez_compressed(
            labels_path,
            y_all71=y_all71,
            y_super5=y_super5,
            folds=folds,
            ecg_ids=ecg_ids,
            patient_ids=patient_ids,
            ages=ages,
            sexes=sexes,
            labels71=np.array(labels71),
            super5=np.array(SUPER5_CODES),
        )
        print(f"[save] {labels_path} | super5 pos counts: {dict(zip(SUPER5_CODES, y_super5.sum(axis=0).tolist()))}")
        print(f"[done] Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
