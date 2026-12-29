"""Zero-dataset 1-second verification & demo of the 777.6 KiB HL-ECG binary artifact.

Loads `assets/ecg_hl_v1.hlw` and runs both Standard-12 (509.0 KiB) and Limb-6 (268.6 KiB)
pure-code inference on the 8 real PTB-XL Fold-10 golden ECG waveforms in
`kotlin/test_data/ecg_hl_golden.json` (CC-BY 4.0 attributed to PTB-XL).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_external_chapman import load_hlw_binary, predict_hlw
from hl_features import extract_single_ecg

HLW_PATH = ROOT / "assets" / "ecg_hl_v1.hlw"
LABELS_PATH = ROOT / "assets" / "labels_all71.json"
GOLDEN_PATH = ROOT / "kotlin" / "test_data" / "ecg_hl_golden.json"
SUPER5 = ["NORM", "MI", "STTC", "CD", "HYP"]


def main() -> None:
    models = load_hlw_binary(HLW_PATH)
    labels71 = json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"]
    all76 = labels71 + [f"SUPER_{s}" for s in SUPER5]
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cases = golden["cases"]

    hlw_bytes = HLW_PATH.stat().st_size
    print(f"Loaded {HLW_PATH.name}: {hlw_bytes:,} bytes ({hlw_bytes / 1024:.2f} KiB) | modes=[std12, limb6]")
    print(f"Verifying {len(cases)} locked PTB-XL Fold-10 golden ECGs (zero NN, zero ONNX)...\n")

    max_diff_12 = 0.0
    max_diff_6 = 0.0
    t12_ms = []
    t6_ms = []

    for c in cases:
        sig12 = np.asarray(c["raw_uv_12x1000"], dtype=np.float32) / 1000.0  # [12, 1000] mV
        sig6 = sig12[:6]

        t0 = time.perf_counter()
        f12 = extract_single_ecg(sig12, mode="std12", version="v3")[None, :]
        p12 = predict_hlw(models[0], f12)[0]
        t12_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        f6 = extract_single_ecg(sig6, mode="limb6", version="v3")[None, :]
        p6 = predict_hlw(models[1], f6)[0]
        t6_ms.append((time.perf_counter() - t1) * 1000.0)

        ref12 = np.asarray(c["std12_probs_76"], dtype=np.float32)
        ref6 = np.asarray(c["limb6_probs_76"], dtype=np.float32)
        d12 = float(np.max(np.abs(p12 - ref12)))
        d6 = float(np.max(np.abs(p6 - ref6)))
        max_diff_12 = max(max_diff_12, d12)
        max_diff_6 = max(max_diff_6, d6)

        top3_idx = np.argsort(-p12[:71])[:3]
        top3 = ", ".join(f"{all76[i]}={p12[i]:.3f}" for i in top3_idx)
        print(f"  [{c['case_tag']:<6}] Std12 top-3: {top3:<38} | max|dp12|={d12:.2e}, max|dp6|={d6:.2e}")

    print(
        f"\n[OK] Verified {len(cases)} Fold-10 ECGs | max|dp| Std12={max_diff_12:.2e}, Limb6={max_diff_6:.2e} "
        f"| Python mean latency: Std12={np.mean(t12_ms):.2f} ms, Limb6={np.mean(t6_ms):.2f} ms"
    )
    assert max_diff_12 < 1e-5 and max_diff_6 < 1e-5, "Unexpected numerical drift!"


if __name__ == "__main__":
    main()
