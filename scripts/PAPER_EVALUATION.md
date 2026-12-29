# Frozen-Model Evaluation Scripts

Run all commands from the repository root. The four scripts below read cached waveforms, checkpoints, and archived predictions without invoking training. Complete datasets and neural checkpoints are not tracked in Git.

## Inputs and Sources

- [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) official patient-disjoint folds (`data/ptb-xl/`). Primary evaluation reads the original 100 Hz cache; ECGFounder and CPU timing read the 500 Hz cache.
- [ECG Arrhythmia v1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/) (`data/chapman-ningbo/ecg-arrhythmia-1.0.0.zip`), reconstructed with seed 2026 and verified against the 4,000-record label matrix. Headers provide no independent patient linkage.
- `assets/ecg_hl_v1.hlw` (if `results/matched/public_hl.hlw` is present, `benchmark_paper_cpu.py` verifies byte-for-byte equality against `assets/ecg_hl_v1.hlw`).
- Frozen public checkpoints from the [Fraunhofer HHI archive](https://datacloud.hhi.fraunhofer.de/s/gLkjQL94d7FXBbS): place `output/xresnet_all/checkpoints/best_model.ckpt` and `output/inception_all/checkpoints/best_model.ckpt` at `results/matched/xresnet_all.ckpt` and `results/matched/inception_all.ckpt`. `public_ecg_models.py` verifies SHA-256 digests and evaluates full 10 s inputs using the [XAI4ECG label order](https://github.com/hhi-aml/xai4ecg/blob/354e2249464ad3b2caf2b4a740f89cf9cce623ae/code/utils.py).
- Archived per-record probability arrays in `results/` and six local ablation caches (`Tiny`, `Mini`, `Kernels`, `Compact`, `Pruned1800`, `Pruned3000` `.npz` files) in `results/matched/`. Original weights for Inception1D, SE-xResNet1D, and HL + `resnet_s23` were not archived, so only accuracy and bootstrap intervals are reported for those runs.

## Execution

The published matched run used Python 3.14.3, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, Numba 0.67.0, PyTorch 2.11.0+cu128, and ONNX Runtime 1.32.0:

```bash
python scripts/prepare_paper_models.py
python scripts/public_ecg_models.py
python scripts/benchmark_paper_cpu.py
python scripts/bootstrap_paper.py
```

Compact summary outputs are tracked under `results/matched/`:

- `fusion.json`: fold-9 candidate fusion weights and AUROC values for HL + ECGFounder (`w = 0.80` selected on fold 9; `w = 0.65` retained only as a retrospective sensitivity check externally).
- `public_models.json`: HHI checkpoint versions, SHA-256 hashes, parameter counts, and development scores.
- `latency.json`: single-thread batch-one CPU latency summaries in milliseconds across 256 fold-10 recordings after 20 warm-up recordings (raw nanosecond samples are written to `latency_ns.npz`).
- `bootstrap_ptb.json` and `bootstrap_external.json`: 5,000-replicate paired cluster bootstrap summaries (`[point, 2.5%, 97.5%]`), including `paired` differences, `sensitivity` (labels with at least 10 positive patients), and `complete_only` draws.
