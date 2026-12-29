# HL-ECG: Compact Multi-Label ECG Classification with Beat Templates and Two-Stage Ridge Regression

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/main.pdf)
[![Model Size](https://img.shields.io/badge/Dual--Mode%20INT8%20Asset-777.6%20KiB-brightgreen.svg)](assets/ecg_hl_v1.hlw)
[![Matched CPU Latency](https://img.shields.io/badge/Std--12%20CPU%20p50-34.42%20ms-informational.svg)](results/matched/latency.json)

**Author:** Weihao Zhang — `demon.zwh@gmail.com`  
**Paper:** *HL-ECG: Compact Multi-Label ECG Classification with Beat Templates and Two-Stage Ridge Regression* ([PDF](paper/main.pdf) | [arXiv Source Bundle](paper/arxiv_hl_ecg_submission.tar.gz))

---

## Overview

HL-ECG is a compact non-neural classifier for multi-label 12-lead ECG scoring across 71 PTB-XL statements and 5 diagnostic groups (76 binary targets). Following iterative feature design guided by development-set feedback (*heuristic learning*), the pipeline combines beat-aligned morphology, rhythm statistics, 1,024-point FFT spectral bands, and fixed dilated $\{-1, +2\}$ convolutions with two closed-form ridge regression stages and per-label Platt calibration (fitted with damped Newton steps).

Quantized to signed 8-bit integers (`int8`), the dual-mode artifact ([`assets/ecg_hl_v1.hlw`](assets/ecg_hl_v1.hlw)) stores both **Standard-12** (**509.0 KiB** standalone) and **Limb-6** (**268.6 KiB** standalone) in **777.6 KiB** (`796,212` bytes), alongside a zero-dependency pure-Kotlin implementation (`1e-6` max absolute difference on the first 32 checked features and `3e-6` across all 76 probabilities on eight fold-10 examples).

![Fold-10 AUROC by Statement](paper/figures/fig2_critical_and_71class_profile.png)

---

## Key Results

### 1. PTB-XL Fold 10 ($N = 2{,}198$ recordings, $1{,}904$ patients)

All local models were fitted on folds 1–8, tuned on fold 9, and evaluated on fold 10. Paired 95% patient-level cluster bootstrap intervals (5,000 replicates, seed `20261229`) are stored in [`results/matched/bootstrap_ptb.json`](results/matched/bootstrap_ptb.json), and single-thread batch-one Python CPU latencies (256 fold-10 recordings, seed `20261229`) are stored in [`results/matched/latency.json`](results/matched/latency.json).

| Model | Storage | 71 AUROC (95% CI) | 71 AP | 71 F1 | 71 ECE | 5-Group AUROC | CPU p50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet_s23` | 761.6 KiB | — | — | — | — | 0.9210 | 3.73 |
| ECGFounder-All71 | 118.0 MiB | 0.8907 (0.8782–0.9022) | 0.2437 | 0.2518 | 0.09329 | — | 90.01 |
| ResNet1D-76 | 12.0 MiB | 0.9135 (0.9029–0.9256) | 0.3553 | 0.3427 | 0.01293 | 0.9145 | 28.12 |
| SE-xResNet1D | 10.15 MiB | 0.9250 (0.9148–0.9346) | 0.3594 | 0.3313 | 0.00823 | 0.9249 | — |
| Inception1D | 4.16 MiB | 0.9276 (0.9162–0.9392) | 0.3691 | 0.3444 | 0.00890 | 0.9292 | — |
| HL Limb-6 | 268.6 KiB | 0.8881 (0.8748–0.9004) | 0.2985 | 0.3011 | 0.00670 | 0.8914 | 20.29 |
| HL Pruned-1,800 | 261.5 KiB | 0.9265 (0.9167–0.9356) | 0.3603 | 0.3545 | 0.00710 | — | 34.66 |
| **HL Standard-12** | **509.0 KiB** | **0.9250 (0.9136–0.9348)** | **0.3673** | **0.3563** | **0.00684** | **0.9246** | **34.42** |
| HL + `resnet_s23` | — | 0.9255 (0.9139–0.9357) | 0.3721 | 0.3558 | 0.00711 | 0.9291 | — |
| HL + ECGFounder (`w=0.80`) | — | 0.9331 (0.9237–0.9420) | 0.3711 | 0.3523 | 0.00915 | — | 127.15 |
| HL + SE-xResNet1D (`w=0.50`) | — | 0.9353 (0.9258–0.9439) | 0.3937 | — | — | 0.9318 | — |
| **HL + Inception1D (`w=0.50`)** | **~4.66 MiB** | **0.9361 (0.9256–0.9468)** | **0.3944** | — | — | **0.9334** | — |

- Paired difference for `HL Standard-12 minus Inception1D`: `−0.0026` AUROC (`−0.0136` to `0.0078`), `−0.0018` AP (`−0.0234` to `0.0235`).
- Paired gain for `HL + Inception1D` over `Inception1D`: **`+0.0085` AUROC (`0.0053` to `0.0116`)** and **`+0.0253` AP (`0.0085` to `0.0461`)**.
- **Rare-label caveat:** At the selected thresholds, Standard-12 detected only 1/2 cases of `3AVB` (AUROC `0.9989`), 0/1 `2AVB`, and 0/3 `STE_` in fold 10, underscoring the gap between macro ranking metrics and fixed-threshold detection.

### 2. Frozen Public Fraunhofer HHI Checkpoints (Local Full-Record Evaluation)

Evaluated without parameter updates on full 10 s, 100 Hz inputs ([`results/matched/public_models.json`](results/matched/public_models.json)):

| Model | Params | PTB-XL 71 AUROC (95% CI) | PTB-XL 71 AP | External 22 AUROC (95% CI) | External 22 AP | CPU p50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Public xResNet (`xresnet_all`) | 0.93M | 0.9203 (0.9102–0.9294) | 0.3572 | 0.8444 (0.8354–0.8531) | 0.3196 | 11.00 |
| Public Inception (`inception_all`) | 18.60M | 0.9194 (0.9093–0.9278) | 0.3440 | 0.8302 (0.8210–0.8390) | 0.2919 | 69.65 |

### 3. External Evaluation on Chapman-Shaoxing + Ningbo ($N = 4{,}000$, 22 Mapped Statements)

Evaluated without external retraining or threshold tuning across 4,000 sampled recordings (seed `2026`, 5,000-replicate paired bootstrap in [`results/matched/bootstrap_external.json`](results/matched/bootstrap_external.json)):

| Model | `w` (HL) | Macro AUROC (95% CI) | Macro AP (95% CI) |
| :--- | ---: | ---: | ---: |
| Inception1D | — | 0.8387 (0.8304–0.8470) | 0.3001 (0.2898–0.3224) |
| ResNet1D-76 | — | 0.8407 (0.8326–0.8487) | 0.3144 (0.3013–0.3408) |
| ECGFounder-All71 | — | 0.8418 (0.8341–0.8496) | 0.2741 (0.2640–0.2990) |
| SE-xResNet1D | — | 0.8493 (0.8399–0.8581) | 0.3515 (0.3373–0.3762) |
| HL Limb-6 | — | 0.8362 (0.8252–0.8465) | 0.3321 (0.3208–0.3558) |
| **HL Standard-12** | — | **0.8508 (0.8414–0.8596)** | **0.3442 (0.3311–0.3711)** |
| HL + Inception1D | 0.50 | 0.8586 (0.8508–0.8662) | 0.3527 (0.3399–0.3791) |
| HL + SE-xResNet1D | 0.50 | 0.8665 (0.8582–0.8745) | 0.3844 (0.3705–0.4106) |
| HL + ECGFounder | 0.80 | 0.8713 (0.8641–0.8786) | 0.3705 (0.3570–0.3980) |

- Paired difference for `HL Standard-12 minus SE-xResNet1D`: `+0.0015` AUROC (`−0.0085` to `0.0116`) and `−0.0073` AP (`−0.0232` to `0.0130`), both intervals spanning zero.
- For HL + ECGFounder, `w = 0.80` was selected on PTB-XL fold 9; the earlier external weight `w = 0.65` (`0.8752` AUROC, `0.3705` AP) is reported strictly as a retrospective sensitivity check.

---

## Quick Start (No Dataset Download Required)

### 1. Run Pure-Code HL-ECG Inference in Python (`777.6 KiB` `.hlw`)

```bash
pip install -r requirements.txt
python scripts/verify_hlw_demo.py
```

This loads [`assets/ecg_hl_v1.hlw`](assets/ecg_hl_v1.hlw) and runs both Standard-12 and Limb-6 inference on the eight PTB-XL fold-10 golden waveforms in [`kotlin/test_data/ecg_hl_golden.json`](kotlin/test_data/ecg_hl_golden.json).

### 2. Regenerate Figures From Included JSON Results

```bash
python scripts/generate_paper_figures.py
```

### 3. Compile & Verify Standalone Pure-Kotlin Engine (`3.0e-6` Parity)

```bash
kotlinc kotlin/EcgHeuristicFeatureExtractor.kt kotlin/HlEcgEngine.kt kotlin/HlEcgParityTest.kt \
    -include-runtime -d hl_parity.jar
java -jar hl_parity.jar assets/ecg_hl_v1.hlw kotlin/test_data/ecg_hl_golden.json
```

---

## Full Benchmark Reproduction (PhysioNet Public Archives)

1. Download official PhysioNet archives (scripts stream directly from `.zip`):
   - **PTB-XL v1.0.3** (CC BY 4.0): place at `data/ptb-xl/ptb-xl-1.0.3.zip` — [PhysioNet link](https://physionet.org/content/ptb-xl/1.0.3/)
   - **ECG Arrhythmia v1.0.0** (Chapman-Shaoxing + Ningbo, CC BY 4.0): place at `data/chapman-ningbo/ecg-arrhythmia-1.0.0.zip` — [PhysioNet link](https://physionet.org/content/ecg-arrhythmia/1.0.0/)
2. Run the training, baseline, external, and matched evaluation scripts:

```bash
# Pack PTB-XL (official patient-disjoint folds 1-8 train / 9 dev / 10 test)
python scripts/prepare_ptbxl.py

# Stepwise HL feature sweep on fold 9
python scripts/run_hl_experiments.py

# Fit final Standard-12 + Limb-6 v3, quantize to INT8, export assets/ecg_hl_v1.hlw
python scripts/train_and_export_v3.py

# Storage/pruning ablations, full-record kernel baseline, and operating-point adjustments
python scripts/run_paper_benchmarks.py

# External evaluation on 4,000 Chapman-Shaoxing + Ningbo recordings
python scripts/eval_external_chapman.py

# Optional (GPU): reproduce same-split ResNet1D-76, Inception1D, and SE-xResNet1D
python scripts/train_supervised_resnet76.py
python scripts/train_sota_baselines.py
python scripts/eval_external_resnet76.py

# Frozen-model matched CPU latency, HHI public checkpoints, and 5,000-replicate bootstrap CIs
# See scripts/PAPER_EVALUATION.md for checkpoint placement and SHA-256 verification
python scripts/prepare_paper_models.py
python scripts/public_ecg_models.py
python scripts/benchmark_paper_cpu.py
python scripts/bootstrap_paper.py
```

---

## Repository Layout

```text
HL-ECG/
├── assets/
│   ├── ecg_hl_v1.hlw                     # 777.6 KiB dual-mode INT8 binary (Standard-12 + Limb-6)
│   └── labels_all71.json                 # Official 71 PTB-XL SCP codes
├── kotlin/
│   ├── EcgHeuristicFeatureExtractor.kt   # Zero-dependency pure-Kotlin feature extractor
│   ├── HlEcgEngine.kt                    # Standalone pure-Kotlin .hlw parser & inference engine
│   ├── HlEcgParityTest.kt                # Standalone JVM parity verifier (max |dp| = 3.0e-6)
│   └── test_data/ecg_hl_golden.json      # 8 PTB-XL fold-10 test ECGs (CC BY 4.0)
├── scripts/                              # Training, baseline, external, HHI, timing & bootstrap scripts
│   └── PAPER_EVALUATION.md               # Guide for frozen-model matched evaluation scripts
├── results/                              # Verified JSON benchmark summaries & Stage-2 W2 matrix
│   └── matched/                          # Fusion selection, HHI metadata, CPU timing & bootstrap CIs
└── paper/
    ├── main.pdf                          # Compiled 13-page manuscript
    ├── main.tex, main.bbl, references.bib
    ├── arxiv_hl_ecg_submission.tar.gz    # arXiv source tarball
    └── figures/                          # Vector PDF + 300-DPI PNG figures
```

---

## Citation

```bibtex
@misc{zhang2026hlecg,
  title  = {HL-ECG: Compact Multi-Label ECG Classification with Beat Templates and Two-Stage Ridge Regression},
  author = {Zhang, Weihao},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/ZeroDevi1/HL-ECG}
}
```

## Data Attribution & Clinical Safety Disclaimer

- Golden test waveforms in `kotlin/test_data/ecg_hl_golden.json` are derived from the public **PTB-XL** dataset (Wagner et al., *Scientific Data* 2020, DOI: `10.1038/s41597-020-0495-6`), licensed under **CC BY 4.0**. External evaluation uses **ECG Arrhythmia v1.0.0** (Chapman-Shaoxing + Ningbo, Zheng et al., *Scientific Data* 2020 / PhysioNet 2022, CC BY 4.0).
- **Clinical Safety Disclaimer:** HL-ECG is a research prototype evaluated retrospectively and is **not** a cleared or certified medical device. Automated ECG probabilities must never replace physician interpretation or clinical validation.
