# HL-ECG: Zero-Gradient Heuristic Learning for 71-Class Clinical 12-Lead ECG

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/main.pdf)
[![Model Size](https://img.shields.io/badge/Dual--Mode%20INT8%20Asset-777.6%20KiB-brightgreen.svg)](assets/ecg_hl_v1.hlw)
[![Runtime](https://img.shields.io/badge/Pure%20Kotlin%20Latency-11.69%20ms-informational.svg)](kotlin/HlEcgEngine.kt)

**Author:** Weihao Zhang (张伟豪) — `demon.zwh@gmail.com`  
**Paper:** *Zero-Gradient Heuristic Learning for 71-Class Clinical 12-Lead ECG: Matching Modern Deep Learning and Foundation Models in 777 KiB of Pure Code* ([PDF](paper/main.pdf) | [arXiv Source Bundle](paper/arxiv_hl_ecg_submission.tar.gz))

---

## Overview

Can a strictly **zero-neural-network, zero-gradient-descent, zero-runtime** pure-code classifier rival modern 2021–2026 deep convolutional networks and multi-million-recording ECG foundation models on fine-grained **71-class clinical ECG classification**?

Inspired by [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/), **HL-ECG** iteratively evolves deterministic electrophysiological signal processing programs (beat-synchronized median/outlier templates, RR/HRV and atrial coherence heuristics, 1024-pt FFT spectral bands, deterministic $\{-1,+2\}$ dilated 1D kernels) paired with **closed-form spectral ridge regression**, an **electrophysiological Stage-2 class co-occurrence verification** layer, and scale-invariant Platt calibration.

Quantized to symmetric `int8`, the complete dual-mode artifact ([`assets/ecg_hl_v1.hlw`](assets/ecg_hl_v1.hlw)) packs **both** a 76-target Standard-12 model (**509.0 KiB**) and a 76-target Limb-6 graceful-degradation model (**268.6 KiB**, unlocking right-precordial/posterior extended 12-lead ECGs) into **777.6 KiB**—running in **11.69 ms** (Std-12) and **6.20 ms** (Limb-6) in zero-dependency pure Kotlin with **$3.0 \times 10^{-6}$** Python↔Kotlin numerical parity.

![HL-ECG Iterative Trajectory and 2026 SOTA Byte-Efficiency Pareto Frontier](paper/figures/fig1_hl_evolution_and_pareto.png)

---

## Key Results

### 1. Direct Same-Environment Benchmark on Locked PTB-XL Fold 10 ($N = 2{,}198$)

All models below are trained strictly on PTB-XL Folds 1–8 (zero patient overlap), tuned on Fold 9, and evaluated once on locked Fold 10 inside one unified harness (`results/final_fold10_report.json`, `results/sota_baselines_report.json`, `results/paper_benchmarks_ptbxl.json`):

| Model | Paradigm / Runtime | Size | All-71 AUROC | All-71 AUPRC | All-71 F1 | All-71 ECE ↓ | Super-5 AUROC | CPU ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet_s23.onnx` (5c) | 1D-ResNet / Kotlin | 761.6 KiB | — | — | — | — | 0.9210 | 3.35 |
| **ECGFounder-All71** (deployed) | Net1D / ONNX Runtime | 118.0 MiB | 0.8907 | 0.2437 | 0.2518* | 0.09329 | — | 83.66 |
| **ResNet1D-76** (same split) | 1D-ResNet / PyTorch | 12.0 MiB | 0.9135 | 0.3553 | 0.3427 | 0.01293 | 0.9145 | 41.78 |
| **SE-xResNet1D** (reprod. SOTA) | SE-xResNet / PyTorch | 10.15 MiB | 0.9250 | 0.3594 | 0.3313 | 0.00823 | 0.9249 | 83.15 |
| **Inception1D** (reprod. SOTA) | Multi-scale CNN / PyTorch | 4.16 MiB | **0.9276** | **0.3691** | 0.3444 | 0.00890 | **0.9292** | 18.98 |
| **MiniROCKET-Only** (ablation) | Fixed kernels / Pure code | 143.3 KiB | 0.9059 | 0.3290 | 0.3357 | **0.00627** | 0.9074 | — |
| **HL-ECG Limb-6 v3** (6 leads) | Pure HL / Pure Kotlin | 268.6 KiB | 0.8881 | 0.2985 | 0.3011 | 0.00670 | 0.8914 | **6.20** |
| **HL-Pruned-1.8K** (`int8`) | Pure HL / Pure code | **261.5 KiB** | 0.9265 | 0.3603 | 0.3545 | 0.00710 | 0.9231 | — |
| **HL-ECG Std-12 v3** (`int8`) | **Pure HL / Pure Kotlin** | **509.0 KiB** | **0.9250** | **0.3673** | **0.3563** | 0.00684 | **0.9246** | **11.69** |
| *HL + ECGFounder* (logit blend) | Hybrid (HL + 71c FM) | 118.5 MiB | 0.9331 | 0.3711 | 0.3523 | 0.00915 | 0.9246 | ~95 |
| *HL + SE-xResNet1D* (50/50) | Hybrid (zero pretrain) | 10.65 MiB | 0.9353 | 0.3937 | — | — | 0.9318 | ~95 |
| ***HL + Inception1D*** (50/50) | **Hybrid (zero pretrain)** | **4.66 MiB** | **0.9361** | **0.3944** | — | — | **0.9334** | ~31 |

### 2. Positioning vs. Published 2021–2026 SOTA & Foundation Models (PTB-XL Fold 10)

Published literature benchmarks are quoted verbatim from Strodthoff et al. (IEEE JBHI 2021) and Al-Masud, Lopez Alcaraz & Strodthoff (**ICLR 2026**, [`arXiv:2509.25095`](https://arxiv.org/abs/2509.25095), Tables 2, 3, and 5):

| Model | Backbone / Paradigm | Params | Pretrain ECGs | FP32 / INT8 Size | All-71 FT | All-71 Frozen Linear | Super-5 FT |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ECGFM-KED** | CNN (Knowledge Dist.) | 9.7M | 800k | 37.0 MiB | 0.889 | 0.706 | 0.905 |
| **ST-MEM** (ICLR'24) | ViT (Masked AE) | 90.3M | 174k | 344.5 MiB | 0.908 | 0.908 | 0.901 |
| **HuBERT-ECG** | Transformer (MLM) | 97.2M | 9.1M | 370.8 MiB | 0.915 | 0.867 | 0.908 |
| **MERL** (ICML'24) | CNN (Contrastive) | 4.6M | 800k | 17.5 MiB | 0.925 | 0.883 | 0.930 |
| **xResNet1d-101 / Inception1d** | Classic Supervised CNN | — | 0 | — | 0.925 | — | 0.928 / 0.921 |
| **ECG-FM** | Transformer (Wav2Vec) | 93.9M | 1.5M | 358.2 MiB | 0.927 | 0.841 | 0.916 |
| **Net1D** (scratch) | Deep 1D CNN | 33.8M | 0 | 128.9 MiB | 0.929 | 0.929* | 0.924 |
| **ECGFounder** (FT) | Net1D (Sup. FM) | 33.8M | 10.7M | 128.9 MiB | 0.934 | 0.931 | 0.935 |
| **ECG-JEPA** | ViT (JEPA) | 87.2M | 174k | 332.6 MiB | 0.940 | 0.928 | 0.921 |
| **S4** (scratch) | State-Space Model | 2.2M | 0 | 8.4 MiB | 0.941 | 0.941* | 0.932 |
| **ECG-CPC** | SSM (Contrastive PC) | 3.8M | 10.7M | 14.5 MiB | **0.949** | 0.904 | **0.934** |
| **HL-Mini (Ours)** | Pure Code + Ridge | **0 NN** | **0** | **99.2 KiB** | — | **0.9171** | 0.9059 |
| **HL-Pruned-1.8K (Ours)** | Pure Code + Co-occ. | **0 NN** | **0** | **261.5 KiB** | — | **0.9265** | 0.9231 |
| **HL-ECG Std-12 (Ours)** | Pure Code + Co-occ. | **0 NN** | **0** | **509.0 KiB** | — | **0.9250** | 0.9246 |
| **HL + Inception1D (Ours)** | HL + Scratch CNN | 1.1M | **0** | **4.66 MiB** | **0.9361** | — | 0.9334 |

- **Zero-pretraining HL-ECG beats fine-tuned 90M–97M-parameter foundation transformers** (`ST-MEM`, `HuBERT-ECG`), matches `MERL` and `ECG-FM` at $35\times$–$1{,}400\times$ smaller footprint, and beats **6 of 8** foundation models under frozen linear probing.
- **Zero-pretraining `HL + Inception1D` (4.66 MiB, `0.9361`)** surpasses fine-tuned 33.8M-parameter `ECGFounder` (`0.934`).

### 3. Zero-Shot External Chinese Hospital Generalization ($N = 4{,}000$, 22 Shared Conditions)

Evaluated **completely zero-shot** (zero retraining or threshold adjustment) on 4,000 unseen 500 Hz ECGs from PhysioNet Chapman-Shaoxing + Ningbo (`results/external_chapman_zero_shot.json`, `results/sota_baselines_report.json`):

| Model | Size | Shared-22 Macro AUROC | Shared-22 Macro AUPRC | Key External Takeaway |
| :--- | ---: | ---: | ---: | :--- |
| **Inception1D** | 4.16 MiB | 0.8387 | 0.3001 | Strongest in-domain CNN suffers largest shift drop (`-8.89`) |
| **ResNet1D-76** | 12.0 MiB | 0.8407 | 0.3144 | Fair same-split 1D-ResNet |
| **ECGFounder-All71** | 118.0 MiB | 0.8418 | 0.2741 | Deployed foundation ONNX |
| **SE-xResNet1D** | 10.15 MiB | 0.8493 | **0.3515** | Strongest standalone neural AUPRC |
| **HL-Limb6 v3 (6 leads)** | **268.6 KiB** | 0.8362 | 0.3321 | Exceeds 3 twelve-lead neural baselines on AUPRC with 6 leads |
| **HL-Std12 v3 (Pure Code)** | **509.0 KiB** | **0.8508** | 0.3442 | **#1 standalone AUROC on unseen Chinese hospitals** |
| *HL + Inception1D (50/50)* | 4.66 MiB | 0.8586 | 0.3527 | `+1.99` AUROC / `+5.26` AUPRC over Inception1D |
| *HL + SE-xResNet1D (50/50)* | 10.65 MiB | 0.8665 | **0.3844** | **Best overall external AUPRC** |
| ***HL + ECGFounder*** (logit) | 118.5 MiB | **0.8752** | 0.3705 | **Best overall external AUROC (`+3.34` over ECGFounder)** |

![Stage-2 Co-occurrence Matrix and External Zero-Shot Hospital Generalization](paper/figures/fig3_cooccurrence_and_external.png)

---

## Quick Start (1-Second Demo, Zero Dataset Download Required)

### 1. Run Pure-Code HL-ECG Inference in Python (`777.6 KiB` `.hlw`)

```bash
pip install -r requirements.txt
python scripts/verify_hlw_demo.py
```

This loads [`assets/ecg_hl_v1.hlw`](assets/ecg_hl_v1.hlw) and runs both Std-12 and Limb-6 inference across the 8 real PTB-XL Fold-10 golden ECG waveforms in [`kotlin/test_data/ecg_hl_golden.json`](kotlin/test_data/ecg_hl_golden.json), verifying exact `0.00e+00` self-parity.

### 2. Regenerate All 4 Publication Figures From Included JSON Results

```bash
python scripts/generate_paper_figures.py
```

### 3. Compile & Verify Standalone Pure-Kotlin Engine (`3.0e-6` Parity, Zero Dependencies)

```bash
kotlinc kotlin/EcgHeuristicFeatureExtractor.kt kotlin/HlEcgEngine.kt kotlin/HlEcgParityTest.kt \
    -include-runtime -d hl_parity.jar
java -jar hl_parity.jar assets/ecg_hl_v1.hlw kotlin/test_data/ecg_hl_golden.json
```

Expected output:
```text
[HL-Kotlin-Parity OK] cases=8 hlw=777KiB maxFeat32Diff=0.000001 maxProbDiffStd12=0.000003 maxProbDiffLimb6=0.000003 avgMs(std12=11.69, limb6=6.20)
```

---

## Full Benchmark Reproduction (PhysioNet Public Archives)

1. Download official PhysioNet datasets (no manual zip extraction required—scripts stream directly from `.zip`):
   - **PTB-XL v1.0.3** (CC-BY 4.0): place at `data/ptb-xl/ptb-xl-1.0.3.zip` — [PhysioNet link](https://physionet.org/content/ptb-xl/1.0.3/)
   - **Chapman-Shaoxing + Ningbo v1.0.0** (CC-BY 4.0): place at `data/chapman-ningbo/ecg-arrhythmia-1.0.0.zip` — [PhysioNet link](https://physionet.org/content/ecg-arrhythmia/1.0.0/)
2. Run the leakage-free pipeline:

```bash
# Pack PTB-XL (official patient-stratified Folds 1-8 train / 9 dev / 10 locked test)
python scripts/prepare_ptbxl.py

# Stepwise HL iteration sweep on Fold 9 Dev
python scripts/run_hl_experiments.py

# Train final Std-12 + Limb-6 v3, quantize to INT8, export assets/ecg_hl_v1.hlw & golden parity JSON
python scripts/train_and_export_v3.py

# Byte-efficiency Pareto curve, MiniROCKET-only ablation, and zero-forgetting patching
python scripts/run_paper_benchmarks.py

# Zero-shot external validation on 4,000 unseen Chinese hospital ECGs
python scripts/eval_external_chapman.py

# Optional (GPU): reproduce same-split ResNet1D-76, Inception1D, and SE-xResNet1D SOTA baselines
python scripts/train_supervised_resnet76.py
python scripts/train_sota_baselines.py
python scripts/eval_external_resnet76.py

# Regenerate all 4 vector PDF + 300-DPI PNG figures
python scripts/generate_paper_figures.py
```

---

## Repository Layout

```text
HL-ECG/
├── assets/
│   ├── ecg_hl_v1.hlw                     # 777.6 KiB dual-mode INT8 binary (Std-12 + Limb-6)
│   └── labels_all71.json                 # Official 71 PTB-XL SCP codes
├── kotlin/
│   ├── EcgHeuristicFeatureExtractor.kt   # Zero-dependency pure-Kotlin v3 feature extractor
│   ├── HlEcgEngine.kt                    # Standalone pure-Kotlin .hlw parser & inference engine
│   ├── HlEcgParityTest.kt                # Standalone JVM parity verifier (max |dp| = 3.0e-6)
│   └── test_data/ecg_hl_golden.json      # 8 real PTB-XL Fold-10 test ECGs (CC-BY 4.0)
├── scripts/                              # Complete training, SOTA baseline, external eval & figure scripts
├── results/                              # Full verified JSON benchmark reports & Stage-2 W2 matrix
└── paper/
    ├── main.pdf                          # Compiled 13-page paper
    ├── main.tex, main.bbl, references.bib
    ├── arxiv_hl_ecg_submission.tar.gz    # Ready-to-upload arXiv / alphaXiv source tarball
    └── figures/                          # All 4 vector PDF + 300-DPI PNG figures
```

---

## Citation

```bibtex
@misc{zhang2026hlecg,
  title  = {Zero-Gradient Heuristic Learning for 71-Class Clinical 12-Lead ECG: Matching Modern Deep Learning and Foundation Models in 777 KiB of Pure Code},
  author = {Zhang, Weihao},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/ZeroDevi1/HL-ECG}
}
```

## Data Attribution & Clinical Safety Disclaimer

- Golden test waveforms in `kotlin/test_data/ecg_hl_golden.json` are derived from the public **PTB-XL** dataset (Wagner et al., *Scientific Data* 2020, DOI: `10.1038/s41597-020-0495-6`), licensed under **CC-BY 4.0**. External validation uses **Chapman-Shaoxing + Ningbo** (Zheng et al., *Scientific Data* 2020 / PhysioNet 2022, CC-BY 4.0).
- **Clinical Safety Disclaimer:** HL-ECG is a research and engineering triage prototype and is **not** a cleared or certified medical diagnostic device. Automated ECG probabilities must never replace physician interpretation.
