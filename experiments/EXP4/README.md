# EXP-4: Spatial RGB Baseline & Multi-Generator Ingestion

> **Complete Comprehensive Report:** See [`experiments/EXP4_MULTI_GENERATOR_REPORT.md`](file:///e:/truthlens3/experiments/EXP4_MULTI_GENERATOR_REPORT.md)

## Overview & Scope
EXP-4 encompasses two synchronized investigations:
1. **Single-Domain Spatial RGB Baseline** (this directory: `experiments/EXP4/`) — evaluating an RGB-only model on the zero-shot Midjourney benchmark to isolate the multi-domain gain.
2. **Multi-Generator Ingestion & Cross-Architecture Benchmark** (`experiments/EXP4_multigen/`) — training jointly on Stable Diffusion 1.5 + Midjourney and evaluating zero-shot on BigGAN + GLIDE.

---

## Part I: Spatial RGB Baseline Results (SD1.5 → Midjourney)
- **Model**: Single-Branch EfficientNet-B0 (Spatial RGB Only)
- **Dataset**: SD1.5 Train (14,737 images) $\rightarrow$ Midjourney Test (7,763 images)
- **Test ROC-AUC**: **0.7853**
- **Test Accuracy**: **73.58%**
- **Specificity**: **95.93%**
- **Precision**: **75.60%**
- **Recall**: **26.52%**
- **F1-Score**: **0.3927**
- **Training Time**: 32.81 minutes

### Comparison with Multi-Domain (EXP-3):
- Multi-Domain (Spatial + Frequency + Residual): **0.8174 ROC-AUC**
- Spatial RGB Baseline: **0.7853 ROC-AUC**
- **Multi-Domain Advantage**: **+3.21% ROC-AUC**, **+6.45% Precision**, **+1.24% Specificity**.

---

## Part II: Multi-Generator Ingestion Results (`EXP4_multigen`)
- **Training Source**: Stable Diffusion 1.5 + Midjourney (17,237 images)
- **Out-of-Distribution Test**: BigGAN (GAN) + GLIDE (Cascaded Diffusion) (10,263 images)
- **Test ROC-AUC**: **0.5044** (Identifies the cross-paradigm architectural boundary)
- **Test Specificity**: **90.52%** (Real images remain safely classified)
- **Training Time**: 244.86 minutes (~4.08 hours)

---

## Preserved Files in this Directory
- **Model Checkpoint**: [`best_model.pth`](file:///e:/truthlens3/experiments/EXP4/best_model.pth)
- **Metrics JSON**: [`metrics.json`](file:///e:/truthlens3/experiments/EXP4/metrics.json)
- **ROC Curve**: [`roc_curve.png`](file:///e:/truthlens3/experiments/EXP4/roc_curve.png)
- **Confusion Matrix**: [`confusion_matrix.png`](file:///e:/truthlens3/experiments/EXP4/confusion_matrix.png)
- **Training History**: [`training_history.csv`](file:///e:/truthlens3/experiments/EXP4/training_history.csv)
- **Dataset Audit**: [`dataset_audit.json`](file:///e:/truthlens3/experiments/EXP4/dataset_audit.json)
