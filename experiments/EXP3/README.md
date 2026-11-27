# EXP-3: Zero-Shot Cross-Generator Generalization (SD1.5 → Midjourney)

> **Complete Comprehensive Report:** See [`experiments/EXP3_CROSS_GENERATOR_REPORT.md`](file:///e:/truthlens3/experiments/EXP3_CROSS_GENERATOR_REPORT.md)

## Research Question
*"Can a multi-domain forensic detector trained on Stable Diffusion 1.5 images generalize to an entirely unseen commercial generator, Midjourney?"*

## Dataset Composition & Integrity
- **Training Generator**: Stable Diffusion 1.5 (2,500 AI + 12,237 Real ImageNet)
- **Unseen Test Generator**: Midjourney (2,500 AI + 5,263 Real ImageNet)
- **Zero-Bleed Audit**: Passed (0 generator overlap, 0 duplicate file overlap). Verified in [`dataset_audit.json`](file:///e:/truthlens3/experiments/EXP3/dataset_audit.json).

## Architecture & Configuration
- **Backbone**: 3 × EfficientNet-B0 (Spatial RGB, Frequency FFT, Noise Residual)
- **Fusion**: ConcatFusion (Linear 3840 -> 512 + ReLU + Dropout 0.3)
- **Loss**: Binary Focal Loss ($\gamma=2.0, \alpha=0.5$)
- **Cutout**: Enabled ($p=0.35$)
- **Hardware**: NVIDIA GeForce GTX 1650 Ti (Runtime: 80.17 minutes)

## Quantitative Results
- **Cross-Generator Test ROC-AUC (SD15 -> Midjourney)**: **0.8174**
- **Test Specificity (True Negative Rate)**: **97.17%** (5,114 / 5,263 authentic photos correctly verified)
- **Precision**: **82.05%**
- **Accuracy**: **74.65%**
- **Recall**: **27.24%**
- **F1-Score**: **0.4090**
- **Best Internal Validation AUC**: **0.9863** (Epoch 10)

## Preserved Artifacts
- **Model Checkpoint**: [`best_model.pth`](file:///e:/truthlens3/experiments/EXP3/best_model.pth)
- **Metrics JSON**: [`metrics.json`](file:///e:/truthlens3/experiments/EXP3/metrics.json)
- **ROC Curve**: [`roc_curve.png`](file:///e:/truthlens3/experiments/EXP3/roc_curve.png)
- **Confusion Matrix**: [`confusion_matrix.png`](file:///e:/truthlens3/experiments/EXP3/confusion_matrix.png)
- **Audit File**: [`dataset_audit.json`](file:///e:/truthlens3/experiments/EXP3/dataset_audit.json)
- **Training History**: [`training_history.csv`](file:///e:/truthlens3/experiments/EXP3/training_history.csv)
