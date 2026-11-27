# EXP-2: Multi-Domain Architecture with Cutout Regularization

> **Full Academic Report:** See [`experiments/EXP2_CORE_EVALUATION_REPORT.md`](file:///e:/truthlens3/experiments/EXP2_CORE_EVALUATION_REPORT.md)

## Objective
Evaluate the impact of information-erasing Cutout data augmentation ($p=0.35$) on the multi-domain feature representation under in-distribution testing.

## Dataset
- **Train Split**: 24,500 images (12,250 Real ImageNet / 12,250 AI-Generated)
- **Validation Split**: 5,250 images (2,625 Real ImageNet / 2,625 AI-Generated)
- **Seed**: 42

## Configuration
- **Model**: MultiDomainModel (3 × EfficientNet-B0: Spatial, Frequency, Residual)
- **Fusion**: ConcatFusion (Linear 3840 -> 512 + ReLU + Dropout 0.3)
- **Loss**: BinaryFocalLossWithLogits ($\gamma=2.0, \alpha=0.5$)
- **Cutout**: ENABLED ($p=0.35$)
- **Epochs**: 10 (Adam optimizer, batch size 8, grad accum 2)

## Key Results
- **ROC-AUC**: **0.9824** (vs. 0.9821 in EXP-1)
- **PR-AUC**: **0.9842** (vs. 0.9835 in EXP-1)
- **Accuracy**: **93.01%** (vs. 92.99% in EXP-1)
- **Precision**: **93.16%**
- **Recall**: **92.84%** (vs. 92.42% in EXP-1, +0.42% boost)
- **Specificity**: **93.18%**
- **F1-Score**: **0.9300** (vs. 0.9295 in EXP-1)
- **Validation Loss**: **0.0226** (vs. 0.0236 in EXP-1, lower error)
- **Best Model**: Epoch 10

## Preserved Files
- Checkpoint: [`best_model.pth`](file:///e:/truthlens3/experiments/E2/best_model.pth)
- Metrics: [`metrics.json`](file:///e:/truthlens3/experiments/E2/metrics.json)
- Results: [`results.txt`](file:///e:/truthlens3/experiments/E2/results.txt)
- ROC Curve: [`roc_curve.png`](file:///e:/truthlens3/experiments/E2/roc_curve.png)
- Confusion Matrix: [`confusion_matrix.png`](file:///e:/truthlens3/experiments/E2/confusion_matrix.png)
- Training Log: [`training_log.csv`](file:///e:/truthlens3/experiments/E2/training_log.csv)
- Config: [`config.yaml`](file:///e:/truthlens3/experiments/E2/config.yaml)
