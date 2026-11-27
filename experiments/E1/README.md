# EXP-1: Baseline Multi-Domain Architecture Validation

> **Full Academic Report:** See [`experiments/EXP1_BASELINE_REPORT.md`](file:///e:/truthlens3/experiments/EXP1_BASELINE_REPORT.md)

## Objective
Establish foundational multi-domain baseline performance on the GenImage discovery/production benchmark (29,750 images) without cutout augmentation.

## Dataset
- **Train Split**: 24,500 images (12,250 Real ImageNet / 12,250 AI-Generated)
- **Validation Split**: 5,250 images (2,625 Real ImageNet / 2,625 AI-Generated)
- **Seed**: 42

## Configuration
- **Model**: MultiDomainModel (3 × EfficientNet-B0: Spatial, Frequency, Residual)
- **Fusion**: ConcatFusion (Linear 3840 -> 512 + ReLU + Dropout 0.3)
- **Loss**: BinaryFocalLossWithLogits ($\gamma=2.0, \alpha=0.5$)
- **Cutout**: DISABLED ($p=0.0$)
- **Epochs**: 10 (Adam optimizer, batch size 8, grad accum 2)

## Key Results
- **ROC-AUC**: **0.9821**
- **PR-AUC**: **0.9835**
- **Accuracy**: **92.99%**
- **Precision**: **93.49%**
- **Recall**: **92.42%**
- **Specificity**: **93.56%**
- **F1-Score**: **0.9295**
- **Validation Loss**: **0.0236** (Best AUC at Epoch 9)

## Preserved Files
- Checkpoint: [`best_model.pth`](file:///e:/truthlens3/experiments/E1/best_model.pth)
- Metrics: [`metrics.json`](file:///e:/truthlens3/experiments/E1/metrics.json)
- Results: [`results.txt`](file:///e:/truthlens3/experiments/E1/results.txt)
- ROC Curve: [`roc_curve.png`](file:///e:/truthlens3/experiments/E1/roc_curve.png)
- Confusion Matrix: [`confusion_matrix.png`](file:///e:/truthlens3/experiments/E1/confusion_matrix.png)
- Training Log: [`training_log.csv`](file:///e:/truthlens3/experiments/E1/training_log.csv)
- Config: [`config.yaml`](file:///e:/truthlens3/experiments/E1/config.yaml)
