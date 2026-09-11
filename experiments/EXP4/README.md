# EXP-4: RGB-Only Cross-Generator Baseline

## Research Question
"How much of the cross-generator generalization comes from the multi-domain spatial + frequency + residual representation compared with an RGB-only CNN?"

EXP-4 is an RGB-only cross-generator baseline designed to measure the contribution of the frequency and residual domains.

## Dataset Composition
- **Training Generator**: SD15 (Stable Diffusion 1.5)
- **Unseen Test Generator**: Midjourney
- **Test Class Distribution**: 5263 Real / 2500 AI-generated
- **Audit Results**: Passed. Zero generator bleed. Zero duplicate overlap.

## Architecture & Configuration
- **Backbone**: EfficientNet-B0 (1 branch ONLY: Spatial RGB)
- **Fusion**: N/A (Linear projection only)
- **Loss**: Binary Focal Loss
- **Cutout**: ENABLED

## Results Comparison

EXP-3:
RGB + Frequency + Residual + Concat Fusion
Cross-generator AUC = 0.8174

EXP-4:
RGB only
Cross-generator AUC = 0.7853

**Multi-Domain AUC Improvement**: 0.0321

## EXP-4 Full Metrics
- **Accuracy**: 0.7358
- **Precision**: 0.7560
- **Recall**: 0.2652
- **F1 Score**: 0.3927
- **True Positives (TP)**: 663
- **True Negatives (TN)**: 5049
- **False Positives (FP)**: 214
- **False Negatives (FN)**: 1837

## Training Details
- **Best Internal Validation AUC**: 0.9720 (Epoch 10)
- **Training Duration**: 32.81 minutes
- **Warnings/Errors**: None encountered during evaluation.
