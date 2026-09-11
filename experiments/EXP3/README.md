# EXP-3 Cross-Generator Generalization

## Research Question
"Can a detector trained on Stable Diffusion images generalize to an entirely unseen generator, Midjourney?"

## Dataset Composition
- **Training Generator**: SD15 (Stable Diffusion 1.5)
- **Unseen Test Generator**: Midjourney
- **Test Class Distribution**: 5263 Real / 2500 AI-generated
- **Audit Results**: Passed. Zero generator bleed. Zero duplicate overlap.

## Architecture & Configuration
- **Backbone**: EfficientNet-B0 (3 branches: Spatial, Frequency, Noise)
- **Fusion**: CONCAT
- **Loss**: Binary Focal Loss
- **Cutout**: ENABLED

## Results
- **EXP-3 Cross-Generator Test ROC-AUC (SD15 -> Midjourney)**: 0.8174
- **Accuracy**: 0.7465
- **Precision**: 0.8205
- **Recall**: 0.2724
- **F1 Score**: 0.4090

## Training Details
- **Best Internal Validation AUC**: 0.9863 (Epoch 10)
- **Training Duration**: 80.17 minutes
- **Warnings/Errors**: None encountered during evaluation.
