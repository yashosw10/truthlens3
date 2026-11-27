# EXP-1: Baseline Multi-Domain Architecture Validation

**Project:** TruthLens — Multi-Domain Forensic AI Image Detector  
**Academic Alignment:** CS400M Minor Project Report (SRS/SDS Section 3 & Section 4.5)  
**Experiment ID:** EXP-1  
**Evaluation Scope:** In-Distribution Benchmark Validation (GenImage 29,750 Partition, No Cutout)  

---

## 1. Executive Summary & Experimental Objective

Before deploying complex regularizations or stress-testing against unseen generative pipelines, the foundational multi-domain architecture must be empirically validated under controlled in-distribution conditions.

**EXP-1** establishes the primary baseline performance of the TruthLens tripartite pipeline:
> *"Does the fused multi-domain network (Spatial RGB + 2D FFT Log-Magnitude + Noise Residual) converge reliably and achieve discriminative forensic separation on benchmark synthetic image datasets?"*

In EXP-1, the model was trained and evaluated on a balanced partition of the GenImage benchmark without Cutout augmentation, isolating the raw feature extraction capacity of the three parallel EfficientNet-B0 backbones and concatenation fusion module.

---

## 2. Experimental Setup & Dataset Breakdown

The dataset was partitioned using stratified discovery/production splitting with deterministic seeding (`seed=42`):

* **Source Benchmark:** GenImage Benchmark (ImageNet vs. AI-Generated imagery)
* **Training Partition:**
  * **Authentic (Real):** 12,250 ImageNet photographs
  * **AI-Generated:** 12,250 synthetic images
  * *Total Training Images:* **24,500 images**
* **Validation Partition:**
  * **Authentic (Real):** 2,625 ImageNet photographs
  * **AI-Generated:** 2,625 synthetic images
  * *Total Validation Images:* **5,250 images**
* **Input Resolution:** $224 \times 224$ pixels, 3-channel RGB.

```mermaid
flowchart TD
    RAW["GenImage Benchmark<br/>(29,750 Images)"] --> SPLIT["Stratified 80/20 Partition<br/>(Deterministic Seed 42)"]
    SPLIT --> TR["Training Split: 24,500 Images<br/>(12,250 Real / 12,250 AI)"]
    SPLIT --> VL["Held-Out Validation Split: 5,250 Images<br/>(2,625 Real / 2,625 AI)"]
    TR --> M["TruthLens Multi-Domain Model<br/>(Spatial + Frequency + Residual)"]
    M --> EVAL["Validation Evaluation<br/>Epoch-by-Epoch AUC Tracking"]
```

---

## 3. Architecture & Hyperparameter Configuration

The model employs three parallel `EfficientNet-B0` feature extractors fused via a linear projection head:

```mermaid
graph TD
    IMG["Input Image (224x224x3)"]
    
    subgraph "Branch 1: Spatial RGB"
        IMG --> S_NORM["ImageNet Mean/Std Normalization"]
        S_NORM --> S_BACKBONE["EfficientNet-B0 (Spatial)"]
        S_BACKBONE --> F_S["F_spatial (1280-d)"]
    end
    
    subgraph "Branch 2: Frequency FFT"
        IMG --> S_FFT["2D Fast Fourier Transform (np.fft.fft2)"]
        S_FFT --> S_LOG["Log-Magnitude: log(1 + |X(u,v)|)"]
        S_LOG --> F_BACKBONE["EfficientNet-B0 (Frequency)"]
        F_BACKBONE --> F_F["F_freq (1280-d)"]
    end
    
    subgraph "Branch 3: Noise Residual"
        IMG --> S_BLUR["Gaussian Filter (sigma=3.0)"]
        S_BLUR --> S_SUB["Residual: I - I_smooth"]
        S_SUB --> R_BACKBONE["EfficientNet-B0 (Residual)"]
        R_BACKBONE --> F_R["F_noise (1280-d)"]
    end
    
    F_S & F_F & F_R --> CONCAT["ConcatFusion Layer (3840-d)"]
    CONCAT --> DENSE["Linear(3840 -> 512) + ReLU + Dropout(0.3)"]
    DENSE --> HEAD["Classifier Head: Linear(512 -> 1)"]
    HEAD --> SIG["Sigmoid -> P(AI)"]
```

### Hyperparameters (codified in `experiments/E1/config.yaml`):
* **Backbones:** 3 × `EfficientNet-B0` (Pretrained on ImageNet-1K).
* **Fusion:** `ConcatFusion` (Dimension $3840 \rightarrow 512$, Dropout = 0.3).
* **Loss Function:** `BinaryFocalLossWithLogits` ($\gamma=2.0, \alpha=0.5$).
* **Optimizer:** Adam with differential learning rates:
  * Classification Head LR: $1 \times 10^{-4}$
  * Backbone Feature Blocks LR: $1 \times 10^{-5}$
  * Weight Decay: $1 \times 10^{-4}$
* **Batch Configuration:** Batch Size = 8, Gradient Accumulation Steps = 2 (Effective Batch Size = 16).
* **Mixed Precision:** Automatic Mixed Precision (`fp16`) enabled.
* **Regularization / Augmentation:** Standard normalization; Cutout **DISABLED** (`probability = 0.0`).
* **Hardware:** NVIDIA GeForce GTX 1650 Ti (4GB VRAM).

---

## 4. Quantitative Results & Metric Benchmark

Evaluation was performed on the held-out 5,250-image validation split at the conclusion of 10 training epochs.

| Metric | Measured Value | Standard Target | Status |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | **0.9821** (98.21%) | $> 0.90$ | **Exceeded** |
| **PR-AUC** | **0.9835** (98.35%) | $> 0.90$ | **Exceeded** |
| **Accuracy** | **92.99%** | $> 85.0\%$ | **Exceeded** |
| **Precision** | **93.49%** | $> 85.0\%$ | **Exceeded** |
| **Recall (Sensitivity)** | **92.42%** | $> 85.0\%$ | **Exceeded** |
| **Specificity** | **93.56%** | $> 90.0\%$ | **Exceeded** |
| **F1-Score** | **0.9295** | $> 0.85$ | **Exceeded** |
| **Balanced Accuracy** | **92.99%** | $> 85.0\%$ | **Exceeded** |
| **Validation Loss** | **0.0236** | $< 0.10$ | **Optimal** |
| **Epoch of Best AUC** | **Epoch 9** | 10 Epochs | Optimal Convergence |

### Training Convergence Progression

```mermaid
xychart-beta
    title "EXP-1 Validation AUC Across Epochs"
    x-axis ["Ep 1", "Ep 2", "Ep 3", "Ep 4", "Ep 5", "Ep 6", "Ep 7", "Ep 8", "Ep 9", "Ep 10"]
    y-axis "Val ROC-AUC (%)" 85 --> 100
    line [88.61, 92.83, 95.33, 96.28, 96.99, 97.49, 97.87, 97.84, 98.21, 98.05]
```

* **Epoch 1:** Loss: 0.0919, Val Acc: 79.05%, Val AUC: 0.8861
* **Epoch 3:** Loss: 0.0416, Val Acc: 88.11%, Val AUC: 0.9533
* **Epoch 6:** Loss: 0.0273, Val Acc: 91.81%, Val AUC: 0.9749
* **Epoch 9 (Peak):** Loss: **0.0236**, Val Acc: **93.01%**, Val AUC: **0.9821** (Best Checkpoint saved)
* **Epoch 10:** Loss: 0.0238, Val Acc: 92.99%, Val AUC: 0.9805

---

## 5. Key Forensic Insights & Discussion

1. **Architecture Soundness:**
   The multi-domain pipeline converges smoothly and stably with no gradient explosion or collapse. The focal loss effectively balances training dynamics, driving validation loss from 0.0919 down to 0.0236.

2. **Near-Ceiling In-Distribution Performance:**
   Achieving **0.9821 ROC-AUC** and **93.56% Specificity** confirms that when test samples originate from the same generative distribution as training data, the combination of spatial textures, Fourier periodic anomalies, and high-pass noise residuals provides an overwhelmingly clear signal for classification.

3. **Baseline for Subsequent Investigations:**
   EXP-1 serves as the crucial baseline control. The next step (**EXP-2**) evaluates whether adding Cutout data augmentation improves feature generalization, while **EXP-3** and **EXP-4** test whether this high performance holds when encountering completely unseen generator architectures.

---

## 6. Directory of Artifacts & Checkpoints

All experimental checkpoints and evaluation figures are preserved:

| Artifact Description | File Path |
| :--- | :--- |
| **Trained Checkpoint (169 MB)** | [`experiments/E1/best_model.pth`](file:///e:/truthlens3/experiments/E1/best_model.pth) |
| **Evaluation Metrics JSON** | [`experiments/E1/metrics.json`](file:///e:/truthlens3/experiments/E1/metrics.json) |
| **Numerical Results Summary** | [`experiments/E1/results.txt`](file:///e:/truthlens3/experiments/E1/results.txt) |
| **ROC Curve Plot** | [`experiments/E1/roc_curve.png`](file:///e:/truthlens3/experiments/E1/roc_curve.png) |
| **Confusion Matrix Plot** | [`experiments/E1/confusion_matrix.png`](file:///e:/truthlens3/experiments/E1/confusion_matrix.png) |
| **Epoch-by-Epoch Training Log** | [`experiments/E1/training_log.csv`](file:///e:/truthlens3/experiments/E1/training_log.csv) |
| **Experiment Configuration** | [`experiments/E1/config.yaml`](file:///e:/truthlens3/experiments/E1/config.yaml) |

---

## 7. Conclusion
EXP-1 successfully validates the TruthLens multi-domain core, exceeding all minor project baseline targets with **98.21% ROC-AUC** and **92.99% Accuracy** on 5,250 in-distribution validation images.
