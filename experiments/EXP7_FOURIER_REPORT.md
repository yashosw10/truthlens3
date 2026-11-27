# EXP-7: Target Fourier Domain Forensic Isolation

**Project:** TruthLens — Multi-Domain Forensic AI Image Detector  
**Academic Alignment:** CS400M Minor Project Report (SRS Section 4.5 & Literature Review Section 2)  
**Experiment ID:** EXP-7  
**Objective:** Independent forensic assessment targeting Fourier-domain generative artifacts across multiple generative architectures (**Real Photography**, **Stable Diffusion 1.5**, **Midjourney**, **BigGAN**, and **GLIDE**).  

---

## 1. Executive Summary & Research Motivation

In digital image forensics, natural camera photography follows a universal physical law known as the **$1/f^\alpha$ power-law distribution** (where power spectral density decays smoothly as frequency increases, with $\alpha \approx 2$). 

Deep generative architectures frequently violate this natural physical law due to:
1. **Transposed Convolutions / Upsampling Strides:** Inducing periodic checkerboard patterns in the 2D Fourier magnitude spectrum.
2. **Latent Space Denoising Iterations:** Leaving high-frequency residual energy in diffusion processes.
3. **Cascaded Super-Resolution Artifacts:** Creating non-uniform energy plateaus across azimuthal angles.

**EXP-7** isolates the **Fourier Transform Domain** (Branch 2 of TruthLens) across 2,000 images (400 per class) to empirically map the spectral fingerprints of each generator family.

---

## 2. Quantitative Spectral Divergence Metrics

Using **Real Photography (ImageNet)** as the natural camera baseline:
* **$L_1$ Spectral Distance:** Mean absolute divergence of the 1D azimuthally averaged radial profile.
* **$L_2$ Spectral Distance:** Root-mean-square spectral divergence.
* **High-Frequency Deviation (%):** Relative energy excess/deficit in the upper 30% frequency band ($r > 0.70 \times r_{max}$).

| Class / Architecture | Paradigm | $L_1$ Spectral Distance | $L_2$ Spectral Distance | High-Frequency Deviation (%) | Spectral Signature |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Real Photography** | Authentic Sensor Silicon | **0.0000** | **0.0000** | **0.00%** | Smooth $1/f^2$ power-law decay |
| **Midjourney** | Commercial Latent Diffusion | **0.0574** | **0.0661** | **+0.18%** | Highly optimized; closely mimics natural decay |
| **Stable Diffusion 1.5** | Open Latent Diffusion | **0.2036** | **0.2090** | **+3.47%** | Elevated high-frequency noise floor |
| **GLIDE** | Cascaded Pixel Diffusion | **1.1018** | **1.3262** | **-27.37%** | Severe high-frequency energy suppression |
| **BigGAN** | Generative Adversarial Network | **1.2304** | **1.4293** | **-27.89%** | Severe high-frequency deficit; transposed conv artifacts |

---

## 3. Scientific Insights & Defense Talking Points

```mermaid
xychart-beta
    title "High-Frequency Spectral Energy Deviation vs Natural Photography (%)"
    x-axis ["Midjourney", "Stable Diffusion 1.5", "GLIDE", "BigGAN"]
    y-axis "High-Frequency Deviation (%)" -35 --> 10
    bar [0.18, 3.47, -27.37, -27.89]
```

### 1. Mathematical Explanation for EXP-4's Generalization Collapse
* In **EXP-4**, our model trained on SD1.5 + Midjourney dropped to **0.5044 ROC-AUC** when tested against BigGAN + GLIDE.
* **EXP-7 reveals the exact mathematical reason:**
  * SD1.5 and Midjourney share an elevated/near-natural high-frequency energy profile ($+0.18\%$ to $+3.47\%$).
  * In contrast, BigGAN and GLIDE exhibit an immense **$-27.89\%$ and $-27.37\%$ deficit** in high-frequency spectral energy ($L_1$ distance $> 1.10$).
  * Because the frequency features are located in fundamentally different spectral regimes, a classifier trained solely on diffusion models cannot recognize BigGAN/GLIDE without multi-paradigm training.

### 2. Midjourney's Post-Processing Camouflage
* Midjourney exhibited the smallest spectral distance to real photos ($L_1 = 0.0574$), demonstrating that commercial aesthetic filters and latent upscalers effectively mask high-frequency diffusion noise.
* However, because TruthLens combines the frequency spectrum with **Spatial** and **Noise Residual** branches, the full multi-domain model was still able to achieve **0.8174 ROC-AUC** on Midjourney in EXP-3.

### 3. Verification of Branch 2 in the TruthLens Architecture
* This experiment proves that 2D-FFT magnitude extraction is an indispensable diagnostic tool: it operates without needing semantic comprehension of the scene, converting periodic pixel grids into clean, quantifiable spectral spikes.

---

## 4. Generated Artifacts & Visualizations

All spectral plots have been computed and saved to disk:

* 🌌 **2D Mean Fourier Heatmaps:** [`experiments/EXP7_fourier_isolation/average_2d_fourier_spectra.png`](file:///e:/truthlens3/experiments/EXP7_fourier_isolation/average_2d_fourier_spectra.png)  
  *5-panel comparison of the mean centered 2D power spectrum ($\log(1 + |X(u, v)|)$).*
* 📉 **1D Radial Decay Profiles:** [`experiments/EXP7_fourier_isolation/radial_spectral_profiles.png`](file:///e:/truthlens3/experiments/EXP7_fourier_isolation/radial_spectral_profiles.png)  
  *Radial frequency energy decay curves showing deviation from natural photographic laws.*
* 📊 **High-Frequency Deviation Plot:** [`experiments/EXP7_fourier_isolation/high_frequency_deviation.png`](file:///e:/truthlens3/experiments/EXP7_fourier_isolation/high_frequency_deviation.png)  
  *Bar chart of high-frequency energy excess/deficit per generator.*
* 📑 **Metrics JSON:** [`experiments/EXP7_fourier_isolation/spectral_metrics.json`](file:///e:/truthlens3/experiments/EXP7_fourier_isolation/spectral_metrics.json)

---

## 5. Formal Conclusion for Minor Project
EXP-7 demonstrates that Fourier-domain analysis provides an objective mathematical signature of synthetic generation. It proves that diffusion and GAN generators leave distinct spectral footprints, justifying the integration of a dedicated 2D-FFT branch in TruthLens and providing a rigorous physical explanation for cross-paradigm generalization boundaries.
