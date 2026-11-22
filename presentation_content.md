# TruthLens: AI Image Generation Detection
## CS400M MINOR PROJECT

---

## Introduction

* **Purpose:** Detect AI-generated images even from unseen generators or after heavy processing (cropping, compression).
* **Scope:**
  * **Domain:** Testing against novel generators (FLUX.2-dev, HunyuanImage-3.0) and degraded images (social media compression, filtering).
  * **Application:** Decoupled, stateless client-server setup with a fast, in-memory dashboard.
  * **Target Areas:** Digital forensics, verifying journalism images, fraud prevention, combating misinformation.
* **Technology Stack:**
  * **Core Languages:** Python, JavaScript, TypeScript
  * **ML & Forensics:** PyTorch, OpenCV, SciKit-Learn
  * **Backend & Frontend:** FastAPI, Next.js, React, Tailwind CSS

---

## Problem Statement

* Existing synthetic-image detectors rely heavily on spatial domain models (RGB pixels) which fail in real-world scenarios.
* **Fragile Decision Boundaries:** Models trained on one generator family (e.g., Stable Diffusion) fail on unseen ones (e.g., Midjourney).
* **Vulnerability to Degradation:** Low-resolution resizing, blurring, and aggressive JPEG compression strip away high-frequency spatial artifacts.
* **Need for Robustness:** A pixel-only classifier lacks sufficient signals once the image is degraded through everyday processing like WhatsApp sharing or screenshotting.

---

## List of Objectives

* **Multi-Domain Analysis:** Analyze three independent views of an image (Spatial, Frequency, and Noise) to ensure resilience against compression and filtering.
* **Registration-Free Ingestion:** Allow users to upload and process images entirely in memory without accounts.
* **Strict Format Ingestion:** Filter out malicious files disguised as JPEGs using binary header checks.
* **Explainability:** Provide a Grad-CAM heatmap to visually explain which regions drove the prediction.
* **Provenance Verification:** Layer deterministic provenance checks (EXIF metadata and C2PA Content Credentials) on top of probabilistic model outputs.

---

## Dataset Description

* **CIFAKE:** Standard split dataset used for basic processing validation and establishing baseline performance.
* **GenImage:** A large-scale benchmark for text-to-image generation detection. Used across multiple experiments (Stable Diffusion, Midjourney, BigGAN, GLIDE).
* **Synthbuster:** Fourier-Domain Forensic Artifact Analysis dataset used to test independent diffusion models.
* **GenSyn10 (2026):** Out-of-Distribution Generalization Framework dataset containing images from modern commercial generators (FLUX.2-dev, HunyuanImage-3.0, Qwen-Image-2512).
* **AI-GenBench:** Standardized evaluation framework for measuring generalization across generator generations.
* **RAID Benchmark:** Used for adversarial robustness runs under active obfuscation.

---

## Design and Methodology (Architecture)

* **Decoupled Stateless Architecture:** Public-facing side processes everything in-memory without a database.
* **Three-Tier Processing Path:**
  * **Ingestion Gateway:** FastAPI validating headers and memory sanity.
  * **Deterministic Track:** In-memory extraction of EXIF and C2PA digital signatures.
  * **Probabilistic Forensics Track:** Multi-domain image preprocessor splitting into RGB, 2D-FFT, and Gaussian Noise.
* **Model Engine:** Three EfficientNet-B0 backbones running in parallel on CPU RAM (Spatial, Frequency, and Noise branches).
* **Evidence Aggregation:** Fuses tensor outputs and generates Grad-CAM heatmaps to classify as Likely Authentic, Inconclusive, or Likely AI-Generated.

---

## Design and Methodology (Algorithm)

* **Spatial Domain Branch:** Extracts high-level visual features directly from normalized RGB tensors.
* **Frequency Domain Branch:** Uses 2D Fast Fourier Transform (FFT) converted to a log-scaled magnitude to catch periodic interpolation grid artifacts.
* **Noise Residual Branch:** Applies Gaussian smoothing to subtract low-frequency content, isolating structural high-frequency noise deviations.
* **Multimodal Tensor Fusion:** The distinct domain arrays are projected, concatenated, and evaluated through a classification block to estimate the overall synthetic probability.

---

## Research Contributions

* **Tri-Domain Fusion Framework:** Successfully implemented a system that doesn't solely rely on spatial pixels, significantly improving resilience against everyday image degradation.
* **Hybrid Evidence Approach:** Combined probabilistic AI classification with deterministic cryptographic provenance (C2PA/EXIF) for a graded, evidence-backed verdict.
* **Cross-Generator Generalization:** Demonstrated a detection pipeline capable of identifying fakes from novel 2026 architectures (FLUX.2-dev, etc.) not present in the training set.
* **CPU-Optimized Inference:** Engineered a parallel inference pipeline that fully resides in system RAM, requiring zero GPU acceleration for rapid evaluation.

---

## Conclusions

* Visual-only (RGB) deep learning pipelines are insufficient for modern digital forensics due to their vulnerability to unseen generators and social media compression.
* TruthLens's multi-domain approach (Spatial + Frequency + Noise) ensures that even if one signal channel is degraded, others carry the verdict.
* The integration of deterministic metadata checks (C2PA) alongside probabilistic AI predictions offers a more robust and explainable solution for verifying digital media.
* A lightweight, stateless, CPU-bound architecture is viable for providing fast, registration-free AI image detection to the public.

---

## References

* Zhu, Q., Zhang, J., Zhou, S., Zhang, W., & Yu, N. (2023). GenImage: A Large-Scale Benchmark for Text-to-Image Generation Detection. *arXiv preprint arXiv:2312.08880*.
* AI-GenBench: Standardized Evaluation Framework for Generalization Across Generator Generations.
* GenSyn10 (2026): Out-of-Distribution Generalization Framework for Modern Commercial Generators (FLUX.2-dev, HunyuanImage-3.0, Qwen-Image-2512).
* Synthbuster: Fourier-Domain Forensic Artifact Analysis for Independent Diffusion Models.
* C2PA Specifications: Core Digital Provenance Asset and Content Credentials Framework.
