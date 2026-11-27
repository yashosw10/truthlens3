# EXP-6: Integrated Forensic Robustness Run (Social Media Degradation)

See the full comprehensive report at [EXP6_ROBUSTNESS_REPORT.md](../EXP6_ROBUSTNESS_REPORT.md).

### Summary Table (Test ROC-AUC across 7,763 Midjourney Samples):

| Distortion Scenario | MultiDomain Fusion (EXP-3) | Spatial RGB Only | Noise Residual Only | Frequency Only |
| :--- | :--- | :--- | :--- | :--- |
| **Clean Baseline** | **0.8173** | 0.7853 | 0.8077 | 0.6560 |
| **JPEG Q=85** | **0.7663** | 0.7259 | 0.7399 | 0.6568 |
| **JPEG Q=65 (WhatsApp)** | **0.7339** | 0.7067 | 0.7081 | 0.6505 |
| **JPEG Q=40 (Heavy)** | **0.7022** | 0.6940 | 0.6849 | 0.6127 |
| **Gaussian Blur (5x5)** | **0.7189** | 0.7040 | 0.7113 | 0.4632 |
| **Downscale + Upscale** | **0.7334** | 0.7316 | 0.7204 | 0.4741 |

* Generated Plots: `robustness_comparison.png`, `jpeg_degradation_curve.png`
* Raw Metrics: `degradation_comparison.csv`
