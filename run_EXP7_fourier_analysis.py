import os
import cv2
import json
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates

import sys
sys.path.insert(0, r"e:\truthlens3")

from ml.models.multidomain_model import MultiDomainModel
from ml.features.frequency import FrequencyFeatureExtractor

def compute_radial_profile(fft_mag_centered):
    """
    Computes the azimuthally averaged radial profile of a 2D Fourier magnitude spectrum.
    """
    h, w = fft_mag_centered.shape
    cy, cx = h // 2, w // 2
    max_radius = int(np.hypot(cx, cy))
    
    y, x = np.ogrid[:h, :w]
    r = np.hypot(x - cx, y - cy).astype(int)
    
    # Sum and count per radial bin
    r_bins = np.arange(0, min(cx, cy))
    radial_profile = []
    
    for radius in r_bins:
        mask = (r == radius)
        if mask.any():
            radial_profile.append(fft_mag_centered[mask].mean())
        else:
            radial_profile.append(0.0)
            
    return np.array(radial_profile)

def analyze_generator_spectrum(image_paths, max_samples=400, image_size=224):
    """
    Computes average 2D power spectrum and 1D radial profile across image paths.
    """
    avg_2d_spectrum = np.zeros((image_size, image_size), dtype=np.float64)
    radial_profiles = []
    
    count = 0
    for p in image_paths[:max_samples]:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (image_size, image_size))
        
        # 2D FFT with zero-frequency centered
        dft = np.fft.fft2(img)
        dft_shift = np.fft.fftshift(dft)
        magnitude_spectrum = np.log1p(np.abs(dft_shift))
        
        avg_2d_spectrum += magnitude_spectrum
        radial_profiles.append(compute_radial_profile(magnitude_spectrum))
        count += 1
        
    avg_2d_spectrum /= max(1, count)
    avg_radial_profile = np.mean(radial_profiles, axis=0) if radial_profiles else np.zeros(image_size // 2)
    
    return avg_2d_spectrum, avg_radial_profile, count

def main():
    out_dir = Path(r"e:\truthlens3\experiments\EXP7_fourier_isolation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("STARTING EXP-7: TARGET FOURIER DOMAIN FORENSIC ISOLATION")
    print("=" * 60)
    
    # Generators to profile
    classes_to_test = {
        "Real Photography": Path(r"e:\truthlens3\datasets\processed\exp3\train\real"),
        "Stable Diffusion 1.5": Path(r"e:\truthlens3\datasets\processed\exp3\train\ai_generated"),
        "Midjourney": Path(r"e:\truthlens3\datasets\processed\exp3\test\ai_generated"),
        "BigGAN": Path(r"e:\truthlens3\datasets\processed\exp4\test\ai_generated"),
        "GLIDE": Path(r"e:\truthlens3\datasets\processed\exp4\test\ai_generated")
    }
    
    collected_2d = {}
    collected_radial = {}
    spectral_metrics = {}
    
    for class_name, folder in classes_to_test.items():
        if not folder.exists():
            print(f"Warning: {folder} does not exist.")
            continue
            
        if class_name in ["BigGAN", "GLIDE"]:
            # Filter specifically for test_BigGAN_*.jpg or test_GLIDE_*.jpg
            target_prefix = f"test_{class_name}_"
            paths = [p for p in folder.glob("*.jpg") if p.name.startswith(target_prefix)]
        elif class_name == "Midjourney":
            # Midjourney in exp3 test
            paths = [p for p in folder.glob("*.jpg") if "Midjourney" in p.name]
        elif class_name == "Stable Diffusion 1.5":
            paths = [p for p in folder.glob("*.jpg") if "SD15" in p.name]
        else:
            paths = list(folder.glob("*.jpg"))
            
        print(f"Profiling [{class_name}]: Found {len(paths)} candidate images...")
        avg_2d, avg_radial, count = analyze_generator_spectrum(paths, max_samples=400)
        collected_2d[class_name] = avg_2d
        collected_radial[class_name] = avg_radial
        print(f"  Processed {count} images.")
        
    # Baseline is Real Photography
    real_radial = collected_radial.get("Real Photography", None)
    
    # Calculate Spectral Divergence (L1 and L2 relative error vs Real photos)
    for name, radial in collected_radial.items():
        if name == "Real Photography":
            spectral_metrics[name] = {"l1_spectral_distance": 0.0, "l2_spectral_distance": 0.0, "high_freq_excess_pct": 0.0}
            continue
            
        l1_dist = float(np.mean(np.abs(radial - real_radial)))
        l2_dist = float(np.sqrt(np.mean((radial - real_radial) ** 2)))
        
        # High-frequency band (outer 30% of radial spectrum)
        hf_idx = int(len(radial) * 0.7)
        hf_real = np.mean(real_radial[hf_idx:])
        hf_gen = np.mean(radial[hf_idx:])
        hf_excess = float(((hf_gen - hf_real) / (hf_real + 1e-8)) * 100)
        
        spectral_metrics[name] = {
            "l1_spectral_distance": round(l1_dist, 4),
            "l2_spectral_distance": round(l2_dist, 4),
            "high_freq_excess_pct": round(hf_excess, 2)
        }
        
    with open(out_dir / "spectral_metrics.json", "w") as f:
        json.dump(spectral_metrics, f, indent=4)
    print(f"\nSaved spectral divergence metrics to {out_dir / 'spectral_metrics.json'}")
    
    # -------------------------------------------------------------
    # Visualization 1: 2D Fourier Magnitude Heatmaps (5-Panel Grid)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, len(collected_2d), figsize=(18, 4))
    if len(collected_2d) == 1:
        axes = [axes]
        
    vmin = min(np.min(m) for m in collected_2d.values())
    vmax = max(np.max(m) for m in collected_2d.values())
    
    for ax, (name, spec) in zip(axes, collected_2d.items()):
        im = ax.imshow(spec, cmap='magma', vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.axis('off')
        
    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', fraction=0.04, pad=0.1)
    cbar.set_label("Log-Magnitude log(1 + |X(u,v)|)", fontsize=10)
    plt.suptitle("EXP-7: Mean 2D Fourier Magnitude Spectrum Across Generators", fontsize=13, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(out_dir / "average_2d_fourier_spectra.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved 2D Fourier heatmaps to {out_dir / 'average_2d_fourier_spectra.png'}")
    
    # -------------------------------------------------------------
    # Visualization 2: 1D Azimuthal Radial Power Spectrum Decay Curves
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 6))
    radii = np.arange(len(real_radial))
    
    colors = {
        "Real Photography": "#1f77b4",
        "Stable Diffusion 1.5": "#ff7f0e",
        "Midjourney": "#2ca02c",
        "BigGAN": "#d62728",
        "GLIDE": "#9467bd"
    }
    
    for name, radial in collected_radial.items():
        color = colors.get(name, "gray")
        lw = 2.5 if name == "Real Photography" else 2.0
        ls = "-" if name == "Real Photography" else "--"
        plt.plot(radii, radial, label=name, color=color, linewidth=lw, linestyle=ls)
        
    plt.title("EXP-7: Azimuthally Averaged Radial Frequency Decay Profiles", fontsize=12, fontweight="bold")
    plt.xlabel("Spatial Frequency Radius (Center DC -> High Frequencies)", fontsize=11)
    plt.ylabel("Mean Log-Magnitude", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend(fontsize=10, loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "radial_spectral_profiles.png", dpi=300)
    plt.close()
    print(f"Saved Radial Spectral curves to {out_dir / 'radial_spectral_profiles.png'}")
    
    # -------------------------------------------------------------
    # Visualization 3: High-Frequency Spectral Excess Comparison
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    names = [k for k in spectral_metrics.keys() if k != "Real Photography"]
    excess = [spectral_metrics[k]["high_freq_excess_pct"] for k in names]
    
    bars = plt.bar(names, excess, color=["#ff7f0e", "#2ca02c", "#d62728", "#9467bd"], width=0.55)
    plt.title("High-Frequency Spectral Energy Discrepancy vs. Real Photos", fontsize=12, fontweight="bold")
    plt.ylabel("High-Frequency Deviation (%)", fontsize=11)
    plt.axhline(0, color="black", linestyle="-", lw=1)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.xticks(rotation=15, ha="right", fontsize=10)
    
    for bar in bars:
        yval = bar.get_height()
        va = 'bottom' if yval >= 0 else 'top'
        plt.text(bar.get_x() + bar.get_width()/2, yval + (0.5 if yval>=0 else -1.5), f"{yval:+.1f}%", ha='center', va=va, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(out_dir / "high_frequency_deviation.png", dpi=300)
    plt.close()
    print(f"Saved High-Frequency Deviation plot to {out_dir / 'high_frequency_deviation.png'}")
    
    print("\nEXP-7 Fourier Isolation Analysis Complete!")

if __name__ == "__main__":
    main()
