import os
import cv2
import json
import yaml
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score

import sys
sys.path.insert(0, r"e:\truthlens3")

from ml.models.multidomain_model import MultiDomainModel
from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor

class DegradedDataset(Dataset):
    """
    Dynamically applies social media degradations to images before feature extraction.
    """
    def __init__(self, root_dir, degradation_type="clean", quality=None, image_size=224):
        self.root_dir = Path(root_dir)
        self.degradation_type = degradation_type
        self.quality = quality
        self.image_size = image_size
        
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size, sigma=3.0)
        
        self.samples = []
        real_dir = self.root_dir / 'real'
        ai_dir = self.root_dir / 'ai_generated'
        
        if real_dir.exists():
            for p in real_dir.rglob('*'):
                if p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.samples.append((str(p), 0))
        if ai_dir.exists():
            for p in ai_dir.rglob('*'):
                if p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.samples.append((str(p), 1))
                    
    def __len__(self):
        return len(self.samples)
        
    def apply_degradation(self, img_bgr):
        if self.degradation_type == "clean":
            return img_bgr
        elif self.degradation_type == "jpeg":
            q = self.quality if self.quality is not None else 70
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
            _, enc = cv2.imencode('.jpg', img_bgr, encode_param)
            return cv2.imdecode(enc, cv2.IMREAD_COLOR)
        elif self.degradation_type == "blur":
            return cv2.GaussianBlur(img_bgr, (5, 5), 1.5)
        elif self.degradation_type == "resize":
            h, w = img_bgr.shape[:2]
            small = cv2.resize(img_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return img_bgr

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to load: {path}")
            
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = self.apply_degradation(img)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        t_spatial = self.spatial_extractor.extract_tensor(img_rgb)
        t_freq = self.frequency_extractor.extract_tensor(img_rgb)
        t_res = self.residual_extractor.extract_tensor(img_rgb)
        
        return (t_spatial, t_freq, t_res), label

def evaluate_model(model, dataloader, model_type, device):
    model.eval()
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            t_spatial, t_freq, t_res = [t.to(device) for t in inputs]
            targets = targets.numpy()
            
            if model_type == "multidomain":
                logits = model(spatial=t_spatial, frequency=t_freq, residual=t_res)
            elif model_type == "spatial":
                logits = model(spatial=t_spatial)
            elif model_type == "frequency":
                logits = model(frequency=t_freq)
            elif model_type == "residual":
                logits = model(residual=t_res)
            else:
                raise ValueError(f"Unknown model_type: {model_type}")
                
            probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets)
            
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs >= 0.5).astype(int)
    
    auc = roc_auc_score(all_targets, all_probs)
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    
    return {
        "auc_roc": float(auc),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec)
    }

def main():
    out_dir = Path(r"e:\truthlens3\experiments\EXP6_degradation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    test_dir = r"e:\truthlens3\datasets\processed\exp3\test"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running EXP-6 Social Media Degradation Evaluation on device: {device}")
    
    # Model checkpoints to compare
    model_defs = {
        "MultiDomain (EXP-3)": {
            "type": "multidomain",
            "path": r"e:\truthlens3\experiments\EXP3\best_model.pth",
            "config": {
                "model": {
                    "branches": {"spatial": True, "frequency": True, "residual": True},
                    "fusion": {"type": "concat", "hidden_dim": 512, "dropout": 0.3}
                }
            }
        },
        "Spatial RGB Only": {
            "type": "spatial",
            "path": r"e:\truthlens3\experiments\EXP4\best_model.pth",
            "config": {
                "model": {
                    "branches": {"spatial": True, "frequency": False, "residual": False},
                    "fusion": {"type": "concat", "hidden_dim": 512, "dropout": 0.3}
                }
            }
        },
        "Noise Residual Only": {
            "type": "residual",
            "path": r"e:\truthlens3\experiments\residual_only\best_model.pth",
            "config": {
                "model": {
                    "branches": {"spatial": False, "frequency": False, "residual": True},
                    "fusion": {"type": "concat", "hidden_dim": 512, "dropout": 0.3}
                }
            }
        },
        "Frequency Only": {
            "type": "frequency",
            "path": r"e:\truthlens3\experiments\frequency_only\best_model.pth",
            "config": {
                "model": {
                    "branches": {"spatial": False, "frequency": True, "residual": False},
                    "fusion": {"type": "concat", "hidden_dim": 512, "dropout": 0.3}
                }
            }
        }
    }
    
    # Load all models into VRAM
    loaded_models = {}
    for name, info in model_defs.items():
        print(f"Loading checkpoint: {name}...")
        m = MultiDomainModel(info["config"]).to(device)
        ckpt = torch.load(info["path"], map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        loaded_models[name] = (m, info["type"])
        
    # Degradation Scenarios to test
    scenarios = [
        ("Clean (Baseline)", "clean", None),
        ("JPEG Q=85 (Light Compression)", "jpeg", 85),
        ("JPEG Q=65 (Social Media / WhatsApp)", "jpeg", 65),
        ("JPEG Q=40 (Heavy Compression)", "jpeg", 40),
        ("Gaussian Blur (5x5, sigma=1.5)", "blur", None),
        ("Downscale (50%) + Upscale", "resize", None)
    ]
    
    results = []
    
    for scenario_name, deg_type, quality in scenarios:
        print(f"\n==========================================")
        print(f"Testing Scenario: {scenario_name}")
        print(f"==========================================")
        
        ds = DegradedDataset(test_dir, degradation_type=deg_type, quality=quality)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=(device=="cuda"))
        
        for model_name, (model, mtype) in loaded_models.items():
            t0 = time.time()
            metrics = evaluate_model(model, loader, mtype, device)
            t1 = time.time()
            print(f"  [{model_name}] ROC-AUC: {metrics['auc_roc']:.4f} | Acc: {metrics['accuracy']:.4f} ({t1-t0:.1f}s)")
            
            results.append({
                "Scenario": scenario_name,
                "Model": model_name,
                "ROC-AUC": metrics["auc_roc"],
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"]
            })
            
    df = pd.DataFrame(results)
    csv_path = out_dir / "degradation_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw degradation metrics to {csv_path}")
    
    # Save JSON summary
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(results, f, indent=4)
        
    # Plot Robustness Comparison Bar Chart
    plt.figure(figsize=(12, 7))
    pivot_df = df.pivot(index="Scenario", columns="Model", values="ROC-AUC")
    # Reorder scenarios
    ordered_scenarios = [s[0] for s in scenarios]
    pivot_df = pivot_df.reindex(ordered_scenarios)
    
    ax = pivot_df.plot(kind="bar", figsize=(12, 6), colormap="viridis", width=0.8)
    plt.title("EXP-6: Robustness Against Social Media Distortions (Cross-Gen Midjourney Test)", fontsize=13, fontweight="bold")
    plt.ylabel("ROC-AUC Score", fontsize=11)
    plt.xlabel("Distortion Scenario", fontsize=11)
    plt.ylim([0.45, 0.90])
    plt.axhline(0.5, color="red", linestyle="--", alpha=0.6, label="Random Guess (0.50)")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Forensic Model", loc="upper right")
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(out_dir / "robustness_comparison.png", dpi=300)
    plt.close()
    print(f"Saved plot to {out_dir / 'robustness_comparison.png'}")
    
    # Plot JPEG Degradation Curve (Clean -> Q85 -> Q65 -> Q40)
    jpeg_scenarios = ["Clean (Baseline)", "JPEG Q=85 (Light Compression)", "JPEG Q=65 (Social Media / WhatsApp)", "JPEG Q=40 (Heavy Compression)"]
    jpeg_df = pivot_df.loc[jpeg_scenarios]
    
    plt.figure(figsize=(8, 5))
    for col in jpeg_df.columns:
        plt.plot(jpeg_df.index, jpeg_df[col], marker='o', lw=2.5, label=col)
    plt.title("Model Degradation Curve: Compression Resistance", fontsize=12, fontweight="bold")
    plt.ylabel("ROC-AUC", fontsize=11)
    plt.xlabel("Compression Severity", fontsize=11)
    plt.xticks(rotation=15, ha="right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "jpeg_degradation_curve.png", dpi=300)
    plt.close()
    print(f"Saved curve to {out_dir / 'jpeg_degradation_curve.png'}")

if __name__ == "__main__":
    main()
