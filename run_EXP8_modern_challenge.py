import os
import json
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
import cv2

import sys
sys.path.insert(0, r"e:\truthlens3")

from ml.models.multidomain_model import MultiDomainModel
from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor

class ModernChallengeDataset(Dataset):
    def __init__(self, root_dir, image_size=224):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size, sigma=3.0)
        
        self.samples = []
        real_dir = self.root_dir / 'real'
        ai_dir = self.root_dir / 'ai_generated'
        
        if real_dir.exists():
            for p in real_dir.glob('*.jpg'):
                self.samples.append((str(p), 0, "Real"))
                
        if ai_dir.exists():
            for p in ai_dir.glob('*.jpg'):
                # Format: test_{GEN}_{idx}.jpg
                parts = p.stem.split('_')
                gen = parts[1] if len(parts) >= 3 else "AI_Unknown"
                self.samples.append((str(p), 1, gen))
                
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        path, label, gen = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to read: {path}")
        img = cv2.resize(img, (self.image_size, self.image_size))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        t_spatial = self.spatial_extractor.extract_tensor(img_rgb)
        t_freq = self.frequency_extractor.extract_tensor(img_rgb)
        t_res = self.residual_extractor.extract_tensor(img_rgb)
        
        return (t_spatial, t_freq, t_res), label, gen

def evaluate_models_on_dataset(models, loader, device):
    all_results = {name: {"probs": [], "targets": [], "gens": []} for name in models.keys()}
    
    with torch.no_grad():
        for inputs, targets, gens in loader:
            t_spatial, t_freq, t_res = [t.to(device) for t in inputs]
            target_np = targets.numpy()
            
            for name, (model, mtype) in models.items():
                if mtype == "multidomain":
                    logits = model(spatial=t_spatial, frequency=t_freq, residual=t_res)
                elif mtype == "spatial":
                    logits = model(spatial=t_spatial)
                elif mtype == "frequency":
                    logits = model(frequency=t_freq)
                elif mtype == "residual":
                    logits = model(residual=t_res)
                    
                probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                all_results[name]["probs"].extend(probs)
                all_results[name]["targets"].extend(target_np)
                all_results[name]["gens"].extend(gens)
                
    for name in models.keys():
        all_results[name]["probs"] = np.array(all_results[name]["probs"])
        all_results[name]["targets"] = np.array(all_results[name]["targets"])
        all_results[name]["gens"] = np.array(all_results[name]["gens"])
        
    return all_results

def main():
    out_dir = Path(r"e:\truthlens3\experiments\EXP8_modern_challenge")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    test_dir = r"e:\truthlens3\datasets\processed\exp8"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running EXP-8 Modern Generator Challenge on device: {device}")
    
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
    
    loaded_models = {}
    for name, info in model_defs.items():
        print(f"Loading checkpoint: {name}...")
        m = MultiDomainModel(info["config"]).to(device)
        ckpt = torch.load(info["path"], map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        loaded_models[name] = (m, info["type"])
        
    ds = ModernChallengeDataset(test_dir)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=(device=="cuda"))
    print(f"Loaded {len(ds)} test samples across generators: ADM, VQDM, Wukong, and Real.")
    
    print("\nRunning inference...")
    t0 = time.time()
    results = evaluate_models_on_dataset(loaded_models, loader, device)
    print(f"Inference completed in {time.time()-t0:.2f}s!")
    
    # -------------------------------------------------------------
    # Analysis 1: Overall Performance Metrics
    # -------------------------------------------------------------
    overall_metrics = {}
    generators = ["ADM", "VQDM", "Wukong"]
    
    for model_name, data in results.items():
        probs = data["probs"]
        targets = data["targets"]
        preds = (probs >= 0.5).astype(int)
        
        auc = roc_auc_score(targets, probs)
        acc = accuracy_score(targets, preds)
        prec = precision_score(targets, preds, zero_division=0)
        rec = recall_score(targets, preds, zero_division=0)
        spec = float(np.mean((preds == 0)[targets == 0]))
        
        overall_metrics[model_name] = {
            "overall_auc": round(float(auc), 4),
            "overall_accuracy": round(float(acc), 4),
            "overall_specificity": round(float(spec), 4),
            "overall_precision": round(float(prec), 4),
            "overall_recall": round(float(rec), 4)
        }
        
    print("\n==========================================")
    print("OVERALL ZERO-SHOT METRICS (EXP-8)")
    print("==========================================")
    for m, vals in overall_metrics.items():
        print(f"[{m}] AUC: {vals['overall_auc']:.4f} | Acc: {vals['overall_accuracy']:.4f} | Spec: {vals['overall_specificity']:.4f}")
        
    # -------------------------------------------------------------
    # Analysis 2: Per-Generator Breakdown (ROC-AUC against Real)
    # -------------------------------------------------------------
    per_gen_metrics = []
    
    for gen in generators:
        for model_name, data in results.items():
            mask = (data["gens"] == gen) | (data["gens"] == "Real")
            sub_probs = data["probs"][mask]
            sub_targets = data["targets"][mask]
            sub_preds = (sub_probs >= 0.5).astype(int)
            
            sub_auc = roc_auc_score(sub_targets, sub_probs)
            sub_rec = recall_score(sub_targets, sub_preds, zero_division=0)
            
            # Mean probability on this generator
            gen_only_probs = data["probs"][data["gens"] == gen]
            mean_prob = float(np.mean(gen_only_probs))
            
            per_gen_metrics.append({
                "Generator": gen,
                "Model": model_name,
                "ROC-AUC": round(float(sub_auc), 4),
                "Recall (Detection Rate)": round(float(sub_rec), 4),
                "Mean AI Probability": round(mean_prob, 4)
            })
            
    df_gen = pd.DataFrame(per_gen_metrics)
    csv_path = out_dir / "per_generator_summary.csv"
    df_gen.to_csv(csv_path, index=False)
    print(f"\nSaved per-generator breakdown to {csv_path}")
    
    # -------------------------------------------------------------
    # Analysis 3: 3-Tier Decision Engine Calibration (SRS A-2)
    # -------------------------------------------------------------
    # Thresholds: Authentic < 0.35, Inconclusive 0.35-0.65, AI > 0.65
    tier_summary = []
    for model_name, data in results.items():
        for gen in generators + ["Real"]:
            sub_probs = data["probs"][data["gens"] == gen]
            n = len(sub_probs)
            
            pct_authentic = float(np.mean(sub_probs < 0.35)) * 100
            pct_inconclusive = float(np.mean((sub_probs >= 0.35) & (sub_probs <= 0.65))) * 100
            pct_ai = float(np.mean(sub_probs > 0.65)) * 100
            
            tier_summary.append({
                "Model": model_name,
                "Class": gen,
                "Likely Authentic (%)": round(pct_authentic, 1),
                "Inconclusive (%)": round(pct_inconclusive, 1),
                "Likely AI (%)": round(pct_ai, 1)
            })
            
    df_tier = pd.DataFrame(tier_summary)
    df_tier.to_csv(out_dir / "three_tier_decision_breakdown.csv", index=False)
    
    # Save Full JSON
    final_report = {
        "overall_metrics": overall_metrics,
        "per_generator_metrics": per_gen_metrics,
        "three_tier_summary": tier_summary
    }
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(final_report, f, indent=4)
        
    # -------------------------------------------------------------
    # Visualizations
    # -------------------------------------------------------------
    # 1. Per-Generator ROC-AUC Bar Plot
    pivot_gen = df_gen.pivot(index="Generator", columns="Model", values="ROC-AUC")
    ax = pivot_gen.plot(kind="bar", figsize=(10, 5), colormap="tab10", width=0.75)
    plt.title("EXP-8: Zero-Shot ROC-AUC Across Novel Generative Architectures", fontsize=12, fontweight="bold")
    plt.ylabel("ROC-AUC vs Real Photography", fontsize=11)
    plt.ylim([0.40, 1.0])
    plt.axhline(0.5, color="red", linestyle="--", alpha=0.6, label="Random Guess (0.50)")
    plt.xticks(rotation=0, fontsize=10)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "per_generator_roc_auc.png", dpi=300)
    plt.close()
    
    # 2. Multi-Domain 3-Tier Classification Breakdown
    md_tier = df_tier[df_tier["Model"] == "MultiDomain (EXP-3)"].set_index("Class")
    md_tier_plot = md_tier[["Likely Authentic (%)", "Inconclusive (%)", "Likely AI (%)"]]
    
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    md_tier_plot.plot(kind="bar", stacked=True, figsize=(8, 5), color=colors, width=0.6)
    plt.title("Multi-Domain Model: 3-Tier Decision Distribution on Novel Generators", fontsize=12, fontweight="bold")
    plt.ylabel("Percentage (%)", fontsize=11)
    plt.ylim([0, 100])
    plt.xticks(rotation=0, fontsize=10)
    plt.legend(loc="upper right")
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(out_dir / "three_tier_decision_breakdown.png", dpi=300)
    plt.close()
    
    print("\nEXP-8 Modern Generator Challenge Completed Successfully!")

if __name__ == "__main__":
    main()
