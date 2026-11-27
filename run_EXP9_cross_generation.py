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

class GenerationalDataset(Dataset):
    """
    Dataset stratified across generator evolution tiers:
    Gen-1 (Early Tools): BigGAN, GLIDE, ADM
    Gen-2 (Mainstream): SD15, VQDM
    Gen-3 (Advanced/High-Fidelity): Midjourney, Wukong
    Authentic: Real Photography
    """
    def __init__(self, image_size=224, samples_per_class=500):
        self.image_size = image_size
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size, sigma=3.0)
        
        # Generation mapping
        # Gen-1: Early generative models (2020-2021)
        # Gen-2: Mainstream latent diffusion (2022)
        # Gen-3: High-aesthetic / commercial diffusion (2023+)
        self.gen_tier_map = {
            "BigGAN": "Gen-1 (Early)",
            "GLIDE": "Gen-1 (Early)",
            "ADM": "Gen-1 (Early)",
            "SD15": "Gen-2 (Mainstream)",
            "VQDM": "Gen-2 (Mainstream)",
            "Midjourney": "Gen-3 (Advanced)",
            "Wukong": "Gen-3 (Advanced)"
        }
        
        self.samples = []
        
        # 1. Real Photography (1500 samples)
        real_paths = list(Path(r"e:\truthlens3\datasets\processed\exp3\test\real").glob("*.jpg"))
        for p in real_paths[:samples_per_class * 3]:
            self.samples.append((str(p), 0, "Real", "Authentic"))
            
        # 2. BigGAN & GLIDE
        exp4_ai = Path(r"e:\truthlens3\datasets\processed\exp4\test\ai_generated")
        for gen in ["BigGAN", "GLIDE"]:
            paths = [p for p in exp4_ai.glob("*.jpg") if f"test_{gen}_" in p.name][:samples_per_class]
            for p in paths:
                self.samples.append((str(p), 1, gen, self.gen_tier_map[gen]))
                
        # 3. ADM & VQDM & Wukong
        exp8_ai = Path(r"e:\truthlens3\datasets\processed\exp8\ai_generated")
        for gen in ["ADM", "VQDM", "Wukong"]:
            paths = [p for p in exp8_ai.glob("*.jpg") if f"test_{gen}_" in p.name][:samples_per_class]
            for p in paths:
                self.samples.append((str(p), 1, gen, self.gen_tier_map[gen]))
                
        # 4. SD15
        sd15_paths = list(Path(r"e:\truthlens3\datasets\processed\exp3\train\ai_generated").glob("*.jpg"))[:samples_per_class]
        for p in sd15_paths:
            self.samples.append((str(p), 1, "SD15", self.gen_tier_map["SD15"]))
            
        # 5. Midjourney
        mj_paths = list(Path(r"e:\truthlens3\datasets\processed\exp3\test\ai_generated").glob("*.jpg"))[:samples_per_class]
        for p in mj_paths:
            self.samples.append((str(p), 1, "Midjourney", self.gen_tier_map["Midjourney"]))
            
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        path, label, gen, tier = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to load: {path}")
            
        img = cv2.resize(img, (self.image_size, self.image_size))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        t_spatial = self.spatial_extractor.extract_tensor(img_rgb)
        t_freq = self.frequency_extractor.extract_tensor(img_rgb)
        t_res = self.residual_extractor.extract_tensor(img_rgb)
        
        return (t_spatial, t_freq, t_res), label, gen, tier

def main():
    out_dir = Path(r"e:\truthlens3\experiments\EXP9_cross_generation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running EXP-9 Cross-Generation Evolution Tracking on device: {device}")
    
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
        
    ds = GenerationalDataset(samples_per_class=400)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=(device=="cuda"))
    print(f"Loaded {len(ds)} stratified samples across generations (Gen-1, Gen-2, Gen-3, Real).")
    
    print("\nRunning multi-generational inference...")
    t0 = time.time()
    all_results = {name: {"probs": [], "targets": [], "gens": [], "tiers": []} for name in loaded_models.keys()}
    
    with torch.no_grad():
        for inputs, targets, gens, tiers in loader:
            t_spatial, t_freq, t_res = [t.to(device) for t in inputs]
            target_np = targets.numpy()
            
            for name, (model, mtype) in loaded_models.items():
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
                all_results[name]["tiers"].extend(tiers)
                
    for name in loaded_models.keys():
        for k in all_results[name].keys():
            all_results[name][k] = np.array(all_results[name][k])
            
    print(f"Inference completed in {time.time()-t0:.2f}s!")
    
    # -------------------------------------------------------------
    # Analysis 1: Generational Tier Metrics (Gen-1 vs Gen-2 vs Gen-3)
    # -------------------------------------------------------------
    tiers = ["Gen-1 (Early)", "Gen-2 (Mainstream)", "Gen-3 (Advanced)"]
    tier_records = []
    
    for tier in tiers:
        for model_name, data in all_results.items():
            mask = (data["tiers"] == tier) | (data["tiers"] == "Authentic")
            sub_probs = data["probs"][mask]
            sub_targets = data["targets"][mask]
            sub_preds = (sub_probs >= 0.5).astype(int)
            
            auc = roc_auc_score(sub_targets, sub_probs)
            acc = accuracy_score(sub_targets, sub_preds)
            rec = recall_score(sub_targets, sub_preds, zero_division=0)
            
            gen_only_probs = data["probs"][data["tiers"] == tier]
            mean_ai_prob = float(np.mean(gen_only_probs))
            
            tier_records.append({
                "Generational Tier": tier,
                "Model": model_name,
                "ROC-AUC": round(float(auc), 4),
                "Accuracy": round(float(acc), 4),
                "Detection Recall": round(float(rec), 4),
                "Mean AI Confidence": round(mean_ai_prob, 4)
            })
            
    df_tier = pd.DataFrame(tier_records)
    csv_tier_path = out_dir / "generational_tier_metrics.csv"
    df_tier.to_csv(csv_tier_path, index=False)
    print(f"\nSaved generational metrics to {csv_tier_path}")
    
    # -------------------------------------------------------------
    # Analysis 2: Per-Generator Evolution Tracking
    # -------------------------------------------------------------
    generators_ordered = ["BigGAN", "GLIDE", "ADM", "SD15", "VQDM", "Midjourney", "Wukong"]
    gen_records = []
    
    for gen in generators_ordered:
        for model_name, data in all_results.items():
            mask = (data["gens"] == gen) | (data["gens"] == "Real")
            sub_probs = data["probs"][mask]
            sub_targets = data["targets"][mask]
            sub_preds = (sub_probs >= 0.5).astype(int)
            
            auc = roc_auc_score(sub_targets, sub_probs)
            rec = recall_score(sub_targets, sub_preds, zero_division=0)
            mean_conf = float(np.mean(data["probs"][data["gens"] == gen]))
            
            gen_records.append({
                "Generator": gen,
                "Generational Tier": ds.gen_tier_map[gen],
                "Model": model_name,
                "ROC-AUC": round(float(auc), 4),
                "Recall": round(float(rec), 4),
                "Mean Confidence": round(mean_conf, 4)
            })
            
    df_gen = pd.DataFrame(gen_records)
    csv_gen_path = out_dir / "generator_evolution_metrics.csv"
    df_gen.to_csv(csv_gen_path, index=False)
    
    # Save Full JSON
    final_json = {
        "generational_tier_metrics": tier_records,
        "generator_evolution_metrics": gen_records
    }
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(final_json, f, indent=4)
        
    # -------------------------------------------------------------
    # Visualization 1: Generational Decay Curve (Gen-1 -> Gen-2 -> Gen-3)
    # -------------------------------------------------------------
    pivot_tier = df_tier.pivot(index="Generational Tier", columns="Model", values="ROC-AUC")
    pivot_tier = pivot_tier.reindex(tiers)
    
    plt.figure(figsize=(9, 5))
    markers = ['o', 's', '^', 'D']
    for idx, col in enumerate(pivot_tier.columns):
        plt.plot(pivot_tier.index, pivot_tier[col], marker=markers[idx], lw=2.5, label=col)
        
    plt.title("EXP-9: Model Performance Across Generator Evolution Tiers", fontsize=12, fontweight="bold")
    plt.ylabel("ROC-AUC vs. Authentic Photography", fontsize=11)
    plt.xlabel("Generator Tool Generation", fontsize=11)
    plt.ylim([0.45, 1.0])
    plt.axhline(0.5, color="red", linestyle="--", alpha=0.6, label="Random Baseline (0.50)")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "generational_decay_curve.png", dpi=300)
    plt.close()
    print(f"Saved generational curve to {out_dir / 'generational_decay_curve.png'}")
    
    # -------------------------------------------------------------
    # Visualization 2: Obsolescence Rate Bar Chart
    # -------------------------------------------------------------
    pivot_gen = df_gen.pivot(index="Generator", columns="Model", values="ROC-AUC")
    pivot_gen = pivot_gen.reindex(generators_ordered)
    
    ax = pivot_gen.plot(kind="bar", figsize=(12, 6), colormap="plasma", width=0.8)
    plt.title("EXP-9: Cross-Generator Forensic Obsolescence Matrix", fontsize=13, fontweight="bold")
    plt.ylabel("ROC-AUC Score", fontsize=11)
    plt.xlabel("Generator Chronology (Early 2020 -> Modern 2023+)", fontsize=11)
    plt.ylim([0.35, 1.05])
    plt.axhline(0.5, color="red", linestyle="--", alpha=0.6)
    plt.xticks(rotation=20, ha="right", fontsize=10)
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.legend(title="Model", loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "obsolescence_matrix.png", dpi=300)
    plt.close()
    print(f"Saved obsolescence matrix plot to {out_dir / 'obsolescence_matrix.png'}")
    
    print("\nEXP-9 Cross-Generation Evaluation Completed Successfully!")

if __name__ == "__main__":
    main()
