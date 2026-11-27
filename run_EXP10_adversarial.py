import os
import cv2
import json
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score

import sys
sys.path.insert(0, r"e:\truthlens3")

from ml.models.multidomain_model import MultiDomainModel
from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor

class AdversarialAttackDataset(Dataset):
    """
    Test dataset capable of applying active anti-forensics obfuscations:
    - Clean
    - Median Filtering (3x3 anti-residual filter)
    - Additive Gaussian Noise (spectral disruption)
    - Contrast / Histogram Jitter (CLAHE)
    """
    def __init__(self, root_dir, attack_type="clean", image_size=224, samples_per_class=1000):
        self.root_dir = Path(root_dir)
        self.attack_type = attack_type
        self.image_size = image_size
        
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size, sigma=3.0)
        
        self.samples = []
        real_dir = self.root_dir / 'real'
        ai_dir = self.root_dir / 'ai_generated'
        
        if real_dir.exists():
            real_paths = list(real_dir.glob('*.jpg'))[:samples_per_class]
            for p in real_paths:
                self.samples.append((str(p), 0))
                
        if ai_dir.exists():
            ai_paths = list(ai_dir.glob('*.jpg'))[:samples_per_class]
            for p in ai_paths:
                self.samples.append((str(p), 1))
                
    def __len__(self):
        return len(self.samples)
        
    def apply_attack(self, img_bgr):
        if self.attack_type == "clean":
            return img_bgr
        elif self.attack_type == "median_blur":
            # Classic anti-forensic median filter
            return cv2.medianBlur(img_bgr, 3)
        elif self.attack_type == "gaussian_noise":
            # Additive noise to disrupt high-frequency Fourier spikes
            noise = np.random.normal(0, 15, img_bgr.shape).astype(np.float32)
            noisy = np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            return noisy
        elif self.attack_type == "contrast_jitter":
            # Non-linear adaptive histogram equalization (CLAHE)
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return img_bgr

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to read: {path}")
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = self.apply_attack(img)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        t_spatial = self.spatial_extractor.extract_tensor(img_rgb)
        t_freq = self.frequency_extractor.extract_tensor(img_rgb)
        t_res = self.residual_extractor.extract_tensor(img_rgb)
        
        return (t_spatial, t_freq, t_res), label

def fgsm_attack_evaluation(model, dataloader, model_type, epsilon, device):
    """
    Evaluates adversarial evasion using the Fast Gradient Sign Method (FGSM).
    Adversary perturbs input to minimize synthetic detection probability:
    x_adv = x - eps * sign(grad_x)
    """
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    
    all_probs = []
    all_targets = []
    
    for inputs, targets in dataloader:
        t_spatial, t_freq, t_res = [t.clone().detach().to(device) for t in inputs]
        targets_gpu = targets.clone().detach().to(device).float()
        
        # Enable gradient tracking on spatial input
        t_spatial.requires_grad = True
        
        if model_type == "multidomain":
            logits = model(spatial=t_spatial, frequency=t_freq, residual=t_res).squeeze(-1)
        elif model_type == "spatial":
            logits = model(spatial=t_spatial).squeeze(-1)
        elif model_type == "frequency":
            logits = model(frequency=t_freq).squeeze(-1)
        elif model_type == "residual":
            logits = model(residual=t_res).squeeze(-1)
            
        loss = criterion(logits, targets_gpu)
        model.zero_grad()
        loss.backward()
        
        # Perturbation step: for AI images (target=1), adversary pushes prediction towards 0
        if t_spatial.grad is not None:
            sign_data_grad = t_spatial.grad.sign()
            # Push opposite to loss gradient to fool detector
            perturbed_spatial = t_spatial - epsilon * sign_data_grad
            perturbed_spatial = torch.clamp(perturbed_spatial, 0, 1).detach()
        else:
            perturbed_spatial = t_spatial.detach()
            
        del loss, logits, t_spatial
        torch.cuda.empty_cache()
            
        with torch.no_grad():
            if model_type == "multidomain":
                adv_logits = model(spatial=perturbed_spatial, frequency=t_freq, residual=t_res).squeeze(-1)
            elif model_type == "spatial":
                adv_logits = model(spatial=perturbed_spatial).squeeze(-1)
            elif model_type == "frequency":
                adv_logits = model(frequency=t_freq).squeeze(-1)
            elif model_type == "residual":
                adv_logits = model(residual=t_res).squeeze(-1)
                
            probs = torch.sigmoid(adv_logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.numpy())
            
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs >= 0.5).astype(int)
    
    auc = roc_auc_score(all_targets, all_probs)
    acc = accuracy_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    
    return {"auc_roc": float(auc), "accuracy": float(acc), "recall": float(rec), "precision": float(prec)}

def standard_evaluation(model, dataloader, model_type, device):
    model.eval()
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            t_spatial, t_freq, t_res = [t.to(device) for t in inputs]
            
            if model_type == "multidomain":
                logits = model(spatial=t_spatial, frequency=t_freq, residual=t_res).squeeze(-1)
            elif model_type == "spatial":
                logits = model(spatial=t_spatial).squeeze(-1)
            elif model_type == "frequency":
                logits = model(frequency=t_freq).squeeze(-1)
            elif model_type == "residual":
                logits = model(residual=t_res).squeeze(-1)
                
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.numpy())
            
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs >= 0.5).astype(int)
    
    auc = roc_auc_score(all_targets, all_probs)
    acc = accuracy_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    
    return {"auc_roc": float(auc), "accuracy": float(acc), "recall": float(rec), "precision": float(prec)}

def main():
    out_dir = Path(r"e:\truthlens3\experiments\EXP10_adversarial_robustness")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    test_dir = r"e:\truthlens3\datasets\processed\exp3\test"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running EXP-10 Adversarial Robustness Run on device: {device}")
    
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
        
    attack_scenarios = [
        ("Clean (Baseline)", "clean", None),
        ("Median Filter (3x3 Anti-Forensics)", "median_blur", None),
        ("Gaussian Noise Injection (sigma=15)", "gaussian_noise", None),
        ("Contrast/Histogram Jitter (CLAHE)", "contrast_jitter", None),
        ("Adversarial FGSM Attack (eps=4/255)", "fgsm", 4.0 / 255.0),
        ("Adversarial FGSM Attack (eps=8/255)", "fgsm", 8.0 / 255.0)
    ]
    
    results = []
    
    for attack_name, attack_type, param in attack_scenarios:
        print(f"\n==========================================")
        print(f"Testing Attack Scenario: {attack_name}")
        print(f"==========================================")
        
        if attack_type == "fgsm":
            # Clean dataset, then run dynamic gradient perturbation
            ds = AdversarialAttackDataset(test_dir, attack_type="clean", samples_per_class=1000)
            loader = DataLoader(ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=(device=="cuda"))
            
            for model_name, (model, mtype) in loaded_models.items():
                t0 = time.time()
                metrics = fgsm_attack_evaluation(model, loader, mtype, epsilon=param, device=device)
                print(f"  [{model_name}] ROC-AUC: {metrics['auc_roc']:.4f} | Acc: {metrics['accuracy']:.4f} ({time.time()-t0:.1f}s)")
                results.append({
                    "Attack Scenario": attack_name,
                    "Model": model_name,
                    "ROC-AUC": round(metrics["auc_roc"], 4),
                    "Accuracy": round(metrics["accuracy"], 4),
                    "Recall": round(metrics["recall"], 4),
                    "Precision": round(metrics["precision"], 4)
                })
        else:
            ds = AdversarialAttackDataset(test_dir, attack_type=attack_type, samples_per_class=1000)
            loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=(device=="cuda"))
            
            for model_name, (model, mtype) in loaded_models.items():
                t0 = time.time()
                metrics = standard_evaluation(model, loader, mtype, device=device)
                print(f"  [{model_name}] ROC-AUC: {metrics['auc_roc']:.4f} | Acc: {metrics['accuracy']:.4f} ({time.time()-t0:.1f}s)")
                results.append({
                    "Attack Scenario": attack_name,
                    "Model": model_name,
                    "ROC-AUC": round(metrics["auc_roc"], 4),
                    "Accuracy": round(metrics["accuracy"], 4),
                    "Recall": round(metrics["recall"], 4),
                    "Precision": round(metrics["precision"], 4)
                })
                
    df = pd.DataFrame(results)
    csv_path = out_dir / "adversarial_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw adversarial metrics to {csv_path}")
    
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(results, f, indent=4)
        
    # Visualizations
    # 1. Bar Chart Comparison
    pivot_df = df.pivot(index="Attack Scenario", columns="Model", values="ROC-AUC")
    ordered_attacks = [a[0] for a in attack_scenarios]
    pivot_df = pivot_df.reindex(ordered_attacks)
    
    plt.figure(figsize=(12, 6))
    ax = pivot_df.plot(kind="bar", figsize=(12, 6), colormap="turbo", width=0.8)
    plt.title("EXP-10: Robustness Under Active Anti-Forensics & Adversarial Attacks", fontsize=13, fontweight="bold")
    plt.ylabel("ROC-AUC Score", fontsize=11)
    plt.xlabel("Adversarial Obfuscation Attack", fontsize=11)
    plt.ylim([0.40, 0.90])
    plt.axhline(0.5, color="red", linestyle="--", alpha=0.6, label="Random Guess (0.50)")
    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Model Architecture", loc="upper right")
    plt.grid(axis="y", linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig(out_dir / "attack_vulnerability_matrix.png", dpi=300)
    plt.close()
    
    # 2. Adversarial Evasion Decay Curve
    fgsm_scenarios = ["Clean (Baseline)", "Adversarial FGSM Attack (eps=4/255)", "Adversarial FGSM Attack (eps=8/255)"]
    fgsm_df = pivot_df.loc[fgsm_scenarios]
    
    plt.figure(figsize=(8, 5))
    for col in fgsm_df.columns:
        plt.plot(["Clean", "FGSM eps=4/255", "FGSM eps=8/255"], fgsm_df[col], marker='s', lw=2.5, label=col)
    plt.title("Adversarial Evasion Curve: Evasion Attack Resistance", fontsize=12, fontweight="bold")
    plt.ylabel("ROC-AUC", fontsize=11)
    plt.xlabel("Adversarial Attack Magnitude (Epsilon)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "adversarial_robustness_curve.png", dpi=300)
    plt.close()
    
    print("\nEXP-10 Adversarial Robustness Run Completed Successfully!")

if __name__ == "__main__":
    main()
