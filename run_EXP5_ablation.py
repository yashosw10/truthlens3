import os
import yaml
import json
import logging
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torch.optim import Adam
import pandas as pd
import numpy as np
import sys
import shutil
import time

sys.path.insert(0, r"e:\truthlens3")

from ml.utils.seed import set_seed
from ml.data.dataset import TruthLensDataset
from ml.data.preprocessing import get_transforms
from ml.training.trainer import Trainer
from ml.models.multidomain_model import MultiDomainModel
from ml.training.loss import BinaryFocalLossWithLogits
from ml.evaluation.metrics import compute_metrics
from ml.data.dataloader import create_single_dataloader

def train_ablation(branch_name: str, epochs: int = 10):
    assert branch_name in ["frequency", "residual"], f"Invalid branch: {branch_name}"
    
    exp_dir = Path(rf"e:\truthlens3\experiments\{branch_name}_only")
    exp_dir.mkdir(parents=True, exist_ok=True)

    config_path = r"e:\truthlens3\ml\configs\multidomain.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Configure single branch ablation
    config["mode"] = branch_name
    if "model" not in config: config["model"] = {}
    if "branches" not in config["model"]: config["model"]["branches"] = {}
    
    config["model"]["branches"]["spatial"] = (branch_name == "spatial")
    config["model"]["branches"]["frequency"] = (branch_name == "frequency")
    config["model"]["branches"]["residual"] = (branch_name == "residual")
    
    if "fusion" not in config["model"]: config["model"]["fusion"] = {}
    config["model"]["fusion"]["type"] = "concat"
    config["model"]["fusion"]["hidden_dim"] = 512
    config["model"]["fusion"]["dropout"] = 0.3
    
    config["training"]["loss_fn"] = "focal"
    config["training"]["batch_size"] = 16
    config["training"]["grad_accumulation_steps"] = 2
    config["training"]["epochs"] = epochs
    config["training"]["mixed_precision"] = True
    
    if "augmentation" not in config: config["augmentation"] = {}
    config["augmentation"]["cutout"] = {"enabled": True, "probability": 0.35}

    with open(exp_dir / "config_used.yaml", "w") as f:
        yaml.dump(config, f, sort_keys=False)

    seed = config.get("seed", 42)
    set_seed(seed)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(exp_dir / "training_log.txt"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(f"EXP5_{branch_name.upper()}")
    logger.info(f"Starting EXP-5 Ablation: {branch_name.upper()} ONLY")

    train_dir = r"e:\truthlens3\datasets\processed\exp3\train"
    test_dir = r"e:\truthlens3\datasets\processed\exp3\test"

    train_transform = get_transforms(split='train', config=config)
    val_transform = get_transforms(split='val', config=config)
    
    full_train_ds = TruthLensDataset(root_dir=train_dir, mode=branch_name, transform=train_transform)
    full_val_ds = TruthLensDataset(root_dir=train_dir, mode=branch_name, transform=val_transform)
    
    gen = torch.Generator().manual_seed(seed)
    train_len = int(0.85 * len(full_train_ds))
    val_len = len(full_train_ds) - train_len
    train_dataset_split, val_dataset_split = random_split(full_train_ds, [train_len, val_len], generator=gen)
    
    train_subset = Subset(full_train_ds, train_dataset_split.indices)
    val_subset = Subset(full_val_ds, val_dataset_split.indices)
    
    batch_size = config.get('training', {}).get('batch_size', 16)
    nw = 2
    pm = True if torch.cuda.is_available() else False
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=nw, pin_memory=pm, generator=gen)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=pm)
    test_loader = create_single_dataloader(test_dir, config, split='val')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using computation device: {device}")
    
    model = MultiDomainModel(config).to(device)

    wd = config["training"].get("weight_decay", 1e-4)
    optimizer = Adam(
        model.get_param_groups(head_lr=config["training"]["head_lr"], backbone_lr=config["training"]["backbone_lr"]),
        weight_decay=wd
    )
    criterion = BinaryFocalLossWithLogits(gamma=2.0, alpha=0.5)

    trainer = Trainer(model, optimizer, criterion, None, device, logger, str(exp_dir))
    trainer.grad_acc_steps = config["training"].get("grad_accumulation_steps", 2)
    trainer.use_amp = config["training"].get("mixed_precision", True) and (device == "cuda")

    logger.info(f"Training across {len(train_subset)} samples, validating across {len(val_subset)} samples")
    start_time = time.time()
    history = trainer.fit(train_loader, val_loader, epochs)
    duration = time.time() - start_time
    logger.info(f"Training completed in {duration/60:.2f} minutes.")

    pd.DataFrame(history).to_csv(exp_dir / "training_history.csv", index=False)

    if (exp_dir / "best_model.pt").exists():
        if (exp_dir / "best_model.pth").exists():
            (exp_dir / "best_model.pth").unlink()
        (exp_dir / "best_model.pt").rename(exp_dir / "best_model.pth")

    logger.info(f"Running Cross-Generator Evaluation on Unseen Midjourney ({branch_name.upper()} ONLY)...")
    best_checkpoint = torch.load(exp_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    all_probs = []
    all_targets = []
    test_loss = 0.0

    with torch.no_grad():
        for inputs, targets in test_loader:
            if isinstance(inputs, (list, tuple)):
                inputs = [t.to(device) for t in inputs]
            else:
                inputs = inputs.to(device)
                
            targets = targets.to(device).float()
            
            if device == "cuda" and trainer.use_amp:
                with torch.amp.autocast('cuda'):
                    logits = model(inputs).squeeze(-1)
                    loss = criterion(logits, targets)
            else:
                logits = model(inputs).squeeze(-1)
                loss = criterion(logits, targets)
            
            test_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

    test_loss /= len(test_loader)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs >= 0.5).astype(int)

    metrics = compute_metrics(all_targets, all_preds, all_probs)
    metrics["test_loss"] = float(test_loss)
    metrics["best_internal_val_auc"] = float(max(history["val_auc"])) if "val_auc" in history else 0.0
    metrics["epoch_of_best_auc"] = int(np.argmax(history["val_auc"]) + 1) if "val_auc" in history else 0
    metrics["training_duration_seconds"] = float(duration)
    metrics["test_class_distribution"] = {
        "Real": int((all_targets == 0).sum()),
        "AI_Generated": int((all_targets == 1).sum())
    }

    logger.info(f"Final Test ROC-AUC: {metrics['auc_roc']:.4f}")
    logger.info(f"Final Test Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Final Test Specificity: {metrics['specificity']:.4f}")
    logger.info(f"Final Test Precision: {metrics['precision']:.4f}")
    logger.info(f"Final Test Recall: {metrics['recall']:.4f}")

    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # ROC Plot
    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"{branch_name.capitalize()} Only ROC (AUC = {metrics['auc_roc']:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"EXP-5 Ablation: {branch_name.capitalize()} Only (Midjourney)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(exp_dir / "roc_curve.png", dpi=300)
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "AI-Generated"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f"EXP-5 Confusion Matrix ({branch_name.capitalize()} Only)")
    plt.savefig(exp_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    logger.info(f"EXP-5 {branch_name.capitalize()} ablation completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", type=str, required=True, choices=["frequency", "residual"])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    train_ablation(args.branch, args.epochs)
