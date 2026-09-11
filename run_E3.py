import os
import yaml
import json
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay
import torch
from torch.optim import Adam
import pandas as pd
import numpy as np
import sys

sys.path.insert(0, r"e:\truthlens3")

from ml.utils.seed import set_seed
from ml.data.dataloader import create_dataloaders
from ml.training.trainer import Trainer
from ml.models.multidomain_model import MultiDomainModel
from ml.training.loss import BinaryFocalLossWithLogits
from ml.evaluation.metrics import compute_metrics

def main():
    exp_dir = Path(r"e:\truthlens3\experiments\E3")
    exp_dir.mkdir(parents=True, exist_ok=True)

    config_path = r"e:\truthlens3\ml\configs\multidomain.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # E3 DIFFERENCE: ATTENTION FUSION
    if "model" not in config: config["model"] = {}
    if "fusion" not in config["model"]: config["model"]["fusion"] = {}
    config["model"]["fusion"]["type"] = "attention"
    
    config["training"]["loss_fn"] = "focal"
    if "augmentation" not in config: config["augmentation"] = {}
    config["augmentation"]["cutout"] = {"enabled": False, "probability": 0.0}

    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, sort_keys=False)

    set_seed(config.get("seed", 42))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler(exp_dir / "training_log.csv"), logging.StreamHandler()])
    logger = logging.getLogger("E3")

    data_dirs = {'train': r'e:\truthlens3\datasets\processed\train', 'val': r'e:\truthlens3\datasets\processed\val'}
    loaders = create_dataloaders(data_dirs, config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiDomainModel(config).to(device)

    wd = config["training"].get("weight_decay", 1e-4)
    optimizer = Adam(model.get_param_groups(head_lr=config["training"]["head_lr"], backbone_lr=config["training"]["backbone_lr"]), weight_decay=wd)
    criterion = BinaryFocalLossWithLogits(gamma=2.0, alpha=0.5)

    trainer = Trainer(model, optimizer, criterion, None, device, logger, str(exp_dir))
    trainer.grad_acc_steps = config["training"].get("grad_accumulation_steps", 2)
    epochs = config["training"].get("epochs", 10)

    print("Starting E3 Training...")
    history = trainer.fit(loaders['train'], loaders['val'], epochs)
    print("Training complete.")

    if (exp_dir / "best_model.pt").exists():
        if (exp_dir / "best_model.pth").exists():
            (exp_dir / "best_model.pth").unlink()
        (exp_dir / "best_model.pt").rename(exp_dir / "best_model.pth")
    if (exp_dir / "final_model.pt").exists():
        if (exp_dir / "last_model.pth").exists():
            (exp_dir / "last_model.pth").unlink()
        (exp_dir / "final_model.pt").rename(exp_dir / "last_model.pth")

    print("Running final evaluation on best model...")
    best_checkpoint = torch.load(exp_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    all_probs = []
    all_targets = []
    val_loss = 0.0

    with torch.no_grad():
        for inputs, targets in loaders["val"]:
            if isinstance(inputs, (list, tuple)):
                inputs = [t.to(device) for t in inputs]
            else:
                inputs = inputs.to(device)
                
            targets = targets.to(device).float()
            
            with torch.amp.autocast('cuda'):
                logits = model(spatial=inputs[0], frequency=inputs[1], residual=inputs[2]).squeeze(-1) if isinstance(inputs, list) else model(inputs).squeeze(-1)
                loss = criterion(logits, targets)
            
            val_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

    val_loss /= len(loaders["val"])
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs >= 0.5).astype(int)

    metrics = compute_metrics(all_targets, all_preds, all_probs)
    metrics["validation_loss"] = val_loss
    metrics["best_validation_auc"] = best_checkpoint.get("metrics", {}).get("auc", metrics.get("auc_roc", 0.0))
    metrics["epoch_of_best_auc"] = best_checkpoint.get("epoch", -1)

    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    with open(exp_dir / "results.txt", "w") as f:
        f.write("EXPERIMENT 3 (E3) RESULTS\n")
        f.write("="*25 + "\n")
        f.write(f"Best Validation AUC: {metrics['best_validation_auc']:.4f}\n")
        f.write(f"Epoch of Best AUC: {metrics['epoch_of_best_auc']}\n")
        f.write(f"Validation Loss: {metrics['validation_loss']:.4f}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall: {metrics['recall']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
        f.write(f"ROC-AUC: {metrics.get('auc_roc', 0.0):.4f}\n")
        f.write(f"PR-AUC: {metrics.get('auc_pr', 0.0):.4f}\n")

    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {metrics.get('auc_roc', 0.0):.4f}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (E3)')
    plt.legend()
    plt.savefig(exp_dir / "roc_curve.png")
    plt.close()

    cm = confusion_matrix(all_targets, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'AI'])
    disp.plot(cmap='Blues')
    plt.title('Confusion Matrix (E3)')
    plt.savefig(exp_dir / "confusion_matrix.png")
    plt.close()

    print("E3 fully completed. Results saved to experiments/E3/")

if __name__ == "__main__":
    main()
