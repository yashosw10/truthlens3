import os
import re
import yaml
from pathlib import Path

# 1. Update config
config_path = r"e:\truthlens3\ml\configs\multidomain.yaml"
with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

cfg["training"]["batch_size"] = 8
cfg["training"]["grad_accumulation_steps"] = 2
cfg["training"]["mixed_precision"] = True
cfg["training"]["loss_fn"] = "focal"
cfg["training"]["weight_decay"] = 1.0e-4

if "augmentation" not in cfg:
    cfg["augmentation"] = {}
cfg["augmentation"]["cutout"] = {"enabled": True, "probability": 0.35}

with open(config_path, "w") as f:
    yaml.dump(cfg, f, sort_keys=False)

# 2. Update Attention Fusion
attention_code = """import torch
import torch.nn as nn

class AttentionFusion(nn.Module):
    def __init__(self, in_features: int = 1280):
        super().__init__()
        self.in_features = in_features
        # LayerNorm -> Linear -> GELU -> Dropout -> Linear -> Softmax
        self.attention = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, spatial_feat: torch.Tensor, freq_feat: torch.Tensor, res_feat: torch.Tensor) -> torch.Tensor:
        # Stack features: [B, 3, in_features]
        stacked = torch.stack([spatial_feat, freq_feat, res_feat], dim=1)
        
        # Compute scores: [B, 3, 1]
        scores = self.attention(stacked)
        weights = self.softmax(scores)
        
        # Weighted sum: [B, in_features]
        fused = torch.sum(stacked * weights, dim=1)
        return fused
"""
with open(r"e:\truthlens3\ml\models\fusion\attention_fusion.py", "w") as f:
    f.write(attention_code)

# 3. Add Focal Loss and update Trainer
loss_code = """import torch
import torch.nn as nn
import torch.nn.functional as F

class BinaryFocalLossWithLogits(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
"""
with open(r"e:\truthlens3\ml\training\loss.py", "w") as f:
    f.write(loss_code)

# Update Trainer
trainer_path = r"e:\truthlens3\ml\training\trainer.py"
with open(trainer_path, "r") as f:
    t_code = f.read()

# Add GradScaler and accumulation
if "GradScaler" not in t_code:
    t_code = t_code.replace("import torch.nn as nn", "import torch.nn as nn\nfrom torch.cuda.amp import GradScaler, autocast")
    t_code = t_code.replace("self.device = device", "self.device = device\n        self.scaler = GradScaler()\n        self.grad_acc_steps = 2")
    
    # Train epoch replace
    train_fn_old = """        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs = self._to_device(inputs)
            labels = labels.to(self.device).float()
            
            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(logits.squeeze(-1), labels)
            
            loss.backward()
            self.optimizer.step()"""
            
    train_fn_new = """        self.optimizer.zero_grad()
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs = self._to_device(inputs)
            labels = labels.to(self.device).float()
            
            with autocast():
                logits = self.model(inputs)
                loss = self.criterion(logits.squeeze(-1), labels) / self.grad_acc_steps
            
            self.scaler.scale(loss).backward()
            
            if (batch_idx + 1) % self.grad_acc_steps == 0 or (batch_idx + 1) == len(dataloader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()"""
    
    t_code = t_code.replace(train_fn_old, train_fn_new)
    
with open(trainer_path, "w") as f:
    f.write(t_code)

# 4. Fix dataloader.py
dl_code = """import torch
from torch.utils.data import DataLoader
from pathlib import Path
from ml.data.dataset import TruthLensDataset
from ml.data.preprocessing import get_transforms

def create_single_dataloader(data_dir: str | Path, config: dict, split: str = 'train') -> DataLoader:
    is_train = split == 'train'
    transform = get_transforms(split=split, config=config)
    
    dataset = TruthLensDataset(
        root_dir=data_dir,
        mode=config.get('mode', 'multidomain'),
        transform=transform,
        image_size=config.get('data', {}).get('image_size', 224),
        sigma=config.get('preprocessing', {}).get('gaussian_sigma', 3.0)
    )
    
    generator = torch.Generator()
    generator.manual_seed(config.get('seed', 42))
    
    loader = DataLoader(
        dataset,
        batch_size=config.get('training', {}).get('batch_size', 16),
        shuffle=is_train,
        drop_last=is_train,
        num_workers=config.get('data', {}).get('num_workers', 4),
        pin_memory=config.get('data', {}).get('pin_memory', True),
        generator=generator
    )
    return loader

def create_dataloaders(data_dirs: dict, config: dict) -> dict:
    loaders = {}
    for split, dir_path in data_dirs.items():
        loaders[split] = create_single_dataloader(dir_path, config, split)
    return loaders
"""
with open(r"e:\truthlens3\ml\data\dataloader.py", "w") as f:
    f.write(dl_code)

# 5. Fix preprocessing.py
pre_code = """import cv2
import numpy as np
import random

def get_transforms(split: str, config: dict = None):
    def transform_fn(img):
        # img is numpy uint8 RGB image
        if split == 'train':
            # Horizontal flip
            if random.random() > 0.5:
                img = cv2.flip(img, 1)
                
            # Cutout
            cutout_cfg = config.get('augmentation', {}).get('cutout', {}) if config else {}
            if cutout_cfg.get('enabled', False) and random.random() < cutout_cfg.get('probability', 0.35):
                h, w = img.shape[:2]
                mask_size = int(h * 0.2)
                x = random.randint(0, w - mask_size)
                y = random.randint(0, h - mask_size)
                img[y:y+mask_size, x:x+mask_size] = 0
                
        return img
    return transform_fn
"""
with open(r"e:\truthlens3\ml\data\preprocessing.py", "w") as f:
    f.write(pre_code)

# 6. Fix dataset.py
ds_code = """import torch
from torch.utils.data import Dataset
from pathlib import Path
import cv2

from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor

class TruthLensDataset(Dataset):
    def __init__(self, root_dir, mode='multidomain', transform=None, image_size=224, sigma=3.0):
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.transform = transform
        self.image_size = image_size
        
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size, sigma=sigma)
        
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

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None: raise ValueError(f"Failed to load: {img_path}")
            
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            img = self.transform(img)
            
        if self.mode == 'spatial': return self.spatial_extractor.extract_tensor(img), label
        elif self.mode == 'frequency': return self.frequency_extractor.extract_tensor(img), label
        elif self.mode == 'residual': return self.residual_extractor.extract_tensor(img), label
        elif self.mode == 'multidomain':
            return (self.spatial_extractor.extract_tensor(img), 
                    self.frequency_extractor.extract_tensor(img), 
                    self.residual_extractor.extract_tensor(img)), label
"""
with open(r"e:\truthlens3\ml\data\dataset.py", "w") as f:
    f.write(ds_code)

# 7. Update train_multidomain.py
tm_code = """import argparse
import yaml
import logging
from pathlib import Path
import torch
from torch.optim import Adam

from ml.utils.seed import set_seed
from ml.utils.logger import setup_logger
from ml.data.dataloader import create_dataloaders
from ml.training.trainer import Trainer
from ml.models.multidomain_model import MultiDomainModel
from ml.training.loss import BinaryFocalLossWithLogits

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="ml/configs/multidomain.yaml")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="models/multidomain")
    parser.add_argument("--fusion-type", type=str, choices=["concat", "attention"], default=None)
    return parser.parse_args()

def main():
    args = parse_args()
    with open(args.config, "r") as f: config = yaml.safe_load(f)
    if args.fusion_type: config["fusion"]["type"] = args.fusion_type
    
    set_seed(config.get("seed", 42))
    logger = setup_logger("train_multidomain", log_dir=args.output_dir)
    
    data_dirs = {'train': str(Path(args.data_dir)/'train'), 'val': str(Path(args.data_dir)/'val')}
    loaders = create_dataloaders(data_dirs, config)
    
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    model = MultiDomainModel(config).to(device)
    
    wd = config["training"].get("weight_decay", 1e-4)
    optimizer = Adam(model.get_param_groups(
        head_lr=config["training"]["head_lr"], 
        backbone_lr=config["training"]["backbone_lr"]
    ), weight_decay=wd)
    
    loss_type = config["training"].get("loss_fn", "bce")
    if loss_type == "focal":
        criterion = BinaryFocalLossWithLogits(gamma=2.0, alpha=0.5)
    else:
        criterion = torch.nn.BCEWithLogitsLoss()
        
    trainer = Trainer(model, optimizer, criterion, None, device, logger, args.output_dir)
    trainer.grad_acc_steps = config["training"].get("grad_accumulation_steps", 2)
    trainer.fit(loaders['train'], loaders['val'], config["training"]["epochs"])

if __name__ == "__main__":
    main()
"""
with open(r"e:\truthlens3\ml\training\train_multidomain.py", "w") as f:
    f.write(tm_code)

print("Upgrades applied successfully!")
