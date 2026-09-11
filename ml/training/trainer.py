import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score
import numpy as np

from ml.utils.checkpoint import save_checkpoint

class Trainer:
    """Trainer class for TruthLens3 models."""
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        scheduler: Any,
        device: torch.device,
        logger: logging.Logger,
        checkpoint_dir: str,
        early_stopping_patience: int = 5
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.device = device
        self.scaler = GradScaler()
        self.grad_acc_steps = 2
        self.logger = logger
        self.checkpoint_dir = Path(checkpoint_dir)
        self.early_stopping_patience = early_stopping_patience
        
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
    def _prepare_inputs(self, inputs: Any) -> Any:
        if isinstance(inputs, (tuple, list)):
            return tuple(tensor.to(self.device) for tensor in inputs)
        return inputs.to(self.device)

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
        for batch in pbar:
            inputs, labels = batch
            inputs = self._prepare_inputs(inputs)
            labels = labels.to(self.device).float()
            
            self.optimizer.zero_grad()
            
            if isinstance(inputs, (tuple, list)):
                logits = self.model(spatial=inputs[0], frequency=inputs[1], residual=inputs[2])
            else:
                logits = self.model(inputs)
                
            loss = self.criterion(logits.squeeze(-1), labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            preds = torch.sigmoid(logits.squeeze(-1)).detach().cpu().numpy()
            all_preds.extend((preds > 0.5).astype(int))
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        epoch_loss = total_loss / len(dataloader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return {'loss': epoch_loss, 'accuracy': epoch_acc}

    def validate_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_probs = []
        all_preds = []
        all_labels = []
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
        with torch.no_grad():
            for batch in pbar:
                inputs, labels = batch
                inputs = self._prepare_inputs(inputs)
                labels = labels.to(self.device).float()
                
                if isinstance(inputs, (tuple, list)):
                    logits = self.model(spatial=inputs[0], frequency=inputs[1], residual=inputs[2])
                else:
                    logits = self.model(inputs)
                    
                loss = self.criterion(logits.squeeze(-1), labels)
                total_loss += loss.item()
                
                probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                all_probs.extend(probs)
                all_preds.extend((probs > 0.5).astype(int))
                all_labels.extend(labels.cpu().numpy())
                
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        epoch_loss = total_loss / len(dataloader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        # Handle cases where only one class is present in validation batch
        try:
            epoch_auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            epoch_auc = 0.5
            
        return {'loss': epoch_loss, 'accuracy': epoch_acc, 'auc': epoch_auc}

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int, save_best: bool = True) -> Dict[str, list]:
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_auc': []}
        best_auc = 0.0
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader, epoch)
            val_metrics = self.validate_epoch(val_loader, epoch)
            
            if self.scheduler is not None:
                self.scheduler.step()
                
            self.logger.info(f"Epoch {epoch}/{epochs}")
            self.logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
            self.logger.info(f"Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, AUC: {val_metrics['auc']:.4f}")
            
            history['train_loss'].append(train_metrics['loss'])
            history['train_acc'].append(train_metrics['accuracy'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            history['val_auc'].append(val_metrics['auc'])
            
            if save_best and val_metrics['auc'] > best_auc:
                best_auc = val_metrics['auc']
                patience_counter = 0
                self.logger.info(f"New best AUC: {best_auc:.4f}. Saving checkpoint.")
                save_path = self.checkpoint_dir / "best_model.pt"
                save_checkpoint(self.model, self.optimizer, epoch, val_metrics, str(save_path))
            else:
                patience_counter += 1
                
            if patience_counter >= self.early_stopping_patience:
                self.logger.info(f"Early stopping triggered after {epoch} epochs.")
                break
                
        return history
