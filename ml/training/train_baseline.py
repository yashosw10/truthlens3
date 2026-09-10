import argparse
import yaml
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from ml.utils.seed import set_seed
from ml.utils.logger import setup_logger
from ml.data.dataloader import create_dataloaders
from ml.training.trainer import Trainer
from ml.models.baseline.efficientnet import EfficientNetBaseline

def parse_args():
    parser = argparse.ArgumentParser(description="Train TruthLens3 Baseline Model")
    parser.add_argument("--config", type=str, default="ml/configs/baseline.yaml", help="Path to config file")
    parser.add_argument("--data-dir", type=str, required=True, help="Data directory")
    parser.add_argument("--output-dir", type=str, default="models/baseline", help="Output directory for checkpoints")
    parser.add_argument("--model", type=str, choices=["efficientnet", "convnext", "vit"], default="efficientnet", help="Baseline model type")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load config (fallback if missing)
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        config = {
            'seed': 42,
            'training': {
                'epochs': 10,
                'batch_size': 32,
                'head_lr': 1e-4,
                'backbone_lr': 1e-5,
                'early_stopping_patience': 3
            }
        }
    
    # Config overrides based on args
    config['data_dir'] = args.data_dir
    config['output_dir'] = args.output_dir
    config['model_type'] = args.model
    config['mode'] = 'spatial' # Ensure single branch
    
    set_seed(config.get('seed', 42))
    logger = setup_logger("train_baseline", args.output_dir)
    logger.info(f"Starting baseline training with {args.model}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    data_dirs = {'train': str(Path(args.data_dir) / 'train'), 'val': str(Path(args.data_dir) / 'val')}
    dataloaders = create_dataloaders(data_dirs, config)
    
    if args.model == "efficientnet":
        model = EfficientNetBaseline()
    else:
        raise NotImplementedError(f"Model {args.model} not implemented yet.")
        
    model = model.to(device)
    
    head_lr = config['training'].get('head_lr', 1e-4)
    backbone_lr = config['training'].get('backbone_lr', 1e-5)
    
    param_groups = model.get_param_groups(head_lr, backbone_lr)
    optimizer = Adam(param_groups)
    
    epochs = config['training'].get('epochs', 10)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    criterion = nn.BCEWithLogitsLoss()
    
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        device=device,
        logger=logger,
        checkpoint_dir=args.output_dir,
        early_stopping_patience=config['training'].get('early_stopping_patience', 5)
    )
    
    logger.info("Starting training...")
    history = trainer.fit(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        epochs=epochs,
        save_best=True
    )
    
    # Save final model
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    final_path = Path(args.output_dir) / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, final_path)
    logger.info(f"Saved final model to {final_path}")
    logger.info("Training completed.")

if __name__ == '__main__':
    main()
