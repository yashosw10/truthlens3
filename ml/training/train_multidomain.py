import argparse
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
