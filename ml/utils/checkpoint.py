"""
Model checkpoint utility.
"""
import torch
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, metrics: Dict[str, Any], path: str) -> None:
    """
    Save model and optimizer state dictionaries, epoch, and metrics to a file.
    
    Args:
        model (torch.nn.Module): The model to save.
        optimizer (torch.optim.Optimizer): The optimizer to save.
        epoch (int): Current epoch number.
        metrics (Dict[str, Any]): Dictionary of metrics to save.
        path (str): File path to save the checkpoint.
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'metrics': metrics
    }
    
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(checkpoint, save_path)

def load_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, device: str = 'cpu') -> Tuple[int, Dict[str, Any]]:
    """
    Load a checkpoint, apply state dicts, and return epoch and metrics.
    
    Args:
        path (str): File path to the checkpoint.
        model (torch.nn.Module): The model to load the state dict into.
        optimizer (Optional[torch.optim.Optimizer]): The optimizer to load the state dict into. Defaults to None.
        device (str): Device to map the tensors to. Defaults to 'cpu'.
        
    Returns:
        Tuple[int, Dict[str, Any]]: The loaded epoch and metrics dictionary.
    """
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
    epoch = checkpoint.get('epoch', 0)
    metrics = checkpoint.get('metrics', {})
    
    return epoch, metrics
