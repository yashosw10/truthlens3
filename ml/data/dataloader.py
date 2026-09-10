import torch
from torch.utils.data import DataLoader
from pathlib import Path
from ml.data.dataset import TruthLensDataset
from ml.data.preprocessing import get_transforms

def create_single_dataloader(data_dir: str | Path, config: dict, split: str = 'train') -> DataLoader:
    """
    Create a single DataLoader for a given split.
    """
    is_train = split == 'train'
    transform = get_transforms(split=split, image_size=config.get('image_size', 224))
    
    dataset = TruthLensDataset(
        root_dir=data_dir,
        mode=config.get('mode', 'multidomain'),
        transform=transform,
        image_size=config.get('image_size', 224),
        sigma=config.get('sigma', 3.0)
    )
    
    generator = torch.Generator()
    generator.manual_seed(config.get('seed', 42))
    
    loader = DataLoader(
        dataset,
        batch_size=config.get('batch_size', 32),
        shuffle=is_train,
        drop_last=is_train,
        num_workers=config.get('num_workers', 4),
        pin_memory=config.get('pin_memory', True),
        generator=generator
    )
    return loader

def create_dataloaders(data_dirs: dict, config: dict) -> dict:
    """
    Create dataloaders for multiple splits.
    Takes data_dirs dict e.g. {'train': path, 'val': path, 'test': path}
    """
    loaders = {}
    for split, path in data_dirs.items():
        loaders[split] = create_single_dataloader(path, config, split)
    return loaders
