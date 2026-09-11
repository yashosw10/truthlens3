import torch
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
