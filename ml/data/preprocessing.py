import cv2
import numpy as np
from pathlib import Path
import torchvision.transforms as transforms
import os

def validate_image(path: str | Path) -> bool:
    """
    Validate image exists, is JPEG, and <= 5MB per NFR-2.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        return False
    # Check size <= 5MB (5 * 1024 * 1024 bytes)
    if p.stat().st_size > 5 * 1024 * 1024:
        return False
    # Check magic bytes for JPEG
    try:
        with open(p, 'rb') as f:
            magic = f.read(3)
            if not magic.startswith(b'\xff\xd8\xff'):
                return False
    except Exception:
        return False
    return True

def preprocess_image(path: str | Path, size: int = 224) -> np.ndarray:
    """
    Read image, resize, BGR to RGB.
    """
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Failed to read image at {path}")
    img = cv2.resize(img, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def get_transforms(split: str, image_size: int = 224) -> transforms.Compose:
    """
    Get torchvision transforms for the given split.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if split == 'train':
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
