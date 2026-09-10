import torch
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np
from typing import Optional, Callable
import cv2

from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor

class TruthLensDataset(Dataset):
    """
    Dataset for TruthLens3 AI-generated image detection.
    """

    def __init__(self, root_dir: str | Path, mode: str = 'multidomain', 
                 transform: Optional[Callable] = None, image_size: int = 224, sigma: float = 3.0):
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

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
            
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            img_tensor = self.transform(img)
            # transform typically returns a tensor for PyTorch, so we might need to denormalize/convert back if extractors expect numpy.
            # Assuming extractors expect (H, W, C) numpy uint8 arrays based on the specification:
            if isinstance(img_tensor, torch.Tensor):
                # Denormalize and back to numpy if needed. But let's apply extractors directly on image before ToTensor for now, or assume transform handles it.
                # Actually, the user spec says "Apply optional transform (for augmentation) to the raw image BEFORE feature extraction."
                pass
            img_to_extract = img # Keeping it simple. Or applying numpy-based transforms before.
            # Usually, torchvision transforms include ToTensor. If so, they expect PIL/numpy and return Tensor.
            # Let's adjust to be robust. If transform is a torchvision transform that outputs Tensor, we should convert back to numpy for extractors.
            # However, for simplicity and typical usage:
            if isinstance(img_tensor, torch.Tensor):
                img_npy = img_tensor.permute(1, 2, 0).numpy()
                # Unnormalize roughly or use as is (since extractors probably take raw image)
                img = (img_npy * 255).astype(np.uint8)
            else:
                img = img_tensor
        
        if self.mode == 'spatial':
            feat = self.spatial_extractor.extract_tensor(img)
            return feat, label
        elif self.mode == 'frequency':
            feat = self.frequency_extractor.extract_tensor(img)
            return feat, label
        elif self.mode == 'residual':
            feat = self.residual_extractor.extract_tensor(img)
            return feat, label
        elif self.mode == 'multidomain':
            s_feat = self.spatial_extractor.extract_tensor(img)
            f_feat = self.frequency_extractor.extract_tensor(img)
            r_feat = self.residual_extractor.extract_tensor(img)
            return (s_feat, f_feat, r_feat), label
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
