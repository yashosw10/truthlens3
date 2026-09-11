import torch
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
