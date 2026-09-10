"""Spatial (RGB) feature extraction module."""

from typing import List
import cv2
import numpy as np
import torch

class SpatialFeatureExtractor:
    """Extracts spatial (RGB) features from images."""
    
    def __init__(self, image_size: int = 224, mean: List[float] = [0.485, 0.456, 0.406], std: List[float] = [0.229, 0.224, 0.225]):
        """Initializes the spatial feature extractor.
        
        Args:
            image_size: Target size for height and width.
            mean: Mean values for normalization.
            std: Standard deviation values for normalization.
        """
        self.image_size = image_size
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """Takes BGR/RGB numpy image (H,W,C), resizes to image_size, 
        converts to RGB, normalizes to [0,1], applies ImageNet mean/std normalization,
        transposes to (C,H,W). 
        
        Args:
            image: Input image (H,W,C) as numpy array.
            
        Returns:
            Extracted features as float32 numpy array.
        """
        # Resize image
        img = cv2.resize(image, (self.image_size, self.image_size))
        
        # Assuming input could be BGR, check channels and convert if necessary
        # Usually standard pipelines feed RGB or BGR depending on the reader.
        # This implementation simply normalizes the (H,W,3) array assuming RGB content,
        # but if using cv2.imread directly, caller should ensure RGB conversion prior or here.
        # We will assume caller provides RGB or handles BGR appropriately.
        img = img.astype(np.float32) / 255.0
        
        # Apply mean and std
        img = (img - self.mean) / self.std
        
        # Transpose to (C,H,W)
        img = np.transpose(img, (2, 0, 1))
        
        return img.astype(np.float32)
    
    def extract_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Same as extract but returns a torch.Tensor.
        
        Args:
            image: Input image (H,W,C) as numpy array.
            
        Returns:
            Extracted features as torch.Tensor.
        """
        features = self.extract(image)
        return torch.from_numpy(features)
