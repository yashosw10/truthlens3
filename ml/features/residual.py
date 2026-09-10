"""Noise residual feature extraction module."""

from typing import List
import cv2
import numpy as np
import torch

class ResidualFeatureExtractor:
    """Extracts noise residual features.
    
    Per SDS §4.3:
    I_smooth = GaussianBlur(I, sigma)
    I_residual = I - I_smooth
    """
    
    def __init__(self, image_size: int = 224, sigma: float = 3.0, mean: List[float] = [0.485, 0.456, 0.406], std: List[float] = [0.229, 0.224, 0.225]):
        """Initializes the residual feature extractor.
        
        Args:
            image_size: Target size for height and width.
            sigma: Standard deviation for Gaussian blur.
            mean: Mean values for normalization.
            std: Standard deviation values for normalization.
        """
        self.image_size = image_size
        self.sigma = sigma
        self.ksize = int(6 * sigma + 1) | 1
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """Takes numpy image (H,W,C), resizes, computes I - GaussianBlur(I, sigma),
        normalizes residual to [0,1] range, applies mean/std normalization,
        transposes to (C,H,W).
        
        Args:
            image: Input image (H,W,C) as numpy array.
            
        Returns:
            Extracted features as float32 numpy array.
        """
        # Resize image
        img = cv2.resize(image, (self.image_size, self.image_size))
        img_float = img.astype(np.float32)
        
        # Compute smoothed image
        smoothed = cv2.GaussianBlur(img_float, (self.ksize, self.ksize), self.sigma)
        
        # Compute residual
        residual = img_float - smoothed
        
        # Shift and scale to [0,1]
        min_val = np.min(residual)
        max_val = np.max(residual)
        
        if max_val > min_val:
            residual = (residual - min_val) / (max_val - min_val)
        else:
            residual = np.zeros_like(residual)
            
        # Apply mean/std normalization
        residual = (residual - self.mean) / self.std
        
        # Transpose to (C,H,W)
        residual = np.transpose(residual, (2, 0, 1))
        
        return residual.astype(np.float32)
    
    def extract_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Same as extract but returns a torch.Tensor.
        
        Args:
            image: Input image (H,W,C) as numpy array.
            
        Returns:
            Extracted features as torch.Tensor.
        """
        features = self.extract(image)
        return torch.from_numpy(features)
