"""Frequency domain feature extraction module."""

import cv2
import numpy as np
import torch

class FrequencyFeatureExtractor:
    """Extracts frequency domain features using 2D FFT.
    
    Per SDS §4.3: X(u,v) = 2D FFT of image, then log(1 + |X(u,v)|)
    The spectrum is stacked 3x to match EfficientNet-B0's 3-channel input.
    """
    
    def __init__(self, image_size: int = 224):
        """Initializes the frequency feature extractor.
        
        Args:
            image_size: Target size for height and width.
        """
        self.image_size = image_size
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """Takes numpy image (H,W,C), converts to grayscale,
        applies np.fft.fft2 + fftshift, computes log(1 + |spectrum|),
        normalizes to [0,1], stacks to 3 channels, transposes to (3,H,W).
        
        Args:
            image: Input image (H,W,C) as numpy array.
            
        Returns:
            Extracted features as float32 numpy array.
        """
        # Resize image
        img = cv2.resize(image, (self.image_size, self.image_size))
        
        # Convert to grayscale
        if len(img.shape) == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
            
        # Compute 2D FFT
        fft = np.fft.fft2(gray)
        fshift = np.fft.fftshift(fft)
        
        # Log magnitude spectrum
        magnitude_spectrum = np.log1p(np.abs(fshift))
        
        # Normalize to [0, 1]
        max_val = np.max(magnitude_spectrum)
        if max_val > 0:
            magnitude_spectrum = magnitude_spectrum / max_val
            
        # Stack to 3 channels (3, H, W)
        stacked = np.stack([magnitude_spectrum] * 3, axis=0)
        
        return stacked.astype(np.float32)
    
    def extract_tensor(self, image: np.ndarray) -> torch.Tensor:
        """Same as extract but returns a torch.Tensor.
        
        Args:
            image: Input image (H,W,C) as numpy array.
            
        Returns:
            Extracted features as torch.Tensor.
        """
        features = self.extract(image)
        return torch.from_numpy(features)
