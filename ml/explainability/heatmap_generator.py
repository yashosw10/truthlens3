import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Union, Dict

from ml.explainability.gradcam import GradCAM
from ml.explainability.visualizer import overlay_heatmap, heatmap_to_base64
from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor
import cv2

class HeatmapGenerator:
    """
    High-level orchestrator for generating Grad-CAM heatmaps.
    """
    def __init__(self, model: nn.Module, image_size: int = 224, device: str = 'cpu'):
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.gradcam = GradCAM(model)
        self.image_size = image_size
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size)
        
    def _load_and_preprocess(self, image_path: str):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Invalid image or cannot read: {image_path}")
        img = cv2.resize(img, (self.image_size, self.image_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
        
    def generate(self, image_path: Union[str, Path]) -> Dict[str, Union[np.ndarray, str]]:
        """
        Full pipeline to generate heatmap and overlay from an image path.
        """
        image_np = self._load_and_preprocess(str(image_path))
        
        spatial_tensor = self.spatial_extractor.extract_tensor(image_np).unsqueeze(0).to(self.device)
        frequency_tensor = self.frequency_extractor.extract_tensor(image_np).unsqueeze(0).to(self.device)
        residual_tensor = self.residual_extractor.extract_tensor(image_np).unsqueeze(0).to(self.device)
        
        raw_heatmap = self.gradcam.generate(
            spatial_tensor=spatial_tensor,
            frequency_tensor=frequency_tensor,
            residual_tensor=residual_tensor
        )
        
        original_img = cv2.imread(str(image_path))
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        overlay = overlay_heatmap(original_img, raw_heatmap)
        base64_heatmap = heatmap_to_base64(overlay)
        
        return {
            'raw_heatmap': raw_heatmap,
            'overlay_image': overlay,
            'base64': base64_heatmap
        }
