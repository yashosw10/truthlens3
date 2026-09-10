import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Union, Dict

from ml.explainability.gradcam import GradCAM
from ml.explainability.visualizer import overlay_heatmap, heatmap_to_base64
from ml.features.spatial import SpatialFeatureExtractor
from ml.data.preprocessing import preprocess_image

class HeatmapGenerator:
    """
    High-level orchestrator for generating Grad-CAM heatmaps.
    """
    def __init__(self, model: nn.Module, image_size: int = 224, device: str = 'cpu'):
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.gradcam = GradCAM(model)
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        
    def generate(self, image_path: Union[str, Path]) -> Dict[str, Union[np.ndarray, str]]:
        """
        Full pipeline to generate heatmap and overlay from an image path.
        """
        image_np = preprocess_image(str(image_path))
        input_tensor = self.spatial_extractor.extract_tensor(image_np)
        input_tensor = input_tensor.unsqueeze(0).to(self.device)
        
        heatmap = self.gradcam.generate(input_tensor)
        overlay = overlay_heatmap(image_np, heatmap)
        base64_str = heatmap_to_base64(overlay)
        
        return {
            'heatmap': heatmap,
            'overlay': overlay,
            'heatmap_base64': base64_str
        }

    def generate_base64(self, image_path: Union[str, Path]) -> str:
        """
        Convenience method to return only the base64 string.
        """
        res = self.generate(image_path)
        return res['heatmap_base64']
        
    def cleanup(self):
        """Removes GradCAM hooks."""
        self.gradcam.remove_hooks()
