import yaml
import torch
from pathlib import Path
from typing import Union, List, Dict

from ml.models.multidomain_model import MultiDomainModel
from ml.features.spatial import SpatialFeatureExtractor
from ml.features.frequency import FrequencyFeatureExtractor
from ml.features.residual import ResidualFeatureExtractor
from ml.explainability.heatmap_generator import HeatmapGenerator
from ml.evaluation.metrics import classify_three_tier
from ml.data.preprocessing import validate_image, preprocess_image
from ml.utils.checkpoint import load_checkpoint

class TruthLensPredictor:
    """
    Main inference API for the TruthLens3 backend.
    """
    def __init__(self, model_path: Union[str, Path], config_path: Union[str, Path], thresholds: dict = None, device: str = 'cpu'):
        self.device = device
        self.thresholds = thresholds if thresholds is not None else {'threshold_low': 0.3, 'threshold_high': 0.7}
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        self.model = MultiDomainModel(config)
        load_checkpoint(model_path, self.model, device=self.device)
        self.model.to(self.device)
        self.model.eval()
        
        image_size = config.get('image_size', 224)
        
        self.spatial_extractor = SpatialFeatureExtractor(image_size=image_size)
        self.frequency_extractor = FrequencyFeatureExtractor(image_size=image_size)
        self.residual_extractor = ResidualFeatureExtractor(image_size=image_size)
        
        self.heatmap_generator = HeatmapGenerator(self.model, image_size=image_size, device=self.device)
        
    def update_thresholds(self, thresholds: dict):
        """Allows runtime threshold updates after calibration."""
        self.thresholds.update(thresholds)
        
    def predict(self, image_path: Union[str, Path]) -> dict:
        """
        Full prediction pipeline for a single image.
        """
        if not validate_image(str(image_path)):
            raise ValueError(f"Invalid image: {image_path}")
            
        image_np = preprocess_image(str(image_path))
        
        spatial_tensor = self.spatial_extractor.extract_tensor(image_np).unsqueeze(0).to(self.device)
        freq_tensor = self.frequency_extractor.extract_tensor(image_np).unsqueeze(0).to(self.device)
        res_tensor = self.residual_extractor.extract_tensor(image_np).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            prob = self.model.predict_proba(spatial=spatial_tensor, frequency=freq_tensor, residual=res_tensor)
            prob_val = prob.item()
            
        verdict = classify_three_tier(prob.cpu().numpy(), self.thresholds)[0]
        
        if prob_val < self.thresholds['threshold_low']:
            confidence = self.thresholds['threshold_low'] - prob_val
        elif prob_val > self.thresholds['threshold_high']:
            confidence = prob_val - self.thresholds['threshold_high']
        else:
            confidence = min(prob_val - self.thresholds['threshold_low'], self.thresholds['threshold_high'] - prob_val)
            
        # Generate Grad-CAM heatmap (this handles grad internally)
        heatmap_base64 = self.heatmap_generator.generate_base64(image_path)
        
        return {
            'probability': prob_val,
            'verdict': verdict,
            'confidence': confidence,
            'features': {
                'spatial_analyzed': True,
                'frequency_analyzed': True,
                'residual_analyzed': True,
            },
            'heatmap_base64': heatmap_base64,
            'thresholds': self.thresholds.copy(),
        }

    def predict_batch(self, image_paths: List[Union[str, Path]]) -> List[dict]:
        """Runs predict on multiple images."""
        return [self.predict(p) for p in image_paths]
