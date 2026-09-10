import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from typing import List, Dict, Any

class RGBBranch(nn.Module):
    """
    Spatial (RGB) feature extraction branch based on EfficientNet-B0.
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        base_model = efficientnet_b0(weights=weights)
        
        # Keep features and adaptive pooling, remove classifier
        self.features = base_model.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor (batch, 3, H, W)
        Returns:
            features: Feature vector of shape (batch, 1280)
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def get_param_groups(self, lr: float) -> List[Dict[str, Any]]:
        return [{'params': self.parameters(), 'lr': lr}]
