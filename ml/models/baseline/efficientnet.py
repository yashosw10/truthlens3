import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from typing import List, Dict, Any

class EfficientNetBaseline(nn.Module):
    """
    EfficientNet-B0 baseline model for TruthLens3.
    """
    def __init__(self, num_classes: int = 1, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b0(weights=weights)
        
        # Replace the final classifier
        in_features = self.model.classifier[1].in_features  # 1280
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor (batch, 3, H, W)
        Returns:
            logits: Output raw logits
        """
        return self.model(x)

    def get_param_groups(self, head_lr: float, backbone_lr: float) -> List[Dict[str, Any]]:
        """
        Get parameter groups with differential learning rates.
        """
        return [
            {'params': self.model.features.parameters(), 'lr': backbone_lr},
            {'params': self.model.classifier.parameters(), 'lr': head_lr}
        ]
