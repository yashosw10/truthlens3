import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from typing import List, Dict, Any

class ConvNeXtBaseline(nn.Module):
    """
    ConvNeXt-Tiny baseline model for TruthLens3.
    """
    def __init__(self, num_classes: int = 1, pretrained: bool = True):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.model = convnext_tiny(weights=weights)
        
        in_features = self.model.classifier[2].in_features  # 768
        self.model.classifier[2] = nn.Linear(in_features, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_param_groups(self, head_lr: float, backbone_lr: float) -> List[Dict[str, Any]]:
        return [
            {'params': self.model.features.parameters(), 'lr': backbone_lr},
            {'params': self.model.classifier.parameters(), 'lr': head_lr}
        ]
