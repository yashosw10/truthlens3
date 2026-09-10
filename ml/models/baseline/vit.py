import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from typing import List, Dict, Any

class ViTBaseline(nn.Module):
    """
    ViT-B/16 baseline model for TruthLens3.
    """
    def __init__(self, num_classes: int = 1, pretrained: bool = True):
        super().__init__()
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        self.model = vit_b_16(weights=weights)
        
        in_features = self.model.heads.head.in_features  # 768
        self.model.heads.head = nn.Linear(in_features, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_param_groups(self, head_lr: float, backbone_lr: float) -> List[Dict[str, Any]]:
        return [
            {'params': [p for n, p in self.model.named_parameters() if not n.startswith('heads')], 'lr': backbone_lr},
            {'params': self.model.heads.parameters(), 'lr': head_lr}
        ]
