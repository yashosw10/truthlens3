import torch
import torch.nn as nn
from typing import List

class ConcatFusion(nn.Module):
    """
    Concatenation fusion strategy for multi-domain features.
    """
    def __init__(self, input_dim: int = 1280, num_branches: int = 3, hidden_dim: int = 512, dropout: float = 0.3, num_classes: int = 1):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(input_dim * num_branches, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuses branch features via concatenation.
        Args:
            features_list: List of feature tensors (batch, 1280) from branches
        Returns:
            logits: Output classification logits
        """
        concatenated = torch.cat(features_list, dim=1)
        return self.fusion(concatenated)
