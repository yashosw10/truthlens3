import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

class AttentionFusion(nn.Module):
    """
    Attention-based fusion strategy for multi-domain features.
    Learns a weighted sum of the features from different branches.
    """
    def __init__(self, input_dim: int = 1280, hidden_dim: int = 512, dropout: float = 0.3, num_classes: int = 1):
        super().__init__()
        self.attention = nn.Linear(input_dim, 1)
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def get_attention_weights(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Computes attention weights for interpretability.
        Args:
            features_list: List of tensors of shape (batch, input_dim)
        Returns:
            weights: Attention weights of shape (batch, num_branches, 1)
        """
        # Stack features: (batch, num_branches, input_dim)
        stacked_features = torch.stack(features_list, dim=1)
        
        # Compute scores: (batch, num_branches, 1)
        scores = self.attention(stacked_features)
        
        # Compute weights: (batch, num_branches, 1)
        weights = F.softmax(scores, dim=1)
        return weights
        
    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuses branch features via learned attention.
        """
        # (batch, num_branches, input_dim)
        stacked_features = torch.stack(features_list, dim=1)
        weights = self.get_attention_weights(features_list)
        
        # Weighted sum: (batch, input_dim)
        fused_features = torch.sum(weights * stacked_features, dim=1)
        
        return self.classifier(fused_features)
