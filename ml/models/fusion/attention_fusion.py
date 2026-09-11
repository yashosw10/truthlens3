import torch
import torch.nn as nn
from typing import List

class AttentionFusion(nn.Module):
    def __init__(self, input_dim: int = 1280, hidden_dim: int = 512, dropout: float = 0.3, num_classes: int = 1):
        super().__init__()
        self.in_features = input_dim
        
        # LayerNorm -> Linear -> GELU -> Dropout -> Linear -> Softmax (for scoring branches)
        self.attention = nn.Sequential(
            nn.LayerNorm(self.in_features),
            nn.Linear(self.in_features, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        self.softmax = nn.Softmax(dim=1)
        
        # Final classifier head on top of the fused features
        self.classifier = nn.Sequential(
            nn.Linear(self.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        # Stack features: [B, num_branches, in_features]
        stacked = torch.stack(features_list, dim=1)
        
        # Compute scores: [B, num_branches, 1]
        scores = self.attention(stacked)
        weights = self.softmax(scores)
        
        # Weighted sum: [B, in_features]
        fused = torch.sum(stacked * weights, dim=1)
        
        # Pass to classifier: [B, num_classes]
        logits = self.classifier(fused)
        return logits
