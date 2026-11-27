import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional
from ml.models.branches.rgb_branch import RGBBranch
from ml.models.branches.frequency_branch import FrequencyBranch
from ml.models.branches.residual_branch import ResidualBranch
from ml.models.fusion.concat_fusion import ConcatFusion
from ml.models.fusion.attention_fusion import AttentionFusion

class MultiDomainModel(nn.Module):
    """
    Multi-domain forensic model for AI image detection.
    Orchestrates spatial, frequency, and residual branches with a fusion head.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        model_config = config.get('model', {})
        branches_config = model_config.get('branches', {})
        fusion_config = model_config.get('fusion', {})
        
        self.branches = nn.ModuleDict()
        
        pretrained = model_config.get('pretrained', True)
        
        # Initialize enabled branches
        if branches_config.get('spatial', True):
            self.branches['spatial'] = RGBBranch(pretrained=pretrained)
        if branches_config.get('frequency', True):
            self.branches['frequency'] = FrequencyBranch(pretrained=pretrained)
        if branches_config.get('residual', True):
            self.branches['residual'] = ResidualBranch(pretrained=pretrained)
            
        num_branches = len(self.branches)
        if num_branches == 0:
            raise ValueError("At least one branch must be enabled.")
            
        input_dim = 1280
        hidden_dim = fusion_config.get('hidden_dim', 512)
        dropout = fusion_config.get('dropout', 0.3)
        num_classes = model_config.get('num_classes', 1)
        
        fusion_type = fusion_config.get('type', 'concat').lower()
        if fusion_type == 'concat':
            self.fusion = ConcatFusion(
                input_dim=input_dim, 
                num_branches=num_branches, 
                hidden_dim=hidden_dim, 
                dropout=dropout,
                num_classes=num_classes
            )
        elif fusion_type == 'attention':
            self.fusion = AttentionFusion(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                num_classes=num_classes
            )
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
            
    def forward(
        self, 
        spatial: Optional[torch.Tensor] = None, 
        frequency: Optional[torch.Tensor] = None, 
        residual: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass running enabled branches and fusion.
        Returns raw logits.
        """
        # Auto-route single positional input if only 1 branch is active
        if len(self.branches) == 1 and spatial is not None and frequency is None and residual is None:
            active_branch_name = list(self.branches.keys())[0]
            if active_branch_name == 'frequency':
                frequency, spatial = spatial, None
            elif active_branch_name == 'residual':
                residual, spatial = spatial, None

        features_list = []
        
        if 'spatial' in self.branches and spatial is not None:
            features_list.append(self.branches['spatial'](spatial))
            
        if 'frequency' in self.branches and frequency is not None:
            features_list.append(self.branches['frequency'](frequency))
            
        if 'residual' in self.branches and residual is not None:
            features_list.append(self.branches['residual'](residual))
            
        if len(features_list) == 0:
            raise ValueError("No input provided for any active branch.")
            
        return self.fusion(features_list)
        
    def predict_proba(
        self, 
        spatial: Optional[torch.Tensor] = None, 
        frequency: Optional[torch.Tensor] = None, 
        residual: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Predict probability of AI generation (Likely AI-Generated).
        """
        logits = self.forward(spatial, frequency, residual)
        return torch.sigmoid(logits)
        
    def get_param_groups(self, head_lr: float, backbone_lr: float) -> List[Dict[str, Any]]:
        """
        Get parameter groups with differential learning rates.
        """
        param_groups = []
        
        # Backbone params
        for branch_name, branch in self.branches.items():
            param_groups.extend(branch.get_param_groups(backbone_lr))
            
        # Fusion/Head params
        param_groups.append({
            'params': self.fusion.parameters(),
            'lr': head_lr
        })
        
        return param_groups
