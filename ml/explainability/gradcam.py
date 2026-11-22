import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) for spatial branch.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        self.target_layer = target_layer
        
        if self.target_layer is None:
            # Auto-detect the last conv layer of the spatial branch's EfficientNet backbone
            if hasattr(model, 'branches') and 'spatial' in model.branches:
                spatial_branch = model.branches['spatial']
            else:
                raise ValueError("Model does not have a spatial branch")
            
            if hasattr(spatial_branch, 'features'):
                self.target_layer = spatial_branch.features[-1]
            else:
                raise ValueError("spatial branch does not have 'features'")
            
        self.activations = None
        self.gradients = None
        
        self.forward_hook = self.target_layer.register_forward_hook(self._forward_hook)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._backward_hook)
        
    def _forward_hook(self, module, input, output):
        self.activations = output.detach()
        
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def generate(self, spatial_tensor: torch.Tensor, frequency_tensor: torch.Tensor = None, residual_tensor: torch.Tensor = None) -> np.ndarray:
        """
        Generate heatmap for the given inputs.
        """
        self.model.eval()
        self.model.zero_grad()
        
        # Forward pass
        kwargs = {'spatial': spatial_tensor}
        if frequency_tensor is not None:
            kwargs['frequency'] = frequency_tensor
        if residual_tensor is not None:
            kwargs['residual'] = residual_tensor
            
        logits = self.model(**kwargs)
        
        # Backward pass for the specific class (in binary, we just do backward on the logit)
        score = logits.squeeze()
        score.backward(retain_graph=True)
        
        # Compute weights
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight the channels
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average over channels
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        
        # ReLU to keep only features that have a positive influence
        heatmap = F.relu(heatmap)
        
        # Normalize
        heatmap = heatmap.cpu().numpy()
        heatmap = heatmap - np.min(heatmap)
        if np.max(heatmap) != 0:
            heatmap = heatmap / np.max(heatmap)
            
        return heatmap

    def __del__(self):
        if hasattr(self, 'forward_hook'):
            self.forward_hook.remove()
        if hasattr(self, 'backward_hook'):
            self.backward_hook.remove()
