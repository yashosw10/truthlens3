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
            backbone = getattr(model, 'spatial_branch', None)
            if backbone is None:
                raise ValueError("Model does not have a spatial_branch")
            
            backbone_features = getattr(backbone, 'backbone', None)
            if backbone_features is None:
                raise ValueError("spatial_branch does not have a backbone")
                
            self.target_layer = backbone_features[-1]
            
        self.activations = None
        self.gradients = None
        
        self.forward_hook = self.target_layer.register_forward_hook(self._forward_hook)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._backward_hook)
        
    def _forward_hook(self, module, input, output):
        self.activations = output.detach()
        
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
        
    def generate(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a given input tensor.
        input_tensor: (1, C, H, W)
        """
        self.model.eval()
        self.model.zero_grad()
        
        # We need gradients to flow back to the target layer, so ensure input requires grad
        if not input_tensor.requires_grad:
            input_tensor.requires_grad_(True)
            
        logits = self.model(spatial=input_tensor)
        
        if logits.dim() > 1:
            score = logits[:, 0]
        else:
            score = logits[0]
            
        score.backward()
        
        activations = self.activations
        gradients = self.gradients
        
        # Global average pool of gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Convert to numpy
        cam = cam.squeeze().cpu().numpy()
        
        # Resize to input spatial dimensions
        H, W = input_tensor.shape[2], input_tensor.shape[3]
        cam = cv2.resize(cam, (W, H))
        
        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-7:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam.astype(np.float32)

    def remove_hooks(self):
        """Removes registered hooks."""
        if self.forward_hook:
            self.forward_hook.remove()
        if self.backward_hook:
            self.backward_hook.remove()
