import cv2
import numpy as np
import base64
from pathlib import Path
from typing import Union

def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """
    Overlays heatmap on original RGB image.
    image: (H,W,C) uint8 RGB
    heatmap: (H,W) float [0,1]
    """
    H, W = image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (W, H))
    
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(heatmap_color, alpha, image, 1 - alpha, 0)
    return overlay

def create_side_by_side(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Creates a side-by-side comparison: original | heatmap overlay.
    """
    overlay = overlay_heatmap(image, heatmap, alpha)
    return np.concatenate((image, overlay), axis=1)

def save_visualization(image: np.ndarray, heatmap: np.ndarray, output_path: Union[str, Path], alpha: float = 0.4):
    """
    Saves overlay as PNG.
    """
    overlay = overlay_heatmap(image, heatmap, alpha)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), overlay_bgr)

def heatmap_to_base64(heatmap_image: np.ndarray) -> str:
    """
    Encodes RGB image to base64 PNG string.
    """
    heatmap_bgr = cv2.cvtColor(heatmap_image, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.png', heatmap_bgr)
    return base64.b64encode(buffer).decode('utf-8')
