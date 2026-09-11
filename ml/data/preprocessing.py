import cv2
import numpy as np
import random

class TruthLensTransform:
    def __init__(self, split: str, config: dict = None):
        self.split = split
        self.config = config or {}

    def __call__(self, img):
        if self.split == 'train':
            if random.random() > 0.5:
                img = cv2.flip(img, 1)
                
            cutout_cfg = self.config.get('augmentation', {}).get('cutout', {})
            if cutout_cfg.get('enabled', False) and random.random() < cutout_cfg.get('probability', 0.35):
                h, w = img.shape[:2]
                mask_size = int(h * 0.2)
                x = random.randint(0, w - mask_size)
                y = random.randint(0, h - mask_size)
                img[y:y+mask_size, x:x+mask_size] = 0
                
        return img

def get_transforms(split: str, config: dict = None):
    return TruthLensTransform(split, config)
