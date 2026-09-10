import cv2
import numpy as np
import torchvision.transforms as transforms
from typing import Callable

def get_train_augmentations(image_size: int = 224) -> transforms.Compose:
    """
    Get standard training augmentations.
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

def jpeg_compress(image: np.ndarray, quality: int = 30) -> np.ndarray:
    """
    Compress image via JPEG buffer and decompress.
    """
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', img_bgr, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return cv2.cvtColor(decimg, cv2.COLOR_BGR2RGB)

def downscale(image: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """
    Downscale and upscale image.
    """
    h, w = image.shape[:2]
    new_h, new_w = int(h * factor), int(w * factor)
    down = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
    return up

def add_gaussian_noise(image: np.ndarray, std: float = 10.0) -> np.ndarray:
    """
    Add Gaussian noise to the image.
    """
    noise = np.random.normal(0, std, image.shape).astype(np.float32)
    noisy_image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy_image

def get_robustness_augmentations() -> list[Callable]:
    """
    Get list of robustness augmentations mimicking social media degradation.
    """
    return [
        lambda img: jpeg_compress(img, quality=30),
        lambda img: downscale(img, factor=0.5),
        lambda img: add_gaussian_noise(img, std=10.0)
    ]
