"""
Seed utility for reproducibility.
"""
import random
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """
    Set seeds for random, numpy, and torch to ensure deterministic behavior.
    
    Args:
        seed (int): The seed value to use. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
