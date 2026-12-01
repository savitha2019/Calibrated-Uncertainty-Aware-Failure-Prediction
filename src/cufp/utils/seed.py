"""Seed utilities for reproducibility."""

import random
import numpy as np
import torch
from loguru import logger

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
        
    torch.use_deterministic_algorithms(True, warn_only=True)
    logger.info(f"Random seed set to {seed}.")

def worker_init_fn(worker_id: int) -> None:
    """Worker initialization function for PyTorch DataLoaders."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
