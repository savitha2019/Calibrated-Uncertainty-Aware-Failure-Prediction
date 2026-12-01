"""Device management utilities for PyTorch on MPS/CPU."""

import torch
from loguru import logger

def get_device() -> torch.device:
    """Get the appropriate device (MPS if available, else CPU)."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS (Apple Silicon) device.")
    else:
        device = torch.device("cpu")
        logger.info("MPS not available. Falling back to CPU device.")
    return device

def empty_cache() -> None:
    """Empty the MPS cache if using MPS."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        logger.debug("MPS cache emptied.")
