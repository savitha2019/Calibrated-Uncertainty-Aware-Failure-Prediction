"""Test the basic project scaffold."""

import torch
import cufp
from cufp.utils.device import get_device
from cufp.utils.seed import set_seed

def test_device_is_returned():
    """Test that a valid PyTorch device is returned."""
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in ["mps", "cpu"]

def test_seed_runs():
    """Test that seeding runs without errors."""
    set_seed(0)
    assert True
