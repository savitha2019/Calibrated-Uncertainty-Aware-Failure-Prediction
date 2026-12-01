"""Input/output utilities for various file formats."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

def save_json(data: dict, filepath: str | Path) -> None:
    """Save dictionary to JSON."""
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)

def load_json(filepath: str | Path) -> dict:
    """Load dictionary from JSON."""
    with open(filepath, "r") as f:
        return json.load(f)

def save_yaml(data: dict, filepath: str | Path) -> None:
    """Save dictionary to YAML."""
    with open(filepath, "w") as f:
        yaml.safe_dump(data, f)

def load_yaml(filepath: str | Path) -> dict:
    """Load dictionary from YAML."""
    with open(filepath, "r") as f:
        config = yaml.safe_load(f)
        
    if config and "tuned" in config:
        tuned = config["tuned"]
        if "lr" in tuned: config["lr"] = tuned["lr"]
        if "weight_decay" in tuned: config["weight_decay"] = tuned["weight_decay"]
        
        if "hidden" in tuned:
            if "lstm" in config: config["lstm"]["hidden"] = tuned["hidden"]
        if "dropout" in tuned:
            config["dropout"] = tuned["dropout"]
            
    return config

def save_npz(data_dict: dict[str, np.ndarray], filepath: str | Path) -> None:
    """Save numpy arrays to NPZ."""
    np.savez(filepath, **data_dict)

def load_npz(filepath: str | Path) -> dict[str, np.ndarray]:
    """Load numpy arrays from NPZ."""
    with np.load(filepath) as data:
        return {key: data[key] for key in data.files}

def save_checkpoint(state: dict[str, Any], filepath: str | Path) -> None:
    """Save PyTorch checkpoint."""
    torch.save(state, filepath)

def load_checkpoint(filepath: str | Path, map_location: Any = None) -> dict[str, Any]:
    """Load PyTorch checkpoint."""
    return torch.load(filepath, map_location=map_location)
