import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from cufp.data.splits import make_traffic_splits, make_uav_splits
from cufp.data.datasets import TrafficWindowDataset, UAVWindowDataset, get_traffic_loader
from cufp.utils.io import save_npz, save_yaml

def test_traffic_splits_disjoint_exhaustive():
    total = 1000
    splits = make_traffic_splits(total)
    
    train = splits["train"]
    val = splits["val"]
    test = splits["test"]
    
    assert train[1] == val[0]
    assert val[1] == test[0]
    assert train[0] == 0
    assert test[1] == total

def test_alfa_val_test_flights_not_in_train(tmp_path):
    manifest = []
    for i in range(47):
        manifest.append({
            "flight_id": f"f_{i}",
            "flight_start_t": f"2023-01-01 10:00:{i:02d}",
            "fault_type": "nominal" if i % 2 == 0 else "type_1"
        })
        
    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
        
    splits = make_uav_splits(manifest_path)
    
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    
    assert len(train_set.intersection(val_set)) == 0
    assert len(train_set.intersection(test_set)) == 0
    assert len(val_set.intersection(test_set)) == 0
    
    assert len(train_set) == 37
    assert len(val_set) == 5
    assert len(test_set) == 5

def test_alfa_stratification_warning(tmp_path):
    manifest = []
    for i in range(47):
        ftype = "type_rare" if i == 0 else "nominal"
        manifest.append({
            "flight_id": f"f_{i}",
            "flight_start_t": f"2023-01-01 10:00:{i:02d}",
            "fault_type": ftype
        })
    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
        
    with pytest.warns(UserWarning, match="type_rare"):
        make_uav_splits(manifest_path)

def test_holdout_guard():
    with pytest.raises(ValueError, match="Holdout guard"):
        TrafficWindowDataset("pems-bay", "train")
    
    with pytest.raises(ValueError, match="Holdout guard"):
        TrafficWindowDataset("pems-bay", "val")

def test_traffic_dataloader_yields_correct_shapes(tmp_path):
    # Mock data
    ds_dir = tmp_path / "metr-la"
    ds_dir.mkdir()
    
    x = np.ones((5, 12, 207, 1), dtype=np.float32)
    y = np.ones((5, 12, 207), dtype=np.float32)
    y_mask = np.ones((5, 12, 207), dtype=bool)
    
    save_npz({"x": x, "y": y, "y_mask": y_mask}, ds_dir / "train.npz")
    
    config_path = tmp_path / "traffic.yaml"
    save_yaml({"batch_size": 2}, config_path)
    
    loader = get_traffic_loader("metr-la", "train", str(config_path), data_dir=str(tmp_path))
    
    batch = next(iter(loader))
    assert len(batch) == 3
    bx, by, bmask = batch
    
    assert bx.shape == (2, 12, 207, 1)
    assert by.shape == (2, 12, 207)
    assert bmask.shape == (2, 12, 207)
    
    assert bx.dtype == torch.float32
    assert by.dtype == torch.float32
    assert bmask.dtype == torch.bool
