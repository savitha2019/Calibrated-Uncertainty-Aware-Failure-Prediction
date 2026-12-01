"""Tests for calibration utilities."""

import pytest
import numpy as np
import torch
import torch.nn.functional as F

from cufp.models.calibration import TrafficQuantileRecalibrator, UAVTemperatureScaler

def test_traffic_recalibrator():
    # Constructor guard
    with pytest.raises(ValueError):
        TrafficQuantileRecalibrator("test")
        
    recal = TrafficQuantileRecalibrator("val")
    
    # Synthetically underconfident predictor (intervals too wide)
    np.random.seed(42)
    y = np.random.randn(1000)
    
    true_q = np.array([-1.28, -0.67, 0.0, 0.67, 1.28])
    # Model predicts wide quantiles
    pred_q = np.zeros((1000, 5))
    pred_q[:] = true_q * 1.5 # Expand by 50%
    
    # Empirical coverage before
    cov_before = [np.mean(y <= pred_q[:, j]) for j in range(5)]
    
    recal.fit(pred_q, y)
    pred_q_after = recal.apply(pred_q)
    
    # Isotonic mapping should be monotone
    assert np.all(np.diff(recal.ir.predict([0.1, 0.25, 0.5, 0.75, 0.9])) >= 0)
    
    # Empirical coverage after should be closer to nominal
    cov_after = [np.mean(y <= pred_q_after[:, j]) for j in range(5)]
    nominal = [0.1, 0.25, 0.5, 0.75, 0.9]
    
    for i in range(5):
        # Error after should be smaller
        err_before = abs(cov_before[i] - nominal[i])
        err_after = abs(cov_after[i] - nominal[i])
        assert err_after < err_before or err_after < 0.05
        
    # The new intervals should be narrower
    width_before = pred_q[:, 4] - pred_q[:, 0]
    width_after = pred_q_after[:, 4] - pred_q_after[:, 0]
    assert np.mean(width_after) < np.mean(width_before)

def test_uav_temperature_scaler():
    # Constructor guard
    with pytest.raises(ValueError):
        UAVTemperatureScaler("test")
        
    scaler = UAVTemperatureScaler("val")
    
    torch.manual_seed(42)
    
    # Synthetic miscalibrated logits (overconfident)
    logits = torch.randn(1000) * 3.0 # High variance = overconfident
    probs = torch.sigmoid(logits)
    
    # Generate labels assuming a flatter true probability
    true_probs = torch.sigmoid(logits / 3.0)
    y = (torch.rand(1000) < true_probs).float()
    
    nll_before = F.binary_cross_entropy_with_logits(logits, y).item()
    
    scaler.fit(logits, y, max_iter=20)
    
    nll_after = F.binary_cross_entropy_with_logits(scaler(logits), y).item()
    
    # Temperature scaling should reduce NLL
    assert nll_after < nll_before
    # Temperature should be > 1 to soften the overconfident logits
    assert scaler.temperature.item() > 1.0
