"""Tests for loss functions and model components on PyTorch MPS."""

import pytest
import torch
import torch.nn.functional as F

from cufp.models.losses import (
    pinball_loss, 
    bce_failure_loss, 
    calibration_regularizer, 
    uav_calibration_reg,
    total_loss_traffic,
    total_loss_uav
)

def test_pinball_is_l1():
    """Assert pinball at tau=0.5 exactly matches 0.5 * L1Loss on unmasked data."""
    # (B, horizon, nodes, Q) -> (2, 12, 10, 1)
    torch.manual_seed(42)
    pred_q = torch.randn(2, 12, 10, 1, dtype=torch.float32)
    y = torch.randn(2, 12, 10, dtype=torch.float32)
    mask = torch.ones_like(y, dtype=torch.bool)
    
    loss_pinball = pinball_loss(pred_q, y, [0.5], mask)
    loss_l1 = F.l1_loss(pred_q.squeeze(-1), y)
    
    assert torch.allclose(loss_pinball, 0.5 * loss_l1)

def test_calibration_regularizer_values():
    """Coverage regularizer is 0 for perfectly calibrated and > 0 for miscalibrated."""
    torch.manual_seed(42)
    quantiles = [0.1, 0.5, 0.9]
    B, H, N, Q = 1, 10, 10, 3
    
    y = torch.linspace(0, 1, B * H * N).view(B, H, N).float()
    mask = torch.ones_like(y, dtype=torch.bool)
    
    # Perfect calibration synthetic case:
    # We want y <= pred_q to be True exactly tau% of the time.
    # Since y is uniformly distributed in [0, 1], we can set pred_q = tau.
    pred_q_perfect = torch.ones(B, H, N, Q).float()
    for i, q in enumerate(quantiles):
        pred_q_perfect[..., i] = q
        
    loss_perfect = calibration_regularizer(pred_q_perfect, y, quantiles, mask)
    
    # Miscalibrated case: pred_q is completely wrong
    pred_q_wrong = torch.zeros(B, H, N, Q).float()
    loss_wrong = calibration_regularizer(pred_q_wrong, y, quantiles, mask)
    
    assert loss_perfect.item() < 0.05, f"Perfect loss too high: {loss_perfect.item()}"
    assert loss_wrong.item() > 0.1, f"Wrong loss too low: {loss_wrong.item()}"

def test_mps_gradient_flow():
    """Check gradients flow (loss.backward()) on MPS without float64 errors."""
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    
    # Traffic
    pred_q = torch.randn(2, 12, 10, 5, dtype=torch.float32, device=device, requires_grad=True)
    y = torch.randn(2, 12, 10, dtype=torch.float32, device=device)
    mask = torch.ones_like(y, dtype=torch.bool, device=device)
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    
    loss = total_loss_traffic(pred_q, y, mask, quantiles, weight_pinball=1.0, weight_calib=0.2)
    loss.backward()
    
    assert pred_q.grad is not None
    assert not torch.isnan(pred_q.grad).any()
    
    # UAV
    logits = torch.randn(10, dtype=torch.float32, device=device, requires_grad=True)
    y_fail = torch.randint(0, 2, (10,), dtype=torch.float32, device=device)
    mask = torch.ones(10, dtype=torch.bool, device=device)
    
    loss_uav = total_loss_uav(logits, y_fail, mask, pos_weight=2.0, weight_bce=1.0, weight_calib=0.2)
    loss_uav.backward()
    
    assert logits.grad is not None
    assert not torch.isnan(logits.grad).any()

from cufp.models.gat_lstm import GATLSTMQuantile

def test_gat_lstm_forward():
    model = GATLSTMQuantile(
        in_channels=1, gat_hidden=16, gat_heads=2, 
        lstm_hidden=32, lstm_layers=1, 
        out_steps=12, quantiles=5
    )
    
    B, T, N, E = 2, 12, 10, 15
    x = torch.randn(B, T, N, 1)
    edge_index = torch.randint(0, N, (2, E))
    edge_weight = torch.rand(E)
    
    pred_q, attn = model(x, edge_index, edge_weight, return_attention=True)
    
    # Check output shape
    assert pred_q.shape == (B, 12, N, 5)
    
    # Check attention weights shape
    assert isinstance(attn, tuple)
    assert len(attn) == 2
    
    # Check monotonicity
    from cufp.data.targets import check_quantile_monotonicity
    assert check_quantile_monotonicity(pred_q.detach().numpy())

def test_mps_gat_lstm_memory_and_backward():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
        
    device = torch.device("mps")
    torch.mps.empty_cache()
    
    model = GATLSTMQuantile(
        in_channels=1, gat_hidden=64, gat_heads=8, 
        lstm_hidden=128, lstm_layers=2, 
        out_steps=12, quantiles=5
    ).to(device)
    
    B, T, N, E = 32, 12, 207, 1000
    x = torch.randn(B, T, N, 1, device=device)
    edge_index = torch.randint(0, N, (2, E), device=device)
    
    pred_q = model(x, edge_index)
    
    # Fake loss
    loss = pred_q.sum()
    loss.backward()
    
    # Check gradients
    for name, p in model.named_parameters():
        assert p.grad is not None
        assert not torch.isnan(p.grad).any()
        
    # Check memory limit (< 4GB)
    alloc_mem = torch.mps.current_allocated_memory()
    assert alloc_mem < 4 * 1024 * 1024 * 1024, f"Allocated memory too high: {alloc_mem / 1024**3:.2f} GB"

from cufp.models.bayesian_lstm import BayesianLSTM, analyze_predictive_distribution

def test_mc_dropout_variance():
    model = BayesianLSTM(in_channels=10, lstm_hidden=32, lstm_layers=1, dropout_p=0.5)
    x = torch.randn(2, 80, 10)
    
    # Deterministic forward
    model.eval()
    out1 = model(x)
    out2 = model(x)
    assert torch.allclose(out1, out2)
    
    # Stochastic forward
    probs = model.mc_forward(x, k=10, chunk_size=5)
    assert probs.shape == (10, 2)
    
    # Variance should be > 0
    var = probs.var(dim=0)
    assert (var > 0).all()

def test_mps_bayesian_lstm_memory():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
        
    device = torch.device("mps")
    torch.mps.empty_cache()
    
    model = BayesianLSTM(in_channels=64, lstm_hidden=128, lstm_layers=2).to(device)
    
    B, T, C = 32, 80, 64
    x = torch.randn(B, T, C, device=device)
    
    probs = model.mc_forward(x, k=50, chunk_size=10)
    assert probs.shape == (50, B)
    
    # Check memory limit (< 4GB)
    alloc_mem = torch.mps.current_allocated_memory()
    assert alloc_mem < 4 * 1024 * 1024 * 1024

def test_analyze_predictive_distribution():
    k, B = 5, 10
    # mc_probs such that:
    # pass 0 crosses at index 2
    # pass 1 crosses at index 3
    # pass 2 crosses at index 2
    # pass 3 never crosses
    # pass 4 crosses at index 5
    mc_probs = torch.zeros(k, B)
    mc_probs[0, 2:] = 0.9
    mc_probs[1, 3:] = 0.9
    mc_probs[2, 2:] = 0.9
    mc_probs[3, :] = 0.1
    mc_probs[4, 5:] = 0.9
    
    res = analyze_predictive_distribution(mc_probs, threshold=0.5)
    
    expected_indices = torch.tensor([2, 3, 2, 5])
    assert torch.equal(res["first_passage_indices"].sort().values, expected_indices.sort().values)
    
    assert res["mean_prob"].shape == (B,)
    assert res["epistemic_std"].shape == (B,)

import subprocess

def test_train_traffic_fast():
    # Run the orchestrator in fast mode
    cmd = ["python", "-m", "cufp.training.ensemble", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"Ensemble fast run failed:\\n{result.stderr}"

def test_train_uav_fast():
    # Run the uav training in fast mode
    cmd = ["python", "-m", "cufp.training.train_uav", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"UAV train fast run failed:\\n{result.stderr}"

def test_baseline_b1_traffic_fast():
    cmd = ["python", "-m", "cufp.baselines.b1_lstm_point", "traffic", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"B1 Traffic fast run failed:\\n{result.stderr}"

def test_baseline_b1_uav_fast():
    cmd = ["python", "-m", "cufp.baselines.b1_lstm_point", "uav", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"B1 UAV fast run failed:\\n{result.stderr}"

def test_baseline_b2_fast():
    cmd = ["python", "-m", "cufp.baselines.b2_gru_point", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"B2 GRU fast run failed:\\n{result.stderr}"

def test_baseline_b3_fast():
    cmd = ["python", "-m", "cufp.baselines.b3_gnn_det", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"B3 DCGRU fast run failed:\\n{result.stderr}"

def test_baseline_b4_fast():
    cmd = ["python", "-m", "cufp.baselines.b4_qr_lstm", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"B4 QR-LSTM fast run failed:\\n{result.stderr}"

def test_baseline_b5_fast():
    cmd = ["python", "-m", "cufp.baselines.b5_ensemble_uncal", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # B5 doesn't crash on missing pooled output, just warns. We check return code.
    assert result.returncode == 0, f"B5 Uncalibrated fast run failed:\\n{result.stderr}"

def test_baseline_b6_fast():
    cmd = ["python", "-m", "cufp.baselines.b6_mcdropout", "--fast"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"B6 MC-Dropout fast run failed:\\n{result.stderr}"
