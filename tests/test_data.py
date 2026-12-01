import numpy as np
import pytest

from cufp.data.traffic_preprocess import assert_holdout_guard, generate_windows, compute_scaler
from cufp.data.targets import make_quantile_targets, check_quantile_monotonicity, make_failure_targets

def test_window_shapes():
    """Test that generated window shapes are exactly as expected."""
    history = 12
    horizon = 12
    length = 100
    nodes = 207
    
    data = np.random.randn(length, nodes).astype(np.float32)
    mask = np.zeros_like(data, dtype=bool)
    
    x, y, y_mask = generate_windows(data, mask, history, horizon)
    
    expected_samples = length - history - horizon + 1
    
    assert x.shape == (expected_samples, history, nodes, 1)
    assert y.shape == (expected_samples, horizon, nodes)
    assert y_mask.shape == (expected_samples, horizon, nodes)

def test_split_boundaries():
    """Ensure no window crosses a split boundary.
    
    By calling generate_windows PER SPLIT array rather than on the full array
    and then splitting the indices, we mathematically guarantee that windows
    cannot cross boundaries. This test verifies that behavior by checking the
    lengths of the outputs for independent splits sum to less than the full length.
    """
    history = 12
    horizon = 12
    nodes = 2
    
    full_data = np.ones((100, nodes), dtype=np.float32)
    mask = np.zeros_like(full_data, dtype=bool)
    
    # Processed together
    x_full, _, _ = generate_windows(full_data, mask, history, horizon)
    
    # Processed independently (simulating split)
    split_idx = 50
    x_part1, _, _ = generate_windows(full_data[:split_idx], mask[:split_idx], history, horizon)
    x_part2, _, _ = generate_windows(full_data[split_idx:], mask[split_idx:], history, horizon)
    
    # 77 vs (27 + 27 = 54) -> windows crossing the boundary are safely excluded!
    assert len(x_part1) + len(x_part2) < len(x_full)

def test_scaler_recomputation():
    """Assert scaler stats perfectly match exact slice stats and ignore missing."""
    data = np.array([
        [1.0, 2.0],
        [0.0, 4.0],  # 0.0 is missing
        [3.0, 6.0],
        [5.0, 0.0],
    ], dtype=np.float32)
    
    mask = (data == 0.0)
    
    mean, std = compute_scaler(data, mask)
    
    # Node 0 active values: 1.0, 3.0, 5.0 -> mean 3.0
    # Node 1 active values: 2.0, 4.0, 6.0 -> mean 4.0
    assert np.allclose(mean, [3.0, 4.0])
    
    # Standard deviations for active values
    expected_std_0 = np.std([1.0, 3.0, 5.0])
    expected_std_1 = np.std([2.0, 4.0, 6.0])
    
    assert np.allclose(std, [expected_std_0, expected_std_1])

def test_cli_rejection():
    """Test that pems-bay rejects non-test splits."""
    with pytest.raises(ValueError, match="test-only-ok"):
        assert_holdout_guard("pems-bay", "train")
        
    with pytest.raises(ValueError, match="test-only-ok"):
        assert_holdout_guard("pems-bay", "all")
        
    # These should pass without error
    assert_holdout_guard("pems-bay", "test")
    assert_holdout_guard("metr-la", "all")
    assert_holdout_guard("metr-la", "train")

def test_make_quantile_targets():
    y = np.array([1.0, 2.0])
    assert np.all(make_quantile_targets(y) == y)

def test_check_quantile_monotonicity():
    # Shape: (..., 5)
    valid = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    assert check_quantile_monotonicity(valid)
    
    invalid = np.array([[0.1, 0.3, 0.2, 0.4, 0.5]])
    assert not check_quantile_monotonicity(invalid)
    
def test_make_failure_targets():
    # Edge cases: 
    # 1) onset exactly at window end (TTF = 0)
    # 2) no-failure flights (TTF = inf)
    # 3) post-fault masking (post_fault = True)
    ttf = np.array([0.0, float('inf'), -1.0, 5.0, 4.9])
    post_fault = np.array([False, False, True, False, False])
    
    # N=50, dt=0.1 => max_horizon = 5.0s
    y_fail, mask, clipped = make_failure_targets(ttf, post_fault, horizon_steps=50, dt=0.1)
    
    # y_fail = 1 if 0 <= ttf <= 5.0 else 0
    assert np.array_equal(y_fail, [1, 0, 0, 1, 1])
    
    # mask = ~post_fault
    assert np.array_equal(mask, [True, True, False, True, True])
    
    # clipped
    assert clipped[0] == 0.0
    assert clipped[1] == 5.0
    assert clipped[3] == 5.0
    assert clipped[4] == 4.9
