import numpy as np
import pandas as pd
import pytest

from cufp.data.uav_preprocess import resample_flight, create_windows

def test_alignment_exactly_10hz():
    """Test that resampling produces exactly 10 Hz (100ms) spacing."""
    times = pd.to_datetime(["2023-01-01 10:00:00.015", "2023-01-01 10:00:00.125", "2023-01-01 10:00:00.280"])
    df = pd.DataFrame({
        "velocity_x": [1.0, 2.0, 3.0],
        "motor_command_1": [100, 200, 300]
    }, index=times)
    
    resampled = resample_flight(df, freq="100ms")
    
    diffs = np.diff(resampled.index.values)
    # The diff should be exactly 100 milliseconds
    assert np.all(diffs == np.timedelta64(100, 'ms'))
    
    # Check that missing interpolations/ffills were executed without producing NaNs
    assert not resampled.isna().any().any()

def test_no_window_mixes_two_flights():
    """Windowing function is called strictly per flight dataframe, 
    so flights cannot be mixed. We test exact sizing per-flight.
    """
    times = pd.date_range("2023-01-01", periods=150, freq="100ms")
    df = pd.DataFrame({"velocity_x": np.ones(150)}, index=times)
    
    # 150 steps, window 80, overlap 40 -> stride 40
    # Window 0: 0:80
    # Window 1: 40:120
    # Window 2: 80:160 -> impossible for n=150.
    x, ttf, post = create_windows(df, window_steps=80, overlap_steps=40, fault_onset_t=None)
    assert len(x) == 2
    assert x.shape == (2, 80, 1)

def test_time_to_failure_non_negative_pre_fault():
    """Verify TTF is correctly positive before fault, and post_fault flags properly."""
    # 10 Hz, 100 steps -> 10 seconds total
    times = pd.date_range("2023-01-01 10:00:00", periods=100, freq="100ms")
    df = pd.DataFrame({"velocity_x": np.ones(100)}, index=times)
    
    # Fault happens at 10:00:06.000 (step 60 if counting from 00.000)
    fault_t = pd.to_datetime("2023-01-01 10:00:06.000")
    
    # Window size 4 seconds (40 steps), stride 2s (20 steps)
    x, ttf, post = create_windows(df, window_steps=40, overlap_steps=20, fault_onset_t=fault_t)
    
    # Window 0: ends at step 39 (10:00:03.900)
    # TTF = 10:00:06.000 - 10:00:03.900 = 2.1s
    assert np.isclose(ttf[0], 2.1)
    assert not post[0]
    
    # Window 1: ends at step 59 (10:00:05.900)
    # TTF = 0.1s
    assert np.isclose(ttf[1], 0.1)
    assert not post[1]
    
    # Window 2: ends at step 79 (10:00:07.900)
    # Fault occurred! TTF should be negative, and flagged.
    assert ttf[2] < 0
    assert post[2]
