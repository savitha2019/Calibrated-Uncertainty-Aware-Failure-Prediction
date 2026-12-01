"""Tests for cufp.evaluation.metrics and cufp.evaluation.calibration_metrics.

Covers:
  1. CRPS of a point mass equals MAE
  2. CRPS decreases when sample cloud tightens around truth
  3. PICP of a perfect oracle interval = 1.0
  4. ECE = 0 for perfectly calibrated synthetic data
  5. Lead-time computed correctly on a hand-built toy flight
"""

import numpy as np
import pytest

from cufp.evaluation.metrics import (
    crps_from_samples,
    pinball,
    brier,
    masked_mae,
    masked_rmse,
    masked_mape,
    mean_lead_time,
    _first_sustained_crossing,
)
from cufp.evaluation.calibration_metrics import (
    reliability_curve,
    ece_quantile,
    ece_confidence,
    picp,
    mpiw,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. CRPS of a point mass equals MAE
# ═══════════════════════════════════════════════════════════════════════

def test_crps_point_mass_equals_mae():
    """If all M samples are identical (a point mass), the E|X−X'| term
    vanishes and CRPS reduces to |X − y| = MAE."""
    rng = np.random.default_rng(42)
    N = 200
    M = 10

    y = rng.normal(50, 10, size=N)
    point_val = rng.normal(50, 10, size=N)
    # All M columns are the same point
    samples = np.tile(point_val[:, None], (1, M))

    crps = crps_from_samples(samples, y)
    mae = np.abs(point_val - y)

    np.testing.assert_allclose(crps, mae, atol=1e-10)


# ═══════════════════════════════════════════════════════════════════════
# 2. CRPS decreases when sample cloud tightens
# ═══════════════════════════════════════════════════════════════════════

def test_crps_decreases_with_tighter_samples():
    """A tighter predictive distribution around the truth should yield
    lower CRPS than a wider one."""
    rng = np.random.default_rng(123)
    N = 500
    M = 50

    y = rng.normal(60, 5, size=N)

    # Wide cloud: std=15
    wide_samples = y[:, None] + rng.normal(0, 15, size=(N, M))
    # Tight cloud: std=1
    tight_samples = y[:, None] + rng.normal(0, 1, size=(N, M))

    crps_wide = crps_from_samples(wide_samples, y).mean()
    crps_tight = crps_from_samples(tight_samples, y).mean()

    assert crps_tight < crps_wide, (
        f"Tight CRPS ({crps_tight:.4f}) should be < Wide CRPS ({crps_wide:.4f})"
    )


# ═══════════════════════════════════════════════════════════════════════
# 3. PICP of a perfect oracle interval = 1.0
# ═══════════════════════════════════════════════════════════════════════

def test_picp_perfect_oracle():
    """If the predicted quantiles perfectly bracket y at every sample,
    PICP should be 1.0."""
    rng = np.random.default_rng(77)
    N = 300
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    y = rng.normal(50, 10, size=N)

    # Build pred_q such that q_0.1 = y − 20, ..., q_0.9 = y + 20
    # This guarantees every y is inside [q_0.1, q_0.9] ⊇ interpolated PI
    pred_q = np.column_stack([
        y - 20,   # τ=0.10
        y - 10,   # τ=0.25
        y,        # τ=0.50
        y + 10,   # τ=0.75
        y + 20,   # τ=0.90
    ])

    coverage = picp(pred_q, y, quantiles=quantiles, level=0.90)
    assert coverage == 1.0, f"Expected PICP=1.0 for oracle intervals, got {coverage}"


# ═══════════════════════════════════════════════════════════════════════
# 4. ECE = 0 for perfectly calibrated synthetic data
# ═══════════════════════════════════════════════════════════════════════

def test_ece_confidence_perfectly_calibrated():
    """If predicted probabilities exactly match empirical frequencies,
    ECE should be zero (within floating-point tolerance)."""
    rng = np.random.default_rng(99)
    N = 10000
    n_bins = 10

    # Generate probabilities uniformly, then sample labels accordingly
    prob = rng.uniform(0, 1, size=N)
    y = (rng.uniform(0, 1, size=N) < prob).astype(float)

    ece = ece_confidence(prob, y, n_bins=n_bins)

    # With N=10000, ECE should be very close to 0
    assert ece < 0.02, f"ECE should be near 0 for calibrated data, got {ece:.4f}"


def test_ece_quantile_perfectly_calibrated():
    """If quantile predictions are perfectly calibrated, ECE_quantile = 0."""
    rng = np.random.default_rng(55)
    N = 5000
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    # Ground truth from standard normal
    y = rng.normal(0, 1, size=N)

    # Perfect quantiles from the true distribution
    from scipy.stats import norm
    pred_q = np.column_stack([
        norm.ppf(tau) * np.ones(N) for tau in quantiles
    ])

    ece = ece_quantile(pred_q, y, quantiles=quantiles)
    assert ece < 0.02, f"Quantile ECE should be near 0, got {ece:.4f}"


# ═══════════════════════════════════════════════════════════════════════
# 5. Lead-time computed correctly on hand-built toy flight
# ═══════════════════════════════════════════════════════════════════════

def test_mean_lead_time_toy_flight():
    """Build a toy scenario with known crossing time and onset."""
    # Flight of 100 steps at 10Hz (10 seconds)
    # Fault onset at step 60 (6.0s)
    # Sustained crossing (prob >= 0.5 for 3+ steps) at step 40
    prob_curve = np.zeros(100)
    prob_curve[40:] = 0.7  # starts crossing at t=40

    onset = 60
    dt = 0.1  # 10 Hz

    result = mean_lead_time(
        prob_curves=[prob_curve],
        onsets=[onset],
        threshold=0.5,
        consecutive=3,
        dt_seconds=dt,
    )

    # First sustained crossing at step 40, onset at step 60
    # lead_time = (60 - 40) * 0.1 = 2.0 seconds early
    expected_lead = (onset - 40) * dt
    assert abs(result["mean_lead_time_s"] - expected_lead) < 1e-6, (
        f"Expected lead time {expected_lead}s, got {result['mean_lead_time_s']}s"
    )
    assert result["n_detected"] == 1
    assert result["false_alarm_rate"] == 0.0


def test_mean_lead_time_false_alarm():
    """A nominal flight that triggers detection should count as false alarm."""
    prob_curve = np.zeros(50)
    prob_curve[10:20] = 0.8  # sustained crossing on a no-fault flight

    result = mean_lead_time(
        prob_curves=[prob_curve],
        onsets=[None],  # nominal
        threshold=0.5,
        consecutive=3,
        dt_seconds=0.1,
    )
    assert result["false_alarm_rate"] == 1.0
    assert result["n_false_alarms"] == 1


def test_mean_lead_time_late_detection():
    """If crossing happens after onset, lead time should be negative."""
    prob_curve = np.zeros(100)
    prob_curve[70:] = 0.9   # crossing at 70, onset at 50

    result = mean_lead_time(
        prob_curves=[prob_curve],
        onsets=[50],
        threshold=0.5,
        consecutive=3,
        dt_seconds=0.1,
    )
    # lead = (50 - 70) * 0.1 = -2.0
    assert result["mean_lead_time_s"] < 0, "Late detection should be negative"


# ═══════════════════════════════════════════════════════════════════════
# Supplementary tests
# ═══════════════════════════════════════════════════════════════════════

def test_pinball_symmetric():
    """Pinball at τ=0.5 on symmetric errors should be 0.5 * MAE."""
    N = 1000
    rng = np.random.default_rng(7)
    y = rng.normal(50, 10, size=N)
    pred = y + rng.normal(0, 5, size=N)
    pred_q = pred[:, None]  # single quantile

    result = pinball(pred_q, y, quantiles=[0.5])
    expected = 0.5 * np.mean(np.abs(y - pred))
    assert abs(result["mean"] - expected) < 1e-6


def test_brier_perfect():
    """Brier score = 0 for perfect predictions."""
    y = np.array([0, 1, 0, 1, 1], dtype=float)
    prob = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    assert brier(prob, y) == 0.0


def test_reliability_curve_shape():
    """Reliability curve should return matching-length arrays."""
    nominal = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    empirical = np.array([0.12, 0.28, 0.49, 0.73, 0.88])
    rc = reliability_curve(nominal, empirical)
    assert len(rc["nominal"]) == 5
    assert len(rc["empirical"]) == 5
    assert len(rc["deviation"]) == 5


def test_mpiw_width():
    """MPIW should return the average width of the prediction interval."""
    N = 100
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    pred_q = np.column_stack([
        np.full(N, 10.0),
        np.full(N, 20.0),
        np.full(N, 30.0),
        np.full(N, 40.0),
        np.full(N, 50.0),
    ])
    y = np.full(N, 30.0)
    # For 90% PI with quantiles [0.1..0.9], lower clips to q_0.1=10, upper clips to q_0.9=50
    w = mpiw(pred_q, y, quantiles=quantiles, level=0.90)
    assert abs(w - 40.0) < 1e-6, f"Expected width=40.0, got {w}"


def test_first_sustained_crossing():
    """Direct test of the helper function."""
    curve = np.array([0.1, 0.2, 0.6, 0.7, 0.8, 0.3, 0.9, 0.9, 0.9])
    # First sustained crossing of 3 at threshold 0.5:
    # indices 2,3,4 are >= 0.5 => first crossing at index 2
    result = _first_sustained_crossing(curve, 0.5, 3)
    assert result == 2


def test_wilcoxon_pipeline():
    """Test the statistical pipeline on synthetic seed data with a known effect."""
    from cufp.evaluation.stats_tests import run_stats_pipeline, holm_bonferroni, paired_cohens_d

    # 1. Test Holm-Bonferroni correction function
    raw_p = [0.01, 0.04, 0.03]
    adj_p = holm_bonferroni(raw_p)
    assert len(adj_p) == 3
    assert adj_p[0] == min(adj_p), "Lowest p-value should remain lowest"

    # 2. Test paired Cohen's d
    cufp_seed_vals = np.array([5.0, 5.2, 4.8, 5.1, 4.9])
    base_seed_vals = np.array([10.0, 10.5, 9.8, 10.2, 9.9])
    d = paired_cohens_d(cufp_seed_vals, base_seed_vals)
    assert d < 0, "CUFP values are consistently smaller, so mean_diff / std_diff should be negative"

    # 3. Build synthetic evaluation_results json with 5 seeds
    synthetic_data = []
    for s in range(5):
        # CUFP has lower MAE (better)
        synthetic_data.append({
            "method": "cufp",
            "seed": s,
            "split": "test",
            "branch": "traffic",
            "dataset": "metr-la",
            "metrics": {"MAE": 5.0 + 0.1 * s, "CRPS": 4.0 + 0.1 * s, "ECE": 0.05, "PICP": 0.90}
        })
        # Baseline b4 has higher MAE (worse) consistently
        synthetic_data.append({
            "method": "b4",
            "seed": s,
            "split": "test",
            "branch": "traffic",
            "dataset": "metr-la",
            "metrics": {"MAE": 10.0 + 0.1 * s, "CRPS": 9.0 + 0.1 * s, "ECE": 0.25, "PICP": 0.70}
        })

    report_dict, report_md = run_stats_pipeline(synthetic_data)
    assert "results" in report_dict
    assert len(report_dict["results"]) > 0

    # Check the result for b4 MAE
    b4_mae_entry = [r for r in report_dict["results"] if r["baseline"] == "b4" and r["metric"] == "MAE"][0]
    assert b4_mae_entry["mean_diff"] < 0, "CUFP - baseline MAE should be negative"
    assert b4_mae_entry["p_raw"] == 0.0625, f"n=5 all-positive diff should give exact floor p=0.0625, got {b4_mae_entry['p_raw']}"

