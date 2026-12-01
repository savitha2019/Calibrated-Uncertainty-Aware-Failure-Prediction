"""Calibration-specific evaluation metrics for CUFP.

Complements `metrics.py` with reliability-diagram data, ECE (two
flavours), PICP, and MPIW.  All inputs are NumPy float64 on CPU.
"""

import numpy as np


# ═══════════════════════════════════════════════════════════════════════
# Reliability curve (data for diagrams)
# ═══════════════════════════════════════════════════════════════════════

def reliability_curve(nominal_levels: np.ndarray,
                      empirical_coverage: np.ndarray) -> dict:
    """Package reliability-diagram data for plotting.

    Parameters
    ----------
    nominal_levels : (L,) float64
        Nominal quantile levels (e.g. [0.1, 0.25, 0.5, 0.75, 0.9]).
    empirical_coverage : (L,) float64
        Observed fraction of y ≤ pred_q at each level.

    Returns
    -------
    dict with:
        "nominal"   : list[float]
        "empirical" : list[float]
        "deviation" : list[float]   (empirical − nominal)
        "max_abs_deviation" : float
    """
    deviation = empirical_coverage - nominal_levels
    return {
        "nominal": nominal_levels.tolist(),
        "empirical": empirical_coverage.tolist(),
        "deviation": deviation.tolist(),
        "max_abs_deviation": float(np.max(np.abs(deviation))),
    }


# ═══════════════════════════════════════════════════════════════════════
# ECE — Expected Calibration Error (two flavours)
# ═══════════════════════════════════════════════════════════════════════

def ece_quantile(pred_q: np.ndarray, y: np.ndarray,
                 quantiles: list[float],
                 mask: np.ndarray | None = None,
                 n_bins: int = 10) -> float:
    """Quantile-coverage ECE for traffic forecasting.

    For each quantile level τ, the empirical coverage P(y ≤ q̂_τ)
    should equal τ.  ECE is the weighted average absolute gap:

        ECE = (1/Q) Σ_τ |empirical_coverage(τ) − τ|

    Parameters
    ----------
    pred_q : (N, Q) float64
    y : (N,) float64
    quantiles : list of Q floats
    mask : (N,) bool, optional
    n_bins : int  (unused for this variant, kept for API symmetry)
    """
    if mask is not None:
        pred_q = pred_q[mask]
        y = y[mask]

    Q = len(quantiles)
    total_gap = 0.0
    for j, tau in enumerate(quantiles):
        coverage = np.mean(y <= pred_q[:, j])
        total_gap += abs(coverage - tau)
    return float(total_gap / Q)


def ece_confidence(prob: np.ndarray, y: np.ndarray,
                   mask: np.ndarray | None = None,
                   n_bins: int = 10) -> float:
    """Confidence ECE for UAV binary classification.

    Standard binned ECE:

        ECE = Σ_b (|B_b| / N) · |acc(B_b) − conf(B_b)|

    Parameters
    ----------
    prob : (N,) float64   predicted probability of positive class.
    y : (N,) int/float    {0, 1} ground-truth labels.
    n_bins : int           number of equal-width bins.
    """
    if mask is not None:
        prob = prob[mask]
        y = y[mask]

    N = len(prob)
    if N == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for b in range(n_bins):
        in_bin = (prob > bin_edges[b]) & (prob <= bin_edges[b + 1])
        # Include lower boundary for first bin
        if b == 0:
            in_bin = (prob >= bin_edges[b]) & (prob <= bin_edges[b + 1])

        n_b = in_bin.sum()
        if n_b == 0:
            continue
        conf_b = prob[in_bin].mean()
        acc_b = y[in_bin].mean()
        ece += (n_b / N) * abs(acc_b - conf_b)

    return float(ece)


# ═══════════════════════════════════════════════════════════════════════
# PICP — Prediction Interval Coverage Probability
# ═══════════════════════════════════════════════════════════════════════

def picp(pred_q: np.ndarray, y: np.ndarray,
         quantiles: list[float] | None = None,
         level: float = 0.90,
         mask: np.ndarray | None = None) -> float:
    """Prediction Interval Coverage Probability.

    Derives the (α/2, 1−α/2) bounds from the predicted quantile
    function by *linear interpolation* across the Q discrete levels.

    Interpolation scheme
    --------------------
    Given quantiles = [0.10, 0.25, 0.50, 0.75, 0.90] and level = 0.90,
    the target tails are  lower_tau = 0.05  and  upper_tau = 0.95.
    Since 0.05 < min(quantiles) = 0.10, np.interp *clips* to the
    outermost predicted value (equivalent to the 0.10 quantile).
    Similarly 0.95 > 0.90, so the upper bound clips to the 0.90
    predicted value.  This is a conservative approximation that
    under-estimates coverage; users who need exact 0.05/0.95 bounds
    should train with those quantile heads.

    Parameters
    ----------
    pred_q : (N, Q) float64
    y : (N,) float64
    quantiles : list[float], default [0.1, 0.25, 0.5, 0.75, 0.9]
    level : float, default 0.90
    mask : (N,) bool, optional

    Returns
    -------
    float   fraction of y inside [lower, upper].
    """
    if quantiles is None:
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    if mask is not None:
        pred_q = pred_q[mask]
        y = y[mask]

    N = len(y)
    if N == 0:
        return 0.0

    alpha = 1.0 - level
    lower_tau = alpha / 2       # e.g. 0.05 for 90% PI
    upper_tau = 1 - alpha / 2   # e.g. 0.95 for 90% PI

    q_arr = np.array(quantiles, dtype=np.float64)

    # Vectorised interpolation: for each sample, interpolate along Q
    lower = np.array([np.interp(lower_tau, q_arr, pred_q[i]) for i in range(N)])
    upper = np.array([np.interp(upper_tau, q_arr, pred_q[i]) for i in range(N)])

    covered = ((y >= lower) & (y <= upper)).astype(float)
    return float(covered.mean())


def mpiw(pred_q: np.ndarray, y: np.ndarray,
         quantiles: list[float] | None = None,
         level: float = 0.90,
         mask: np.ndarray | None = None,
         scaler_std: np.ndarray | None = None) -> float:
    """Mean Prediction Interval Width in mph (denormalized).

    Parameters
    ----------
    pred_q : (N, Q)  predicted quantile values (may be in raw mph or
             scaled; see scaler_std).
    y : (N,)         ground truth (unused; kept for API symmetry).
    quantiles : list[float]
    level : float
    mask : (N,) bool, optional
    scaler_std : (S,) or scalar, optional
        If predictions are z-score normalised, pass the per-sensor
        std so width is returned in mph.  If already in mph, omit.

    Returns
    -------
    float  mean width in mph.
    """
    if quantiles is None:
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    if mask is not None:
        pred_q = pred_q[mask]

    N = len(pred_q)
    if N == 0:
        return 0.0

    alpha = 1.0 - level
    lower_tau = alpha / 2
    upper_tau = 1 - alpha / 2
    q_arr = np.array(quantiles, dtype=np.float64)

    lower = np.array([np.interp(lower_tau, q_arr, pred_q[i]) for i in range(N)])
    upper = np.array([np.interp(upper_tau, q_arr, pred_q[i]) for i in range(N)])

    widths = upper - lower

    if scaler_std is not None:
        widths = widths * scaler_std

    return float(np.mean(widths))
