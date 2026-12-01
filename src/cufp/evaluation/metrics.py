"""Evaluation metrics for CUFP traffic and UAV tasks.

All functions consume NumPy float64 arrays on CPU.
Predictions arrive as float32 from MPS models; callers should cast
with .astype(np.float64) before passing in.

Key metric: CRPS (Continuous Ranked Probability Score).
"""

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


# ═══════════════════════════════════════════════════════════════════════
# CRPS — Continuous Ranked Probability Score
# ═══════════════════════════════════════════════════════════════════════

def crps_from_samples(samples: np.ndarray, y: np.ndarray,
                      mask: np.ndarray | None = None) -> np.ndarray:
    """Empirical-CDF CRPS from pooled predictive samples.

    Uses the *energy form* (NRG / PWM equivalent):

        CRPS(F, y) = E|X − y| − 0.5 · E|X − X'|

    where X, X' are i.i.d. draws from the predictive distribution F.
    This avoids sorting and explicit CDF construction.

    Reference
    ---------
    Gneiting & Raftery (2007), "Strictly Proper Scoring Rules,
    Prediction, and Estimation."  Eq. (21), energy representation.

    Parameters
    ----------
    samples : (N, M) float64
        M predictive samples per data point (e.g. ensemble members ×
        quantile levels pooled together).  These should already be
        recalibrated quantile function evaluations.
    y : (N,) float64
        Ground-truth observations.
    mask : (N,) bool, optional
        If provided, only positions where mask is True are scored.

    Returns
    -------
    crps : (N,) float64   (per-point scores; call .mean() for aggregate)
    """
    if mask is not None:
        samples = samples[mask]
        y = y[mask]

    N, M = samples.shape

    # Term 1:  E|X − y|  ≈  mean_j |sample_j − y|
    term1 = np.mean(np.abs(samples - y[:, None]), axis=1)       # (N,)

    # Term 2:  E|X − X'| ≈  (1/M²) Σ_j Σ_k |sample_j − sample_k|
    # Efficient via sorting: E|X−X'| = (2 / M²) Σ_j (2j − M − 1) x_(j)
    sorted_samples = np.sort(samples, axis=1)                   # (N, M)
    j = np.arange(1, M + 1, dtype=np.float64)                  # (M,)
    weights = 2 * j - M - 1                                    # (M,)
    term2 = np.sum(weights[None, :] * sorted_samples, axis=1) / (M * M)  # (N,)

    crps = term1 - term2
    return crps


# ═══════════════════════════════════════════════════════════════════════
# Pinball (quantile) loss — evaluation twin of the training loss
# ═══════════════════════════════════════════════════════════════════════

def pinball(pred_q: np.ndarray, y: np.ndarray,
            quantiles: list[float],
            mask: np.ndarray | None = None) -> dict[str, float]:
    """Per-tau and averaged pinball loss.

    Parameters
    ----------
    pred_q : (N, Q) float64
        Predicted quantile values (already recalibrated if applicable).
    y : (N,) float64
        Ground-truth.
    quantiles : list[float]
        The Q quantile levels, e.g. [0.1, 0.25, 0.5, 0.75, 0.9].
    mask : (N,) bool, optional

    Returns
    -------
    dict  {"tau_0.10": float, ..., "mean": float}
    """
    if mask is not None:
        pred_q = pred_q[mask]
        y = y[mask]

    N, Q = pred_q.shape
    results = {}
    total = 0.0

    for j, tau in enumerate(quantiles):
        err = y - pred_q[:, j]
        loss = np.where(err >= 0, tau * err, (tau - 1) * err)
        avg = float(np.mean(loss))
        results[f"tau_{tau:.2f}"] = avg
        total += avg

    results["mean"] = total / Q
    return results


# ═══════════════════════════════════════════════════════════════════════
# Brier score — UAV classification
# ═══════════════════════════════════════════════════════════════════════

def brier(prob: np.ndarray, y_fail: np.ndarray,
          mask: np.ndarray | None = None) -> float:
    """Brier score for binary failure prediction.

    Parameters
    ----------
    prob : (N,) float64   predicted probability of failure (after sigmoid).
    y_fail : (N,) int or float   {0, 1} ground-truth labels.
    mask : (N,) bool, optional
    """
    if mask is not None:
        prob = prob[mask]
        y_fail = y_fail[mask]

    return float(np.mean((prob - y_fail) ** 2))


# ═══════════════════════════════════════════════════════════════════════
# Point-forecast metrics on τ = 0.5 (median forecast)
# ═══════════════════════════════════════════════════════════════════════

def masked_mae(pred: np.ndarray, y: np.ndarray,
               mask: np.ndarray) -> float:
    """Masked Mean Absolute Error (excludes y == 0 positions)."""
    valid = mask & (y != 0)
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.abs(pred[valid] - y[valid])))


def masked_rmse(pred: np.ndarray, y: np.ndarray,
                mask: np.ndarray) -> float:
    """Masked Root Mean Squared Error."""
    valid = mask & (y != 0)
    if not np.any(valid):
        return 0.0
    return float(np.sqrt(np.mean((pred[valid] - y[valid]) ** 2)))


def masked_mape(pred: np.ndarray, y: np.ndarray,
                mask: np.ndarray) -> float:
    """Masked Mean Absolute Percentage Error (excludes y == 0)."""
    valid = mask & (y != 0)
    if not np.any(valid):
        return 0.0
    return float(np.mean(np.abs((pred[valid] - y[valid]) / y[valid])) * 100)


# ═══════════════════════════════════════════════════════════════════════
# UAV detection metrics
# ═══════════════════════════════════════════════════════════════════════

def uav_f1(prob: np.ndarray, y_fail: np.ndarray,
           mask: np.ndarray | None = None, threshold: float = 0.5) -> float:
    """Binary F1 for UAV failure detection."""
    if mask is not None:
        prob = prob[mask]
        y_fail = y_fail[mask]
    preds = (prob >= threshold).astype(int)
    return float(f1_score(y_fail.astype(int), preds, zero_division=0))


def uav_auc_roc(prob: np.ndarray, y_fail: np.ndarray,
                mask: np.ndarray | None = None) -> float:
    """AUC-ROC for UAV failure detection (via sklearn)."""
    if mask is not None:
        prob = prob[mask]
        y_fail = y_fail[mask]
    if len(np.unique(y_fail)) < 2:
        return 0.0
    return float(roc_auc_score(y_fail.astype(int), prob))


def mean_lead_time(prob_curves: list[np.ndarray],
                   onsets: list[int | None],
                   threshold: float = 0.5,
                   consecutive: int = 3,
                   dt_seconds: float = 0.1) -> dict[str, float]:
    """Mean lead-time of early-warning detection across test flights.

    For each flight, the *first sustained threshold crossing* is defined
    as the first time-step t where prob_curve[t:t+consecutive] are all
    ≥ threshold.

    Parameters
    ----------
    prob_curves : list of (T_i,) arrays
        Per-flight probability curves (one per test flight).
    onsets : list of int | None
        Index of true fault onset in the flight.  ``None`` for nominal
        (no-fault) flights.
    threshold : float
        Detection threshold.
    consecutive : int
        Required number of consecutive crossings (default 3).
    dt_seconds : float
        Time between successive steps (default 0.1s for 10 Hz).

    Returns
    -------
    dict with:
        "mean_lead_time_s"  : mean seconds before onset (negative ⇒ late)
        "median_lead_time_s": median
        "false_alarm_rate"  : fraction of no-fault flights that triggered
    """
    lead_times = []
    false_alarms = 0
    nominal_count = 0

    for prob_curve, onset in zip(prob_curves, onsets):
        crossing = _first_sustained_crossing(prob_curve, threshold, consecutive)

        if onset is None:
            # Nominal flight
            nominal_count += 1
            if crossing is not None:
                false_alarms += 1
        else:
            # Faulty flight
            if crossing is not None:
                lead_steps = onset - crossing  # positive = early, negative = late
                lead_times.append(lead_steps * dt_seconds)
            # If no crossing, this flight was missed entirely — do not contribute

    result = {
        "mean_lead_time_s": float(np.mean(lead_times)) if lead_times else 0.0,
        "median_lead_time_s": float(np.median(lead_times)) if lead_times else 0.0,
        "false_alarm_rate": float(false_alarms / nominal_count) if nominal_count > 0 else 0.0,
        "n_detected": len(lead_times),
        "n_faulty_flights": sum(1 for o in onsets if o is not None),
        "n_nominal_flights": nominal_count,
        "n_false_alarms": false_alarms,
    }
    return result


def _first_sustained_crossing(curve: np.ndarray, threshold: float,
                               consecutive: int) -> int | None:
    """Return index of first sustained crossing, or None."""
    above = curve >= threshold
    count = 0
    for i, val in enumerate(above):
        if val:
            count += 1
            if count >= consecutive:
                return i - consecutive + 1
        else:
            count = 0
    return None
