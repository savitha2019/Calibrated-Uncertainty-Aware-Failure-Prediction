"""Post-hoc recalibration logic for Traffic and UAV tasks."""

import os
import json
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.isotonic import IsotonicRegression
import matplotlib.pyplot as plt
from loguru import logger

class TrafficQuantileRecalibrator:
    def __init__(self, split_name: str, quantiles: list[float] = [0.1, 0.25, 0.5, 0.75, 0.9]):
        if split_name != "val":
            raise ValueError(f"Recalibrator must be fitted on validation split only! Got: {split_name}")
        self.quantiles = quantiles
        self.ir = IsotonicRegression(out_of_bounds="clip")
        self.is_fitted = False
        
    def fit(self, pred_q: np.ndarray, y: np.ndarray) -> None:
        """
        Args:
            pred_q: (N, 5) predicted quantiles
            y: (N,) ground truth targets
        """
        N = len(y)
        empirical_coverages = []
        
        for j, q in enumerate(self.quantiles):
            # empirical probability that y <= pred_q_j
            cov = np.mean(y <= pred_q[:, j])
            empirical_coverages.append(cov)
            
        empirical_coverages = np.array(empirical_coverages)
        nominal_coverages = np.array(self.quantiles)
        
        # We want to map empirical -> nominal, so that given a target nominal
        # we can find the nominal value that historical yielded it.
        # So we fit empirical as X, nominal as Y
        self.ir.fit(empirical_coverages, nominal_coverages)
        self.is_fitted = True
        
    def apply(self, pred_q: np.ndarray) -> np.ndarray:
        """Remaps the 5 nominal levels to achieve better calibration."""
        if not self.is_fitted:
            raise RuntimeError("Recalibrator is not fitted.")
            
        recalibrated_q = np.zeros_like(pred_q)
        nominal_coverages = np.array(self.quantiles)
        
        # For each target quantile level (e.g. 0.9)
        for j, target_tau in enumerate(self.quantiles):
            # What "old" nominal level gave us this empirical coverage?
            old_tau = self.ir.predict([target_tau])[0]
            
            # Interpolate the quantile value for old_tau based on the discrete predictions
            # For each sample, interpolate along the 5 predicted quantiles
            for i in range(len(pred_q)):
                recalibrated_q[i, j] = np.interp(old_tau, nominal_coverages, pred_q[i])
                
        return recalibrated_q
        
    def save(self, path: str = "results/models/traffic_recalibrator.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        
    @classmethod
    def load(cls, path: str = "results/models/traffic_recalibrator.pkl"):
        return joblib.load(path)


class UAVTemperatureScaler(nn.Module):
    def __init__(self, split_name: str):
        super().__init__()
        if split_name != "val":
            raise ValueError(f"Temperature scaler must be fitted on validation split only! Got: {split_name}")
            
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature
        
    def fit(self, logits: torch.Tensor, y_fail: torch.Tensor, max_iter: int = 50):
        """Fit temperature parameter using LBFGS to minimize NLL."""
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)
        
        y_float = y_fail.float()
        
        def eval_loss():
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self(logits), y_float)
            loss.backward()
            return loss
            
        optimizer.step(eval_loss)
        
    def save(self, path: str = "results/models/uav_temperature.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)
        
    def load(self, path: str = "results/models/uav_temperature.pt"):
        self.load_state_dict(torch.load(path))


def verify_before_test(traffic_pred_before: np.ndarray, traffic_pred_after: np.ndarray, traffic_y: np.ndarray,
                       uav_probs_before: np.ndarray, uav_probs_after: np.ndarray, uav_y: np.ndarray):
    """Generate reliability diagrams and metrics, printing a loud warning."""
    
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    
    metrics = {}
    
    # 1. Traffic Calibration
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    
    def get_coverages(pred_q, y):
        return [np.mean(y <= pred_q[:, j]) for j in range(len(quantiles))]
        
    cov_before = get_coverages(traffic_pred_before, traffic_y)
    cov_after = get_coverages(traffic_pred_after, traffic_y)
    
    metrics["traffic_90_picp_before"] = float(cov_before[-1])
    metrics["traffic_90_picp_after"] = float(cov_after[-1])
    
    plt.figure(figsize=(6, 6))
    plt.plot(quantiles, quantiles, "k--", label="Perfect Calibration")
    plt.plot(quantiles, cov_before, "r-o", label="Before Recalibration")
    plt.plot(quantiles, cov_after, "g-o", label="After Recalibration")
    plt.xlabel("Nominal Quantile Level")
    plt.ylabel("Empirical Coverage")
    plt.legend()
    plt.title("Traffic Reliability Diagram")
    plt.grid(True)
    plt.savefig("reports/figures/calibration_check_traffic.png", dpi=300)
    plt.close()
    
    # 2. UAV Calibration
    def expected_calibration_error(probs, y, n_bins=10):
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        binned = np.digitize(probs, bins) - 1
        
        ece = 0.0
        for b in range(n_bins):
            mask = (binned == b)
            if np.any(mask):
                bin_prob = probs[mask].mean()
                bin_acc = y[mask].mean()
                weight = mask.sum() / len(probs)
                ece += weight * np.abs(bin_prob - bin_acc)
        return ece
        
    def get_reliability_curve(probs, y, n_bins=10):
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        binned = np.digitize(probs, bins) - 1
        
        bin_probs = []
        bin_accs = []
        for b in range(n_bins):
            mask = (binned == b)
            if np.any(mask):
                bin_probs.append(probs[mask].mean())
                bin_accs.append(y[mask].mean())
                
        return np.array(bin_probs), np.array(bin_accs)
        
    metrics["uav_ece_before"] = float(expected_calibration_error(uav_probs_before, uav_y))
    metrics["uav_ece_after"] = float(expected_calibration_error(uav_probs_after, uav_y))
    
    p_before, a_before = get_reliability_curve(uav_probs_before, uav_y)
    p_after, a_after = get_reliability_curve(uav_probs_after, uav_y)
    
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect Calibration", zorder=1)
    plt.plot(p_before, a_before, "r--s", linewidth=2.5, markersize=8, markerfacecolor="red", markeredgecolor="darkred", label="Before Temp Scaling (Uncalibrated)", zorder=2)
    plt.plot(p_after, a_after, "g-o", linewidth=2.0, markersize=6, markerfacecolor="green", markeredgecolor="darkgreen", label="After Temp Scaling (Calibrated)", zorder=3)
    plt.xlabel("Mean Predicted Probability", fontsize=11)
    plt.ylabel("Empirical Frequency", fontsize=11)
    plt.legend(loc="upper left", fontsize=10)
    plt.title("UAV Reliability Diagram", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig("reports/figures/calibration_check_uav.png", dpi=300)
    plt.close()
    
    with open("results/metrics/calibration_val_report.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    logger.warning("="*60)
    logger.warning("CALIBRATION CHECK COMPLETE!")
    logger.warning("Please inspect the reliability diagrams in 'reports/figures/'")
    logger.warning("BEFORE evaluating any models on the TEST splits.")
    logger.warning("="*60)
