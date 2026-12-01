#!/usr/bin/env python3
"""Figure 2: Deep Ensemble Quantile Mechanism & Pooling.

Illustrates the M=5 ensemble members emitting 5 tau-quantile predictions per horizon step,
pooled into an empirical predictive distribution with annotated pinball losses.
Uses REAL predictions from results/models/traffic/pooled_val_seed0.npz.
"""

import os
import sys
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eda"))
from _style import apply_style, PALETTE

apply_style()


def main():
    pooled_path = "results/models/traffic/pooled_val_seed0.npz"
    val_path = "data/processed/metr-la/val.npz"

    if not os.path.exists(pooled_path):
        print(f"Missing {pooled_path}", file=sys.stderr)
        sys.exit(1)

    pooled_data = np.load(pooled_path)
    preds = pooled_data["preds"]  # (M=5, B=255, H=12, N=207, Q=5)

    val_data = np.load(val_path)
    y_val = val_data["y"]         # (5141, 12, 207)

    M, B, H, N, Q = preds.shape
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    # Pick an illustrative window and sensor
    window_idx = min(10, B - 1)
    sensor_idx = min(5, N - 1)

    # preds_sub: (M=5, H=12, Q=5)
    preds_sub = preds[:, window_idx, :, sensor_idx, :]
    y_true = y_val[window_idx, :, sensor_idx]  # (H=12,)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    horizons = np.arange(1, H + 1)
    member_colors = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4], PALETTE[7]]
    q_colors = [PALETTE[6], PALETTE[5], PALETTE[3], PALETTE[1], PALETTE[0]]

    # ── Left Subplot: M=5 Ensemble Member Quantile Curves ────────────────
    ax0 = axes[0]
    for m in range(M):
        for q_idx in range(Q):
            label = f"Member {m+1} (τ={quantiles[q_idx]})" if (m == 0 and q_idx in [0, 2, 4]) else None
            ax0.plot(
                horizons, preds_sub[m, :, q_idx],
                color=member_colors[m],
                linestyle=["--", ":", "-", ":", "--"][q_idx],
                alpha=0.7,
                linewidth=1.2,
                label=label
            )

    ax0.plot(horizons, y_true, "k-o", linewidth=2.0, label="Ground Truth y")
    ax0.set_xlabel("Forecast Horizon (5-min steps)")
    ax0.set_ylabel("Traffic Speed (mph)")
    ax0.set_title("Individual Ensemble Member Quantile Predictions (M=5)")
    ax0.set_xticks(horizons)
    ax0.legend(loc="lower left", fontsize=8, ncol=2)

    # ── Right Subplot: Pooled Distribution & Shaded Intervals ────────────
    ax1 = axes[1]
    # Average across M=5 ensemble members -> (H=12, Q=5)
    pooled_q = preds_sub.mean(axis=0)

    # Shaded prediction intervals
    ax1.fill_between(
        horizons, pooled_q[:, 0], pooled_q[:, 4],
        color=PALETTE[1], alpha=0.25, label="80% PI (τ=0.10 to 0.90)"
    )
    ax1.fill_between(
        horizons, pooled_q[:, 1], pooled_q[:, 3],
        color=PALETTE[0], alpha=0.35, label="50% PI (τ=0.25 to 0.75)"
    )

    # Median line
    ax1.plot(horizons, pooled_q[:, 2], color=PALETTE[0], linewidth=2.0, label="Median Forecast (τ=0.50)")

    # Ground truth
    ax1.plot(horizons, y_true, "k-o", linewidth=2.0, label="Ground Truth y")

    # Annotate Pinball Loss per tau
    pinball_losses = {}
    for q_idx, tau in enumerate(quantiles):
        err = y_true - pooled_q[:, q_idx]
        pb = np.where(err >= 0, tau * err, (tau - 1) * err).mean()
        pinball_losses[tau] = float(pb)

    text_str = "Pinball Loss ($L_\\tau$):\n" + "\n".join(
        [f"  τ={tau:.2f}: {pb:.3f}" for tau, pb in pinball_losses.items()]
    )
    ax1.text(
        0.03, 0.95, text_str,
        transform=ax1.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        fontsize=8.5,
        fontfamily="monospace"
    )

    ax1.set_xlabel("Forecast Horizon (5-min steps)")
    ax1.set_ylabel("Traffic Speed (mph)")
    ax1.set_title("Pooled Predictive Distribution & Quantile Coverage")
    ax1.set_xticks(horizons)
    ax1.legend(loc="lower right", fontsize=8.5)

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig02_ensemble_mechanism.pdf"
    png_path = "reports/figures/fig02_ensemble_mechanism.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
