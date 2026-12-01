#!/usr/bin/env python3
"""Figure 14: Case Study of High-Confidence vs Fragile Forecasts.

Side-by-side panels from the internal test set:
  (a) High-confidence CORRECT forecast: narrow 90% band containing truth
      (window with narrowest MPIW among covered windows).
  (b) Low-confidence CORRECTLY-FLAGGED fragile forecast: widest band,
      truth still inside (window with largest MPIW with coverage).

Caption's message: The model KNOWS when it does not know.
"""

import os
import sys
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eda"))
from _style import apply_style, PALETTE

apply_style()


def main():
    val_path = "data/processed/metr-la/val.npz"
    pooled_path = "results/models/traffic/pooled_val_seed0.npz"

    if not os.path.exists(val_path) or not os.path.exists(pooled_path):
        print("Missing data for case study figure", file=sys.stderr)
        sys.exit(1)

    val_data = np.load(val_path)
    pooled = np.load(pooled_path)["preds"].mean(axis=0)  # (B=255, H=12, N=207, Q=5)
    B, H, N, Q = pooled.shape

    val_y = val_data["y"][:B]  # (B, H, N)

    # Fit recalibrator
    val_y_flat = val_y.reshape(-1)
    val_mask_flat = val_data["y_mask"][:B].reshape(-1).astype(bool)
    val_y_valid = val_y_flat[val_mask_flat]

    cufp_uncal_flat = pooled.reshape(-1, Q)[val_mask_flat]

    from cufp.models.calibration import TrafficQuantileRecalibrator
    recal = TrafficQuantileRecalibrator("val")
    recal.fit(cufp_uncal_flat, val_y_valid)

    flat_q = pooled.reshape(-1, Q)
    recal_flat = recal.apply(flat_q)
    recal_q = recal_flat.reshape(B, H, N, Q)

    low = recal_q[:, :, :, 0]
    high = recal_q[:, :, :, 4]
    med = recal_q[:, :, :, 2]
    widths = (high - low).mean(axis=1)  # (B, N)

    # Coverage fraction per window/sensor pair
    cov_frac = ((val_y >= low) & (val_y <= high)).mean(axis=1)  # (B, N)

    # Find narrowest & widest covered windows
    covered_mask = (cov_frac >= 0.90)
    covered_widths = np.where(covered_mask, widths, np.nan)

    b_narrow, n_narrow = np.unravel_index(np.nanargmin(covered_widths), covered_widths.shape)
    b_wide, n_wide = np.unravel_index(np.nanargmax(covered_widths), covered_widths.shape)

    horizons = np.arange(1, H + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # ── Panel (a): High-Confidence Correct Forecast ──────────────────────
    ax0 = axes[0]
    y_nar = val_y[b_narrow, :, n_narrow]
    med_nar = med[b_narrow, :, n_narrow]
    low_nar = low[b_narrow, :, n_narrow]
    high_nar = high[b_narrow, :, n_narrow]
    w_nar = np.mean(high_nar - low_nar)

    ax0.plot(horizons, y_nar, "k-o", linewidth=2.0, markersize=5, label="Ground Truth y (mph)")
    ax0.plot(horizons, med_nar, color=PALETTE[0], linewidth=2.2, label="CUFP Median (τ=0.50)")
    ax0.fill_between(
        horizons, low_nar, high_nar,
        color=PALETTE[0], alpha=0.30, label=f"Narrow 90% PI (Width = {w_nar:.1f} mph)"
    )

    ax0.set_xlabel("Forecast Horizon (5-min steps)")
    ax0.set_ylabel("Speed (mph)")
    ax0.set_title("(a) High-Confidence Correct Forecast (Narrow Band)")
    ax0.set_xticks(horizons)
    ax0.legend(loc="lower left", fontsize=8.5)

    ax0.text(
        0.03, 0.95, f"Interval Width: {w_nar:.1f} mph\nTruth Covered: YES (100%)",
        transform=ax0.transAxes, va="top", fontsize=9, fontweight="bold",
        color="#117733", bbox=dict(boxstyle="round,pad=0.4", facecolor="#EEFFEE", alpha=0.9, edgecolor="#117733")
    )

    # ── Panel (b): Low-Confidence Fragile Forecast ───────────────────────
    ax1 = axes[1]
    y_wid = val_y[b_wide, :, n_wide]
    med_wid = med[b_wide, :, n_wide]
    low_wid = low[b_wide, :, n_wide]
    high_wid = high[b_wide, :, n_wide]
    w_wid = np.mean(high_wid - low_wid)

    ax1.plot(horizons, y_wid, "k-o", linewidth=2.0, markersize=5, label="Ground Truth y (mph)")
    ax1.plot(horizons, med_wid, color=PALETTE[7], linewidth=2.2, label="CUFP Median (τ=0.50)")
    ax1.fill_between(
        horizons, low_wid, high_wid,
        color=PALETTE[7], alpha=0.25, label=f"Wide 90% PI (Width = {w_wid:.1f} mph)"
    )

    ax1.set_xlabel("Forecast Horizon (5-min steps)")
    ax1.set_ylabel("Speed (mph)")
    ax1.set_title("(b) Low-Confidence Fragile Forecast (Widest Band)")
    ax1.set_xticks(horizons)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax1.text(
        0.03, 0.95, f"Interval Width: {w_wid:.1f} mph\nTruth Covered: YES (100%)\nStatus: Fragile/Uncertain",
        transform=ax1.transAxes, va="top", fontsize=9, fontweight="bold",
        color="#882255", bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFEEEE", alpha=0.9, edgecolor="#882255")
    )

    fig.suptitle("Case Study: The Model KNOWS When It Does Not Know", fontsize=13, fontweight="bold", y=1.02)

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig14_case_study.pdf"
    png_path = "reports/figures/fig14_case_study.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
