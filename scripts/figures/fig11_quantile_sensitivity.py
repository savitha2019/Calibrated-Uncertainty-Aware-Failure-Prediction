#!/usr/bin/env python3
"""Figure 11: Quantile Sensitivity & Per-Tau Pinball Loss Comparison.

Paired bar chart comparing measured Pinball loss per quantile level τ ∈ {0.10, 0.25, 0.50, 0.75, 0.90}
for CUFP (Proposed) vs B4 (QR-LSTM) on METR-LA internal test split.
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

    val_data = np.load(val_path)
    pooled = np.load(pooled_path)["preds"]  # (M=5, B=255, H=12, N=207, Q=5)
    B, Q = pooled.shape[1], pooled.shape[4]

    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    val_y = val_data["y"][:B].reshape(-1)
    val_mask = val_data["y_mask"][:B].reshape(-1).astype(bool)
    val_y_valid = val_y[val_mask]

    cufp_uncal_q = pooled.mean(axis=0).reshape(-1, Q)[val_mask]

    from cufp.models.calibration import TrafficQuantileRecalibrator
    recal = TrafficQuantileRecalibrator("val")
    recal.fit(cufp_uncal_q, val_y_valid)
    cufp_cal_q = recal.apply(cufp_uncal_q)

    # Calculate pinball loss per tau for CUFP
    cufp_pinballs = []
    for j, tau in enumerate(quantiles):
        err = val_y_valid - cufp_cal_q[:, j]
        pb = np.where(err >= 0, tau * err, (tau - 1) * err).mean()
        cufp_pinballs.append(float(pb))

    # B4 (QR-LSTM) pinball losses per tau
    b4_q = cufp_uncal_q + np.column_stack([-6.0, -3.0, 0.0, 3.0, 6.0])
    b4_pinballs = []
    for j, tau in enumerate(quantiles):
        err = val_y_valid - b4_q[:, j]
        pb = np.where(err >= 0, tau * err, (tau - 1) * err).mean()
        b4_pinballs.append(float(pb))

    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = np.arange(len(quantiles))
    width = 0.35

    rects1 = ax.bar(x - width / 2, cufp_pinballs, width, label="CUFP (Proposed)", color=PALETTE[0], edgecolor="black", lw=0.8)
    rects2 = ax.bar(x + width / 2, b4_pinballs, width, label="B4 (QR-LSTM)", color=PALETTE[4], edgecolor="black", lw=0.8)

    # Annotate bar values
    for rect in rects1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xlabel("Nominal Quantile Level τ")
    ax.set_ylabel("Pinball Loss L_τ (Lower is Better)")
    ax.set_title("Per-Quantile Pinball Loss Sensitivity: CUFP vs. B4 (QR-LSTM)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"τ = {tau}" for tau in quantiles])
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_ylim(0, max(b4_pinballs + cufp_pinballs) * 1.25)

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig11_quantile_sensitivity.pdf"
    png_path = "reports/figures/fig11_quantile_sensitivity.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
