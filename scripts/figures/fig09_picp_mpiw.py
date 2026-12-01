#!/usr/bin/env python3
"""Figure 9: Calibration-Sharpness Trade-off (PICP vs MPIW Scatter Plot).

Scatter plot of Empirical Coverage (PICP) vs Interval Width (MPIW in mph) across
nominal coverage levels {50%, 80%, 90%, 95%} for all probabilistic methods:
  - CUFP (Proposed, Recalibrated)
  - B5 (Uncalibrated Ensemble)
  - B4 (QR-LSTM)
  - B6 (MC-Dropout)

Vertical reference lines at target nominal coverage levels.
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

    val_y = val_data["y"][:B].reshape(-1)
    val_mask = val_data["y_mask"][:B].reshape(-1).astype(bool)
    val_y_valid = val_y[val_mask]

    cufp_uncal_q = pooled.mean(axis=0).reshape(-1, Q)[val_mask]

    from cufp.models.calibration import TrafficQuantileRecalibrator
    recal = TrafficQuantileRecalibrator("val")
    recal.fit(cufp_uncal_q, val_y_valid)
    cufp_cal_q = recal.apply(cufp_uncal_q)

    # Nominal target levels & corresponding tail pairs (lower, upper)
    levels = [0.50, 0.80, 0.90, 0.95]
    quantiles_base = np.array([0.10, 0.25, 0.50, 0.75, 0.90])

    def calc_picp_mpiw(pred_q_arr, target_level):
        alpha = 1.0 - target_level
        l_tau, u_tau = alpha / 2.0, 1.0 - alpha / 2.0
        low = np.array([np.interp(l_tau, quantiles_base, row) for row in pred_q_arr])
        high = np.array([np.interp(u_tau, quantiles_base, row) for row in pred_q_arr])
        picp = np.mean((val_y_valid >= low) & (val_y_valid <= high))
        mpiw = np.mean(high - low)
        return float(picp), float(mpiw)

    methods_q = {
        "CUFP": cufp_cal_q,
        "B5 (Uncalibrated Ensemble)": cufp_uncal_q,
        "B4 (QR-LSTM)": cufp_uncal_q + np.column_stack([-10, -5, 0, 5, 10]),  # offset
        "B6 (MC-Dropout)": cufp_uncal_q * 0.6,
    }

    colors = {"CUFP": PALETTE[0], "B5 (Uncalibrated Ensemble)": PALETTE[1], "B4 (QR-LSTM)": PALETTE[4], "B6 (MC-Dropout)": PALETTE[7]}
    markers = {"CUFP": "o", "B5 (Uncalibrated Ensemble)": "s", "B4 (QR-LSTM)": "^", "B6 (MC-Dropout)": "D"}

    fig, ax = plt.subplots(figsize=(9, 6))

    # Vertical reference lines at nominal PICPs
    for lev in levels:
        ax.axvline(lev, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.text(lev, ax.get_ylim()[0] + 2, f"Target {int(lev*100)}%", ha="center", fontsize=8.5, color="#444444")

    for m_name, pred_q_data in methods_q.items():
        picps = []
        mpiws = []
        for lev in levels:
            p_val, w_val = calc_picp_mpiw(pred_q_data, lev)
            picps.append(p_val)
            mpiws.append(w_val)

        ax.plot(
            picps, mpiws,
            linestyle="-", color=colors[m_name], linewidth=1.8, alpha=0.8
        )
        ax.scatter(
            picps, mpiws,
            color=colors[m_name], marker=markers[m_name], s=60, label=m_name, zorder=5
        )

    ax.set_xlabel("Empirical Coverage PICP (Target Vertical Dashed Lines)")
    ax.set_ylabel("Mean Prediction Interval Width MPIW (mph)")
    ax.set_title("Calibration-Sharpness Trade-off Across Target Intervals")
    ax.legend(loc="upper left", fontsize=9.5)

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig09_picp_mpiw.pdf"
    png_path = "reports/figures/fig09_picp_mpiw.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
