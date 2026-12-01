#!/usr/bin/env python3
"""Figure 1: CUFP System Architecture Diagram.

Draws the dual-branch CUFP architecture (Traffic GAT-LSTM Ensemble + UAV Bayesian LSTM MC-Dropout)
converging into the shared post-hoc calibration layer.
"""

import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eda"))
from _style import apply_style, PALETTE

apply_style()


def draw_box(ax, x, y, width, height, text, facecolor, edgecolor="#333333", boxstyle="round,pad=0.3,rounding_size=0.15"):
    """Draw a rounded rectangle box with centered text."""
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width, height,
        boxstyle=boxstyle,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.2,
        zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=9, fontweight="bold",
        color="#111111",
        zorder=4,
        wrap=True
    )
    return box


def draw_arrow(ax, start, end, label=None, color="#444444", style="->", connectionstyle="arc3,rad=0"):
    """Draw an annotated arrow between two points."""
    ax.annotate(
        label if label else "",
        xy=end, xycoords="data",
        xytext=start, textcoords="data",
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            linewidth=1.5,
            mutation_scale=15,
            connectionstyle=connectionstyle,
        ),
        ha="center", va="center",
        fontsize=8, fontweight="bold", color="#222222",
        zorder=2
    )


def main():
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Column centers
    x_traffic = 2.5
    x_uav = 7.5
    x_center = 5.0

    # Colors
    c_traffic_in = PALETTE[1]   # cyan
    c_traffic_layer = PALETTE[0] # indigo
    c_traffic_out = PALETTE[2]  # teal
    c_uav_in = PALETTE[5]      # sand
    c_uav_layer = PALETTE[7]    # wine
    c_uav_out = PALETTE[6]      # rose
    c_calib = PALETTE[4]        # olive/gold
    c_final = PALETTE[3]        # green

    # Title
    ax.text(
        5.0, 9.6, "CUFP: Calibrated Uncertainty Forecasting Pipeline",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#111111"
    )

    # Branch Titles
    ax.text(
        x_traffic, 8.9, "Branch A: Traffic Forecasting\n(METR-LA / PEMS-BAY)",
        ha="center", va="center", fontsize=11, fontweight="bold", color=PALETTE[0]
    )
    ax.text(
        x_uav, 8.9, "Branch B: UAV Failure Onset\n(ALFA Flight Telemetry)",
        ha="center", va="center", fontsize=11, fontweight="bold", color=PALETTE[7]
    )

    # ── Left Column: Traffic ──────────────────────────────────────────
    draw_box(ax, x_traffic, 8.0, 3.2, 0.7, "METR-LA Sensor Graph\n(N=207 nodes, E=1051 edges)", c_traffic_in)
    draw_arrow(ax, (x_traffic, 7.65), (x_traffic, 7.15))

    draw_box(ax, x_traffic, 6.8, 3.2, 0.7, "GAT Spatial Encoder\n(2 layers, 8 heads)", c_traffic_layer)
    draw_arrow(ax, (x_traffic, 6.45), (x_traffic, 5.95))

    draw_box(ax, x_traffic, 5.6, 3.2, 0.7, "LSTM Temporal Encoder\n(2 layers, 128 hidden)", c_traffic_layer)
    draw_arrow(ax, (x_traffic, 5.25), (x_traffic, 4.75))

    draw_box(ax, x_traffic, 4.4, 3.2, 0.7, "Deep Ensemble Pool\n(M = 5 members)", c_traffic_out)
    draw_arrow(ax, (x_traffic, 4.05), (x_traffic, 3.55))

    draw_box(ax, x_traffic, 3.2, 3.2, 0.7, "5-Quantile Predictive Distribution\ntau in {0.10, 0.25, 0.50, 0.75, 0.90}", c_traffic_out)

    # ── Right Column: UAV ─────────────────────────────────────────────
    draw_box(ax, x_uav, 8.0, 3.2, 0.7, "ALFA UAV Telemetry\n(10 Hz resampled 21-ch)", c_uav_in)
    draw_arrow(ax, (x_uav, 7.65), (x_uav, 7.15))

    draw_box(ax, x_uav, 6.8, 3.2, 0.7, "Bayesian LSTM\n(MC-Dropout p = 0.2)", c_uav_layer)
    draw_arrow(ax, (x_uav, 6.45), (x_uav, 5.95))

    draw_box(ax, x_uav, 5.6, 3.2, 0.7, "Monte Carlo Sampling\n(K = 50 passes)", c_uav_layer)
    draw_arrow(ax, (x_uav, 5.25), (x_uav, 4.75))

    draw_box(ax, x_uav, 4.4, 3.2, 0.7, "Failure-Onset Posterior\nPr(y_fail = 1 | x)", c_uav_out)

    # ── Convergence to Shared Calibration Layer ──────────────────────
    draw_arrow(ax, (x_traffic, 2.85), (x_center - 0.5, 2.05), connectionstyle="arc3,rad=0.15")
    draw_arrow(ax, (x_uav, 4.05), (x_center + 0.5, 2.05), connectionstyle="arc3,rad=-0.15")

    draw_box(
        ax, x_center, 1.7, 5.8, 0.9,
        "Shared Post-Hoc Calibration Layer\n(Isotonic Quantile Remapping + Temperature Scaling)",
        c_calib, edgecolor="#111111"
    )

    # Output Arrow & Final Downstream Targets
    draw_arrow(ax, (x_center, 1.25), (x_center, 0.75), label="Calibrated Risk Intervals")

    draw_box(
        ax, x_center, 0.4, 7.5, 0.7,
        "Objective 2: Risk-Sensitive Decision Policy  /  Objective 3: Federated Fail-Safe",
        c_final, edgecolor="#004411"
    )

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig01_architecture.pdf"
    png_path = "reports/figures/fig01_architecture.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
