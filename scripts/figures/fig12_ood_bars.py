#!/usr/bin/env python3
"""Figure 12: Out-of-Distribution (OOD) Zero-Shot Transfer & Calibration Drift.

Grouped bar chart comparing CUFP metrics on METR-LA (Internal Test) vs PEMS-BAY (Zero-Shot OOD Test)
for CRPS, ECE, and PICP, with measured calibration-drift % printed directly on the deltas.
"""

import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eda"))
from _style import apply_style, PALETTE

apply_style()


def main():
    eval_json = "results/metrics/evaluation_results.json"

    if not os.path.exists(eval_json):
        print(f"Missing {eval_json}", file=sys.stderr)
        sys.exit(1)

    with open(eval_json, "r") as f:
        records = json.load(f)

    # Extract CUFP internal vs OOD metrics
    int_rec = [r for r in records if r["method"] == "cufp" and r["split"] == "test" and r["dataset"] == "metr-la"][0]
    ood_rec = [r for r in records if r["method"] == "cufp" and r["split"] == "ood_test" and r["dataset"] == "pems-bay"][0]

    metrics_list = ["CRPS", "ECE", "PICP"]

    int_vals = [int_rec["metrics"][m] for m in metrics_list]
    ood_vals = [ood_rec["metrics"][m] for m in metrics_list]

    # Calibration drift %
    crps_drift = ood_rec["metrics"].get("CRPS_drift_pct", (ood_vals[0] - int_vals[0]) / int_vals[0] * 100)
    ece_drift = ood_rec["metrics"].get("ECE_drift_pct", (ood_vals[1] - int_vals[1]) / int_vals[1] * 100)
    picp_drift = (ood_vals[2] - int_vals[2]) / int_vals[2] * 100

    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = np.arange(len(metrics_list))
    width = 0.32

    rects1 = ax.bar(x - width / 2, int_vals, width, label="METR-LA (Internal Test)", color=PALETTE[0], edgecolor="black", lw=0.8)
    rects2 = ax.bar(x + width / 2, ood_vals, width, label="PEMS-BAY (Zero-Shot OOD Test)", color=PALETTE[7], edgecolor="black", lw=0.8)

    # Values above bars
    for rect in rects1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.1, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.1, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Annotate drift deltas
    drifts = [crps_drift, ece_drift, picp_drift]
    for idx, (rect1, rect2, drift) in enumerate(zip(rects1, rects2, drifts)):
        max_h = max(rect1.get_height(), rect2.get_height())
        drift_str = f"Δ = {drift:+.2f}%"
        ax.text(
            idx, max_h + 0.9, drift_str,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            color="#882255" if drift > 0 and metrics_list[idx] != "PICP" else "#117733",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEEEEE", alpha=0.8, edgecolor="#cccccc")
        )

    ax.set_ylabel("Metric Value")
    ax.set_title("Zero-Shot OOD Transfer (METR-LA -> PEMS-BAY) & Calibration Drift")
    ax.set_xticks(x)
    ax.set_xticklabels(["CRPS Score ↓", "ECE ↓", "PICP Coverage (Target 0.90)"], fontsize=10.5)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_ylim(0, max(int_vals + ood_vals) * 1.3)

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig12_ood_bars.pdf"
    png_path = "reports/figures/fig12_ood_bars.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
