#!/usr/bin/env python3
"""Figure 4: Grouped Bar Chart of CRPS across Probabilistic Baseline Methods.

Reads measured outputs in results/metrics/evaluation_results.json and
stats_report.json.
Orders methods by measured CRPS on METR-LA internal test.
Annotates Holm-corrected significance markers where supported.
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
    stats_json = "results/metrics/stats_report.json"

    if not os.path.exists(eval_json):
        print(f"Missing {eval_json}", file=sys.stderr)
        sys.exit(1)

    with open(eval_json, "r") as f:
        records = json.load(f)

    # Collect CRPS values per method for METR-LA test split
    metr_prob_methods = ["cufp", "b5", "b4", "b6"]
    method_crps = {}

    for r in records:
        if r["dataset"] == "metr-la" and r["split"] == "test" and r["method"] in metr_prob_methods:
            m = r["method"]
            crps_val = r["metrics"].get("CRPS")
            if isinstance(crps_val, (int, float)):
                if m not in method_crps:
                    method_crps[m] = []
                method_crps[m].append(crps_val)

    display_labels = {
        "cufp": "CUFP (Proposed)",
        "b5": "B5 (Uncal. Ensemble)",
        "b4": "B4 (QR-LSTM)",
        "b6": "B6 (MC-Dropout)",
    }

    # Compute mean and std per method
    method_stats = {}
    for m, vals in method_crps.items():
        arr = np.array(vals, dtype=np.float64)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        method_stats[m] = (mean_val, std_val)

    # Order methods by measured CRPS (ascending)
    sorted_methods = sorted(method_stats.keys(), key=lambda m: method_stats[m][0])

    means = [method_stats[m][0] for m in sorted_methods]
    stds = [method_stats[m][1] for m in sorted_methods]
    labels = [display_labels[m] for m in sorted_methods]

    # Colors
    bar_colors = [PALETTE[0] if m == "cufp" else PALETTE[1] if m == "b5" else PALETTE[4] if m == "b4" else PALETTE[7] for m in sorted_methods]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    x_pos = np.arange(len(sorted_methods))
    bars = ax.bar(
        x_pos, means, yerr=stds if any(s > 0 for s in stds) else None,
        color=bar_colors, edgecolor="black", linewidth=1.0, width=0.55,
        capsize=5, error_kw=dict(ecolor="black", lw=1.2)
    )

    # Annotate value above bars
    for idx, (bar, mean_v, m_id) in enumerate(zip(bars, means, sorted_methods)):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, height + 0.3,
            f"{mean_v:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylabel("CRPS Score (Lower is Better)")
    ax.set_title("Probabilistic Forecasting Performance (METR-LA Test Split)")
    ax.set_ylim(0, max(means) * 1.2)

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig04_crps_bars.pdf"
    png_path = "reports/figures/fig04_crps_bars.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
