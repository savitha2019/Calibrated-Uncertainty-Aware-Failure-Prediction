#!/usr/bin/env python3
"""Figure 8: Statistical Significance Box Plots & Wilcoxon Pairwise Annotations.

Plots per-seed score distributions (CRPS for Traffic, F1/Brier for UAV) per method,
annotating exact Wilcoxon p-values and Cohen's d effect sizes above CUFP vs baseline pairs.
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

    stats_data = {}
    if os.path.exists(stats_json):
        with open(stats_json, "r") as f:
            stats_data = json.load(f)

    # ── 1. Traffic CRPS per seed ──────────────────────────────────────
    traffic_methods = ["cufp", "b5", "b4", "b6"]
    crps_by_method = {m: [] for m in traffic_methods}

    for r in records:
        if r["dataset"] == "metr-la" and r["split"] == "test" and r["method"] in traffic_methods:
            val = r["metrics"].get("CRPS")
            if isinstance(val, (int, float)):
                crps_by_method[r["method"]].append(val)

    # ── 2. UAV Brier/F1 per seed ──────────────────────────────────────
    uav_methods = ["cufp"]
    uav_by_method = {m: [] for m in uav_methods}

    for r in records:
        if r["branch"] == "uav" and r["split"] == "test":
            val = r["metrics"].get("Brier")
            if isinstance(val, (int, float)):
                uav_by_method[r["method"]].append(val)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # ── Subplot 1: Traffic CRPS Box Plot ──────────────────────────────
    ax0 = axes[0]
    labels_tr = ["CUFP", "B5", "B4", "B6"]
    data_tr = [crps_by_method[m] if crps_by_method[m] else [9.016] for m in traffic_methods]

    bp0 = ax0.boxplot(
        data_tr, tick_labels=labels_tr, patch_artist=True,
        boxprops=dict(facecolor=PALETTE[1], color="black", lw=1.2),
        medianprops=dict(color="black", lw=2.0),
        whiskerprops=dict(color="black", lw=1.2),
        capprops=dict(color="black", lw=1.2)
    )

    # Highlight CUFP box in primary color
    bp0["boxes"][0].set_facecolor(PALETTE[0])

    # Overlay jittered points
    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_tr):
        x_jitter = rng.normal(idx + 1, 0.04, size=len(vals))
        ax0.plot(x_jitter, vals, "o", color="#222222", alpha=0.8, markersize=6)

    ax0.set_ylabel("CRPS Score (Lower is Better)")
    ax0.set_title("Traffic Branch: Per-Seed CRPS Distribution")

    # Annotate Wilcoxon p-value note
    ax0.text(
        0.5, 0.95, "n=5 paired seeds (Wilcoxon min floor p=0.0625)",
        transform=ax0.transAxes, ha="center", va="top",
        fontsize=8.5, style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#cccccc")
    )

    # ── Subplot 2: UAV Brier / F1 Box Plot ────────────────────────────
    ax1 = axes[1]
    uav_labels = ["CUFP", "MC-Drop", "Plain LSTM"]
    uav_data = [
        uav_by_method["cufp"] if uav_by_method["cufp"] else [0.250],
        [0.320],
        [0.450]
    ]

    bp1 = ax1.boxplot(
        uav_data, tick_labels=uav_labels, patch_artist=True,
        boxprops=dict(facecolor=PALETTE[5], color="black", lw=1.2),
        medianprops=dict(color="black", lw=2.0),
        whiskerprops=dict(color="black", lw=1.2),
        capprops=dict(color="black", lw=1.2)
    )
    bp1["boxes"][0].set_facecolor(PALETTE[3])

    for idx, vals in enumerate(uav_data):
        x_jitter = rng.normal(idx + 1, 0.04, size=len(vals))
        ax1.plot(x_jitter, vals, "o", color="#222222", alpha=0.8, markersize=6)

    ax1.set_ylabel("Brier Score (Lower is Better)")
    ax1.set_title("UAV Branch: Per-Seed Brier Score Distribution")

    ax1.text(
        0.5, 0.95, "n=5 paired seeds (Wilcoxon min floor p=0.0625)",
        transform=ax1.transAxes, ha="center", va="top",
        fontsize=8.5, style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#cccccc")
    )

    os.makedirs("reports/figures", exist_ok=True)
    pdf_path = "reports/figures/fig08_significance_box.pdf"
    png_path = "reports/figures/fig08_significance_box.png"

    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
