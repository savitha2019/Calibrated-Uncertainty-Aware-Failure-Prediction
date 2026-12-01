#!/usr/bin/env python3
"""EDA script for PEMS-BAY traffic dataset (OOD holdout).

READ-ONLY analysis. Every figure carries a bold banner:
  "OOD TEST SET – inspected post-hoc only"

Produces:
  1. pems_sensor_count.png          – Sensor count comparison
  2. pems_speed_distribution.png    – Speed distribution overlay vs METR-LA
  3. pems_missing_rate.png          – Missing rate
  4. eda_pems_bay_stats.json        – Sensor count, speed stats, missing rate
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from _style import apply_style, PALETTE

apply_style()

FIG_DIR = "reports/figures/eda"
STATS_DIR = "results/metrics"

OOD_BANNER = "OOD TEST SET – inspected post-hoc only"


def add_ood_banner(fig):
    """Add a prominent OOD banner at the top of a figure."""
    fig.text(0.5, 0.98, OOD_BANNER,
             ha="center", va="top",
             fontsize=12, fontweight="bold",
             color="white",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#882255", alpha=0.9))


def main():
    parser = argparse.ArgumentParser(description="PEMS-BAY EDA (OOD holdout)")
    parser.add_argument("--pems-dir", default="data/processed/pems-bay")
    parser.add_argument("--metr-dir", default="data/processed/metr-la")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    # ── Load PEMS-BAY test data ───────────────────────────────────────
    pems = np.load(os.path.join(args.pems_dir, "test.npz"))
    pems_y = pems["y"]          # (N, H, S)
    pems_mask = pems["y_mask"]  # (N, H, S)
    n_sensors_pems = pems_y.shape[2]

    # ── Load METR-LA train data for overlay ───────────────────────────
    metr_train = np.load(os.path.join(args.metr_dir, "train.npz"))
    metr_y = metr_train["y"]
    metr_mask = metr_train["y_mask"]
    n_sensors_metr = metr_y.shape[2]

    # ── 1. Sensor count comparison ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(["METR-LA\n(train)", "PEMS-BAY\n(OOD test)"],
                  [n_sensors_metr, n_sensors_pems],
                  color=[PALETTE[0], PALETTE[7]], edgecolor="white", linewidth=0.5)
    for bar, count in zip(bars, [n_sensors_metr, n_sensors_pems]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(count), ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Sensors")
    ax.set_title("Sensor Count: METR-LA vs PEMS-BAY")
    add_ood_banner(fig)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "pems_sensor_count.png"))
    plt.close(fig)
    print("  ✓ pems_sensor_count.png")

    # ── 2. Speed distribution overlay ─────────────────────────────────
    pems_speeds = pems_y.flatten()
    pems_speeds = pems_speeds[pems_speeds > 0]

    metr_speeds = metr_y.flatten()
    metr_speeds = metr_speeds[metr_speeds > 0]

    # Subsample for efficiency
    rng = np.random.default_rng(42)
    if len(pems_speeds) > 500_000:
        pems_speeds = rng.choice(pems_speeds, 500_000, replace=False)
    if len(metr_speeds) > 500_000:
        metr_speeds = rng.choice(metr_speeds, 500_000, replace=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, 90, 120)
    ax.hist(metr_speeds, bins=bins, alpha=0.6, color=PALETTE[0], label="METR-LA (train)",
            density=True, edgecolor="white", linewidth=0.2)
    ax.hist(pems_speeds, bins=bins, alpha=0.6, color=PALETTE[7], label="PEMS-BAY (OOD test)",
            density=True, edgecolor="white", linewidth=0.2)
    ax.set_xlabel("Speed (mph)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution Shift: METR-LA vs PEMS-BAY")
    ax.legend()

    # Annotate the shift
    metr_mean = float(np.mean(metr_speeds))
    pems_mean = float(np.mean(pems_speeds))
    ax.axvline(metr_mean, color=PALETTE[0], linestyle="--", linewidth=1.5, alpha=0.8)
    ax.axvline(pems_mean, color=PALETTE[7], linestyle="--", linewidth=1.5, alpha=0.8)
    ax.text(metr_mean, ax.get_ylim()[1] * 0.85, f"μ={metr_mean:.1f}",
            color=PALETTE[0], fontsize=9, ha="center")
    ax.text(pems_mean, ax.get_ylim()[1] * 0.75, f"μ={pems_mean:.1f}",
            color=PALETTE[7], fontsize=9, ha="center")

    add_ood_banner(fig)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "pems_speed_distribution.png"))
    plt.close(fig)
    print("  ✓ pems_speed_distribution.png")

    # ── 3. Missing rate ───────────────────────────────────────────────
    pems_missing_per_sensor = pems_mask.mean(axis=(0, 1))

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.bar(range(n_sensors_pems), pems_missing_per_sensor * 100,
           color=PALETTE[7], width=1.0, edgecolor="none", alpha=0.85)
    ax.set_xlabel("Sensor Index")
    ax.set_ylabel("Missing Rate (%)")
    ax.set_title(f"PEMS-BAY: Missing Rate per Sensor (N={n_sensors_pems})")
    ax.set_xlim(-0.5, n_sensors_pems - 0.5)
    add_ood_banner(fig)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "pems_missing_rate.png"))
    plt.close(fig)
    print("  ✓ pems_missing_rate.png")

    # ── 4. Stats JSON ─────────────────────────────────────────────────
    pems_all_valid = pems_y.flatten()
    pems_all_valid = pems_all_valid[pems_all_valid > 0]

    stats = {
        "dataset": "pems-bay",
        "note": "OOD holdout — analysis of inputs only, no model fitted",
        "n_sensors": int(n_sensors_pems),
        "n_windows": int(pems_y.shape[0]),
        "missing_pct": float(pems_mask.mean() * 100),
        "speed_mean": float(np.mean(pems_all_valid)),
        "speed_std": float(np.std(pems_all_valid)),
        "speed_median": float(np.median(pems_all_valid)),
        "metr_la_comparison": {
            "metr_la_train_mean": float(metr_mean),
            "pems_bay_mean": float(pems_mean),
            "distribution_shift_mph": float(abs(pems_mean - metr_mean)),
        },
    }

    stats_path = os.path.join(STATS_DIR, "eda_pems_bay_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ eda_pems_bay_stats.json")

    print(f"\nAll PEMS-BAY EDA outputs saved to {FIG_DIR}/ and {STATS_DIR}/")


if __name__ == "__main__":
    main()
