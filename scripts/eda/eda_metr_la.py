#!/usr/bin/env python3
"""EDA script for METR-LA traffic dataset.

Produces:
  1. speed_distribution.png  – Speed distribution overall + per split
  2. missing_rate.png        – Missing-rate per sensor index
  3. seasonality.png         – Mean speed by hour-of-week (daily/weekly)
  4. degree_histogram.png    – Adjacency-degree histogram
  5. speed_strip.png         – 3-day multi-sensor speed strip
  6. eda_metr_la_stats.json  – n_sensors, missing %, split stats, drift check
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from _style import apply_style, PALETTE, SPLIT_COLORS

apply_style()

FIG_DIR = "reports/figures/eda"
STATS_DIR = "results/metrics"


def load_split(dataset_dir, split_name):
    """Load a processed split, returning raw y values and mask."""
    path = os.path.join(dataset_dir, f"{split_name}.npz")
    d = np.load(path)
    return d["y"], d["y_mask"]  # y: (N, H, S), mask: (N, H, S)


def main():
    parser = argparse.ArgumentParser(description="METR-LA EDA")
    parser.add_argument("--data-dir", default="data/processed/metr-la")
    parser.add_argument("--raw-dir", default="data/raw/metr-la")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    data_dir = args.data_dir

    # ── Load all splits ──────────────────────────────────────────────
    splits = {}
    for split_name in ["train", "val", "test"]:
        y, mask = load_split(data_dir, split_name)
        splits[split_name] = {"y": y, "mask": mask}

    # Load graph
    graph = np.load(os.path.join(data_dir, "graph.npz"))
    adj = graph["adj"]
    n_sensors = adj.shape[0]

    # ── 1. Speed distribution overall + per split ─────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    all_speeds = np.concatenate([s["y"].flatten() for s in splits.values()])
    all_speeds = all_speeds[all_speeds > 0]  # exclude missing
    axes[0].hist(all_speeds, bins=80, color=PALETTE[0], alpha=0.8, edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Speed (mph)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Overall Speed Distribution")

    for split_name, color in SPLIT_COLORS.items():
        if split_name not in splits:
            continue
        speeds = splits[split_name]["y"].flatten()
        speeds = speeds[speeds > 0]
        axes[1].hist(speeds, bins=80, alpha=0.5, color=color, label=split_name, edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("Speed (mph)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Speed Distribution per Split")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "speed_distribution.png"))
    plt.close(fig)
    print("  ✓ speed_distribution.png")

    # ── 2. Missing-rate per sensor ────────────────────────────────────
    # mask == True means value was zero (missing)
    train_y = splits["train"]["y"]         # (N, H, S)
    train_mask = splits["train"]["mask"]   # (N, H, S)

    # Missing rate per sensor across all windows and horizons
    missing_per_sensor = train_mask.mean(axis=(0, 1))  # (S,)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(n_sensors), missing_per_sensor * 100, color=PALETTE[1], width=1.0, edgecolor="none")
    ax.set_xlabel("Sensor Index")
    ax.set_ylabel("Missing Rate (%)")
    ax.set_title(f"METR-LA: Missing Rate per Sensor (N={n_sensors})")
    ax.set_xlim(-0.5, n_sensors - 0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "missing_rate.png"))
    plt.close(fig)
    print("  ✓ missing_rate.png")

    # ── 3. Daily/weekly seasonality ───────────────────────────────────
    # Reconstruct a time-series-like signal using the first horizon step
    # across all windows, giving a pseudo-time series of shape (N, S)
    train_speed_ts = train_y[:, 0, :]  # first horizon step, (N, S)
    # METR-LA is 5-min intervals. Assign hour-of-week to each window.
    n_windows = train_speed_ts.shape[0]
    # 12 5-min steps per hour, 24 hours per day, 7 days per week
    steps_per_hour = 12
    hours = np.arange(n_windows) / steps_per_hour
    hour_of_day = (hours % 24).astype(int)
    day_of_week = ((hours // 24) % 7).astype(int)
    hour_of_week = day_of_week * 24 + hour_of_day  # 0..167

    mean_speed = train_speed_ts.mean(axis=1)  # average over all sensors

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # By hour-of-day
    hourly_means = np.zeros(24)
    hourly_stds = np.zeros(24)
    for h in range(24):
        vals = mean_speed[hour_of_day == h]
        vals = vals[vals > 0]
        hourly_means[h] = vals.mean() if len(vals) > 0 else 0
        hourly_stds[h] = vals.std() if len(vals) > 0 else 0

    axes[0].plot(range(24), hourly_means, color=PALETTE[0], linewidth=2)
    axes[0].fill_between(range(24), hourly_means - hourly_stds, hourly_means + hourly_stds,
                         color=PALETTE[0], alpha=0.15)
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Mean Speed (mph)")
    axes[0].set_title("Daily Seasonality")
    axes[0].set_xticks(range(0, 24, 3))

    # By hour-of-week
    how_means = np.zeros(168)
    for h in range(168):
        vals = mean_speed[hour_of_week == h]
        vals = vals[vals > 0]
        how_means[h] = vals.mean() if len(vals) > 0 else 0

    axes[1].plot(range(168), how_means, color=PALETTE[2], linewidth=1)
    for d in range(7):
        axes[1].axvline(d * 24, color="gray", linestyle="--", alpha=0.3, linewidth=0.5)
    axes[1].set_xlabel("Hour of Week")
    axes[1].set_ylabel("Mean Speed (mph)")
    axes[1].set_title("Weekly Seasonality")
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].set_xticks([d * 24 + 12 for d in range(7)])
    axes[1].set_xticklabels(day_labels)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "seasonality.png"))
    plt.close(fig)
    print("  ✓ seasonality.png")

    # ── 4. Adjacency-degree histogram ─────────────────────────────────
    degrees = (adj > 0).sum(axis=1)  # out-degree

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(degrees, bins=range(0, int(degrees.max()) + 2), color=PALETTE[3],
            edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_xlabel("Node Degree")
    ax.set_ylabel("Count")
    ax.set_title(f"Adjacency Degree Histogram (N={n_sensors}, E={(adj > 0).sum()})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "degree_histogram.png"))
    plt.close(fig)
    print("  ✓ degree_histogram.png")

    # ── 5. 3-day multi-sensor speed strip ─────────────────────────────
    # Take first 3 days = 3 * 24 * 12 = 864 windows
    n_3days = min(864, n_windows)
    strip_data = train_speed_ts[:n_3days, :]  # (T, S)
    strip_data = np.where(strip_data > 0, strip_data, np.nan)

    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(strip_data.T, aspect="auto", cmap="RdYlGn",
                   interpolation="nearest", vmin=0, vmax=70)
    ax.set_xlabel("Time Step (5-min intervals)")
    ax.set_ylabel("Sensor Index")
    ax.set_title("METR-LA: 3-Day Speed Strip")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Speed (mph)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "speed_strip.png"))
    plt.close(fig)
    print("  ✓ speed_strip.png")

    # ── 6. Stats JSON ─────────────────────────────────────────────────
    stats = {
        "dataset": "metr-la",
        "n_sensors": int(n_sensors),
        "n_edges": int((adj > 0).sum()),
        "missing_pct_overall": float(np.concatenate(
            [s["mask"].flatten() for s in splits.values()]
        ).mean() * 100),
        "split_boundaries": {
            "train": [0, int(splits["train"]["y"].shape[0])],
            "val":   [int(splits["train"]["y"].shape[0]),
                      int(splits["train"]["y"].shape[0]) + int(splits["val"]["y"].shape[0])],
            "test":  [int(splits["train"]["y"].shape[0]) + int(splits["val"]["y"].shape[0]),
                      int(splits["train"]["y"].shape[0]) + int(splits["val"]["y"].shape[0]) + int(splits["test"]["y"].shape[0])],
        },
        "per_split_stats": {},
    }

    for split_name, sdata in splits.items():
        y = sdata["y"]
        mask = sdata["mask"]
        valid = y[~mask] if mask.dtype == bool else y[mask == 0]
        valid = valid[valid > 0]
        stats["per_split_stats"][split_name] = {
            "n_windows": int(y.shape[0]),
            "mean_speed": float(np.mean(valid)) if len(valid) > 0 else 0.0,
            "std_speed": float(np.std(valid)) if len(valid) > 0 else 0.0,
            "missing_pct": float(mask.mean() * 100),
        }

    # Drift check
    train_mean = stats["per_split_stats"]["train"]["mean_speed"]
    test_mean = stats["per_split_stats"]["test"]["mean_speed"]
    stats["drift_check"] = {
        "train_mean": train_mean,
        "test_mean": test_mean,
        "absolute_drift": abs(train_mean - test_mean),
        "relative_drift_pct": abs(train_mean - test_mean) / train_mean * 100 if train_mean > 0 else 0.0,
    }

    stats_path = os.path.join(STATS_DIR, "eda_metr_la_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ eda_metr_la_stats.json")

    print(f"\nAll METR-LA EDA outputs saved to {FIG_DIR}/ and {STATS_DIR}/")


if __name__ == "__main__":
    main()
