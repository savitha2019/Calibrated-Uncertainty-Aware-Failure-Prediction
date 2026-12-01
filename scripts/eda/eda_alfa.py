#!/usr/bin/env python3
"""EDA script for ALFA UAV dataset.

Produces:
  1. flights_per_fault.png       – Flights per fault type (bar)
  2. flight_duration.png         – Flight-duration histogram
  3. pre_vs_post_fault.png       – Pre- vs post-fault minutes
  4. telemetry_traces.png        – Example telemetry traces around fault onset (3 flights)
  5. class_balance.png           – Class balance of failure-within-N target
  6. eda_alfa_stats.json         – Per-fault-type counts, positive-rate table
"""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from _style import apply_style, PALETTE, SPLIT_COLORS

apply_style()

FIG_DIR = "reports/figures/eda"
STATS_DIR = "results/metrics"


def main():
    parser = argparse.ArgumentParser(description="ALFA UAV EDA")
    parser.add_argument("--data-dir", default="data/processed/alfa")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    data_dir = args.data_dir

    # ── Load windows.npz ──────────────────────────────────────────────
    d = np.load(os.path.join(data_dir, "windows.npz"), allow_pickle=True)
    x = d["x"]                            # (N, T, C)
    ttf = d["time_to_failure"]             # (N,)
    flight_ids = d["flight_id"]            # (N,)
    fault_types = d["fault_type"]          # (N,)
    post_fault = d["post_fault"]           # (N,) bool

    # Load channel names
    ch_path = os.path.join(data_dir, "channel_names.json")
    with open(ch_path, "r") as f:
        channel_names = json.load(f)

    unique_flights = np.unique(flight_ids)
    n_flights = len(unique_flights)
    n_windows = len(x)
    window_steps = x.shape[1]

    # ── 1. Flights per fault type ─────────────────────────────────────
    # Get fault type per flight (use first window's fault type)
    flight_fault_map = {}
    for fid in unique_flights:
        idx = np.where(flight_ids == fid)[0][0]
        flight_fault_map[str(fid)] = str(fault_types[idx])

    fault_counts = {}
    for ft in flight_fault_map.values():
        fault_counts[ft] = fault_counts.get(ft, 0) + 1

    fig, ax = plt.subplots(figsize=(8, 5))
    fault_labels = sorted(fault_counts.keys())
    counts = [fault_counts[ft] for ft in fault_labels]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(fault_labels))]
    bars = ax.bar(fault_labels, counts, color=colors, edgecolor="white", linewidth=0.5)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(count), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xlabel("Fault Type")
    ax.set_ylabel("Number of Flights")
    ax.set_title(f"ALFA: Flights per Fault Type (N={n_flights})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "flights_per_fault.png"))
    plt.close(fig)
    print("  ✓ flights_per_fault.png")

    # ── 2. Flight-duration histogram ──────────────────────────────────
    # Duration = number of windows * window_steps * 0.1s (10Hz)
    # But with 50% overlap, effective duration per window = window_steps / 2
    flight_durations = []
    for fid in unique_flights:
        n_win = (flight_ids == fid).sum()
        # With 50% overlap: total time = (n_win * stride + overlap) / sample_rate
        stride = window_steps // 2
        total_steps = n_win * stride + (window_steps - stride)
        duration_s = total_steps * 0.1  # 10 Hz
        flight_durations.append(duration_s / 60.0)  # minutes

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(flight_durations, bins=25, color=PALETTE[1], edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_xlabel("Flight Duration (minutes)")
    ax.set_ylabel("Count")
    ax.set_title(f"ALFA: Flight Duration Distribution (N={n_flights})")
    ax.axvline(np.median(flight_durations), color=PALETTE[6], linestyle="--",
               linewidth=1.5, label=f"Median: {np.median(flight_durations):.1f} min")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "flight_duration.png"))
    plt.close(fig)
    print("  ✓ flight_duration.png")

    # ── 3. Pre- vs post-fault minutes ─────────────────────────────────
    pre_minutes = []
    post_minutes = []
    for fid in unique_flights:
        fmask = flight_ids == fid
        ft = str(fault_types[fmask][0])
        if ft == "none":
            continue  # nominal flights have no fault

        fid_post = post_fault[fmask]
        stride = window_steps // 2
        n_pre = (~fid_post).sum()
        n_post = fid_post.sum()
        pre_minutes.append(n_pre * stride * 0.1 / 60.0)
        post_minutes.append(n_post * stride * 0.1 / 60.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    indices = range(len(pre_minutes))
    ax.bar(indices, pre_minutes, width, label="Pre-Fault", color=PALETTE[2], alpha=0.85)
    ax.bar([i + width for i in indices], post_minutes, width, label="Post-Fault",
           color=PALETTE[6], alpha=0.85)
    ax.set_xlabel("Flight Index (faulty flights only)")
    ax.set_ylabel("Duration (minutes)")
    ax.set_title("ALFA: Pre- vs Post-Fault Duration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pre_vs_post_fault.png"))
    plt.close(fig)
    print("  ✓ pre_vs_post_fault.png")

    # ── 4. Telemetry traces around fault onset (3 flights) ────────────
    # Pick one flight per distinct fault family (excluding 'none')
    fault_families = [ft for ft in sorted(set(fault_types)) if str(ft) != "none"]
    example_flights = []
    for family in fault_families[:3]:
        for fid in unique_flights:
            fmask = flight_ids == fid
            ft = str(fault_types[fmask][0])
            if ft == str(family) and post_fault[fmask].any():
                example_flights.append((str(fid), str(family)))
                break

    if len(example_flights) < 3 and len(fault_families) > 0:
        # pad with more from the same families if needed
        for family in fault_families:
            if len(example_flights) >= 3:
                break
            for fid in unique_flights:
                fmask = flight_ids == fid
                ft = str(fault_types[fmask][0])
                if ft == str(family) and (str(fid), str(family)) not in example_flights:
                    example_flights.append((str(fid), str(family)))
                    break

    n_examples = min(3, len(example_flights))
    if n_examples > 0:
        # Pick 3 representative channels to show
        trace_channels = min(3, x.shape[2])
        ch_indices = [0, min(3, x.shape[2] - 1), min(5, x.shape[2] - 1)]
        ch_names = [channel_names[i] if i < len(channel_names) else f"ch_{i}" for i in ch_indices]

        fig, axes = plt.subplots(n_examples, 1, figsize=(14, 3.5 * n_examples), sharex=False)
        if n_examples == 1:
            axes = [axes]

        for row, (fid, family) in enumerate(example_flights[:n_examples]):
            fmask = flight_ids == fid
            flight_x = x[fmask]  # (n_win, T, C)
            flight_pf = post_fault[fmask]

            # Stitch windows back into continuous signal using first step of each
            n_win = flight_x.shape[0]
            stride = window_steps // 2
            total_steps = n_win * stride + (window_steps - stride)
            signal = np.full((total_steps, x.shape[2]), np.nan, dtype=np.float32)
            for w in range(n_win):
                start = w * stride
                signal[start:start + window_steps] = flight_x[w]

            t = np.arange(total_steps) * 0.1  # seconds

            ax = axes[row]
            for ci, ch_idx in enumerate(ch_indices):
                if ch_idx < signal.shape[1]:
                    ax.plot(t, signal[:, ch_idx], linewidth=0.8, label=ch_names[ci],
                            color=PALETTE[ci])

            # Mark fault onset
            fault_start_win = np.argmax(flight_pf) if flight_pf.any() else None
            if fault_start_win is not None:
                fault_t = fault_start_win * stride * 0.1
                ax.axvline(fault_t, color=PALETTE[6], linestyle="--", linewidth=1.5,
                           label="Fault Onset")

            ax.set_ylabel("Sensor Value")
            ax.set_title(f"Flight {fid} — {family} fault")
            ax.legend(loc="upper right", ncol=4, fontsize=8)

        axes[-1].set_xlabel("Time (seconds)")
        fig.suptitle("ALFA: Example Telemetry Traces Around Fault Onset", fontsize=13, y=1.01)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "telemetry_traces.png"))
        plt.close(fig)
        print("  ✓ telemetry_traces.png")
    else:
        print("  ⚠ No faulty flights found for telemetry_traces.png")

    # ── 5. Class balance of failure-within-N target ───────────────────
    horizons = [30, 50, 80]

    fig, axes = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 5))

    positive_rates = {}
    for i, N in enumerate(horizons):
        # failure-within-N: ttf > 0 and ttf <= N * 0.1 seconds
        # N is in steps (10Hz), so N steps = N * 0.1 seconds
        positive = ((ttf > 0) & (ttf <= N * 0.1) & np.isfinite(ttf)).sum()
        total = np.isfinite(ttf).sum() + (ttf == np.inf).sum()
        negative = total - positive
        pos_rate = positive / total * 100 if total > 0 else 0

        positive_rates[f"horizon_{N}"] = {
            "positive": int(positive),
            "negative": int(negative),
            "total": int(total),
            "positive_rate_pct": float(pos_rate),
        }

        axes[i].bar(["Positive\n(failure)", "Negative\n(safe)"],
                    [positive, negative],
                    color=[PALETTE[6], PALETTE[2]], edgecolor="white")
        axes[i].set_title(f"N = {N} steps ({N * 0.1:.0f}s)")
        axes[i].set_ylabel("Window Count")
        axes[i].text(0, positive + total * 0.01, f"{pos_rate:.1f}%", ha="center", fontsize=10)

    fig.suptitle("ALFA: Class Balance — Failure-within-N Target", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "class_balance.png"))
    plt.close(fig)
    print("  ✓ class_balance.png")

    # ── 6. Stats JSON ─────────────────────────────────────────────────
    stats = {
        "dataset": "alfa",
        "n_flights": int(n_flights),
        "n_windows": int(n_windows),
        "n_channels": int(x.shape[2]),
        "window_steps": int(window_steps),
        "per_fault_type_counts": {str(k): int(v) for k, v in fault_counts.items()},
        "positive_rate_table": positive_rates,
    }

    stats_path = os.path.join(STATS_DIR, "eda_alfa_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ eda_alfa_stats.json")

    print(f"\nAll ALFA EDA outputs saved to {FIG_DIR}/ and {STATS_DIR}/")


if __name__ == "__main__":
    main()
