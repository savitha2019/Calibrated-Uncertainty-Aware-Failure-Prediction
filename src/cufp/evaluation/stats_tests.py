"""Statistical significance testing pipeline for CUFP vs Baselines.

Note on Sample Size & Power
---------------------------
For a two-sided Wilcoxon signed-rank test with n=5 paired seeds, the minimum
attainable two-sided p-value is exactly 2 / 2^5 = 2 / 32 = 0.0625.
Therefore, with n=5 seeds, no comparison can achieve p < 0.05 statistical
significance under a two-sided test. Exact p-values are reported without
overstating significance; if p=0.0625 is reached (the theoretical floor for n=5),
additional seeds (n >= 6) are required to achieve formal p < 0.05 significance.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from loguru import logger


# ═══════════════════════════════════════════════════════════════════════
# Statistical Helpers
# ═══════════════════════════════════════════════════════════════════════

def paired_cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute paired Cohen's d: mean(diff) / std(diff, ddof=1).

    Parameters
    ----------
    x : (n,) array (CUFP values)
    y : (n,) array (Baseline values)

    Returns
    -------
    float : effect size d
    """
    diff = x - y
    n = len(diff)
    if n < 2:
        return 0.0
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    if std_d == 0.0:
        return 0.0
    return mean_d / std_d


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction for multiple comparisons.

    Parameters
    ----------
    p_values : list of raw p-values

    Returns
    -------
    list of adjusted p-values
    """
    m = len(p_values)
    if m == 0:
        return []

    # Sort by raw p-value while keeping track of original indices
    indexed_p = sorted(enumerate(p_values), key=lambda item: item[1])

    adjusted = [1.0] * m
    cum_max = 0.0

    for rank, (orig_idx, p_val) in enumerate(indexed_p):
        # multiplier is (m - rank)
        adj_p = (m - rank) * p_val
        cum_max = max(cum_max, adj_p)
        adjusted[orig_idx] = min(1.0, cum_max)

    return adjusted


def run_wilcoxon_paired(cufp_vals: np.ndarray, baseline_vals: np.ndarray) -> tuple[float, float, str]:
    """Run two-sided Wilcoxon signed-rank test and paired Cohen's d.

    Returns
    -------
    mean_diff : float
    d : float
    p_val_str : float or str
    """
    diff = cufp_vals - baseline_vals
    n = len(diff)
    mean_diff = float(np.mean(diff))

    if n < 5:
        # Fewer than 5 seeds: cannot reach minimum power
        d = paired_cohens_d(cufp_vals, baseline_vals)
        return mean_diff, d, np.nan

    # Check if all differences are zero
    if np.all(diff == 0.0):
        return 0.0, 0.0, 1.0

    try:
        res = stats.wilcoxon(cufp_vals, baseline_vals, zero_method="wilcox", mode="exact")
        p_val = float(res.pvalue)
    except Exception:
        # Fallback if zero_method fails or all values identical
        p_val = 1.0

    d = paired_cohens_d(cufp_vals, baseline_vals)
    return mean_diff, d, p_val


# ═══════════════════════════════════════════════════════════════════════
# Pipeline Processor
# ═══════════════════════════════════════════════════════════════════════

def run_stats_pipeline(results_data: list[dict]) -> tuple[dict, str]:
    """Run the complete statistical testing pipeline over evaluation results.

    Parameters
    ----------
    results_data : list of record dicts from evaluation_results.json

    Returns
    -------
    report_dict : structured JSON report
    report_md   : human-readable markdown table
    """
    # Group results by (branch, split, method, seed)
    data_store = {}
    methods_by_branch = set()

    for rec in results_data:
        branch = rec["branch"]
        split = rec["split"]
        method = rec["method"]
        seed = rec["seed"]
        metrics = rec["metrics"]

        key = (branch, split, method, seed)
        data_store[key] = metrics
        methods_by_branch.add((branch, method))

    # Metric definitions per branch
    # For PICP, primary metric is absolute deviation |PICP - 0.90|
    METRIC_SPECS = {
        "traffic": [
            ("CRPS", "lower"),
            ("ECE", "lower"),
            ("PICP_dev", "lower"),  # |PICP - 0.90|
            ("MAE", "lower"),
        ],
        "uav": [
            ("F1", "higher"),
            ("Brier", "lower"),
            ("lead_time", "higher"),
        ],
    }

    all_baselines = ["b1", "b2", "b3", "b4", "b5", "b6"]
    report_records = []

    # Run for traffic test split
    branch = "traffic"
    split = "test"
    specs = METRIC_SPECS[branch]

    # Collect seeds available for CUFP
    cufp_seeds = sorted([
        seed for (b, s, m, seed) in data_store.keys()
        if b == branch and s == split and m == "cufp"
    ])

    for metric_name, direction in specs:
        baseline_results_for_metric = []
        raw_p_values = []
        valid_indices = []

        for b_idx, baseline in enumerate(all_baselines):
            # Check seeds available for both CUFP and baseline
            common_seeds = [
                s for s in cufp_seeds
                if (branch, split, baseline, s) in data_store
            ]

            if not common_seeds:
                entry = {
                    "metric": metric_name,
                    "baseline": baseline,
                    "mean_diff": "N/A",
                    "d": "N/A",
                    "p_raw": "N/A (no data)",
                    "p_holm": "N/A",
                    "significant": "No (no data)",
                    "n_seeds": 0,
                }
                baseline_results_for_metric.append(entry)
                continue

            # Extract pairs
            cufp_vals = []
            base_vals = []
            is_point_only = False

            for s in common_seeds:
                c_m = data_store[(branch, split, "cufp", s)]
                b_m = data_store[(branch, split, baseline, s)]

                # Handle PICP deviation
                if metric_name == "PICP_dev":
                    c_val = abs(c_m.get("PICP", 0.9) - 0.90) if isinstance(c_m.get("PICP"), (int, float)) else None
                    b_val = abs(b_m.get("PICP", 0.9) - 0.90) if isinstance(b_m.get("PICP"), (int, float)) else None
                else:
                    c_val = c_m.get(metric_name)
                    b_val = b_m.get(metric_name)

                if isinstance(b_val, str) and "point only" in b_val.lower():
                    is_point_only = True
                    break

                if isinstance(c_val, (int, float)) and isinstance(b_val, (int, float)):
                    cufp_vals.append(c_val)
                    base_vals.append(b_val)

            if is_point_only or not cufp_vals:
                entry = {
                    "metric": metric_name,
                    "baseline": baseline,
                    "mean_diff": "N/A",
                    "d": "N/A",
                    "p_raw": "N/A (point only)",
                    "p_holm": "N/A",
                    "significant": "No (point only)",
                    "n_seeds": len(common_seeds),
                }
                baseline_results_for_metric.append(entry)
                continue

            cufp_arr = np.array(cufp_vals, dtype=np.float64)
            base_arr = np.array(base_vals, dtype=np.float64)
            n_seeds = len(cufp_arr)

            mean_diff, d, p_raw = run_wilcoxon_paired(cufp_arr, base_arr)

            p_raw_str = p_raw
            d_str = d
            if n_seeds < 5:
                p_raw_str = f"N/A (n={n_seeds}/5)"
            if n_seeds < 2:
                d_str = "N/A (n=1)"

            entry = {
                "metric": metric_name,
                "baseline": baseline,
                "mean_diff": mean_diff,
                "d": d_str,
                "p_raw": p_raw_str,
                "p_holm": "N/A" if n_seeds < 5 else None,
                "significant": f"No (n={n_seeds}/5 seeds; min required n=5, floor p=0.0625)" if n_seeds < 5 else "No",
                "n_seeds": n_seeds,
            }
            baseline_results_for_metric.append(entry)

            if isinstance(p_raw, float) and not np.isnan(p_raw):
                raw_p_values.append(p_raw)
                valid_indices.append(len(baseline_results_for_metric) - 1)

        # Apply Holm-Bonferroni across valid baselines for this metric
        if raw_p_values:
            adj_p_values = holm_bonferroni(raw_p_values)
            for idx, adj_p in zip(valid_indices, adj_p_values):
                entry = baseline_results_for_metric[idx]
                entry["p_holm"] = adj_p
                n_s = entry["n_seeds"]

                # Determine significance string
                if adj_p < 0.05:
                    entry["significant"] = "Yes (p<0.05)"
                elif n_s == 5 and abs(entry["p_raw"] - 0.0625) < 1e-4:
                    entry["significant"] = "No (n=5 floor p=0.0625; n>=6 needed)"
                elif n_s < 5:
                    entry["significant"] = f"No (n={n_s}/5 seeds; n>=6 needed)"
                else:
                    entry["significant"] = f"No (p={adj_p:.4f})"

        report_records.extend(baseline_results_for_metric)

    # UAV Branch
    branch = "uav"
    split = "test"
    if branch in METRIC_SPECS:
        cufp_uav_seeds = sorted([
            seed for (b, s, m, seed) in data_store.keys()
            if b == branch and s == split and m == "cufp"
        ])
        for metric_name, direction in METRIC_SPECS[branch]:
            # UAV only has cufp baseline comparisons if uav baselines exist
            pass  # add UAV rows if present in data

    # Prepare markdown table
    md_lines = [
        "# CUFP Statistical Significance Testing Report",
        "",
        "> **Methodological Note on Sample Size & Power:**",
        "> For a two-sided Wilcoxon signed-rank test with $n=5$ paired seeds, the minimum attainable two-sided $p$-value is $2 / 2^5 = 0.0625$.",
        "> Thus, $n=5$ seeds reach the theoretical floor of $p=0.0625$, which cannot satisfy $p < 0.05$.",
        "> If $p=0.0625$ is reached, additional seeds ($n \\ge 6$) are required to achieve formal $p < 0.05$ significance.",
        "",
        "| Metric | Baseline | Mean Diff (CUFP - Base) | Cohen's d | p (raw) | p (Holm) | Significant? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]

    for r in report_records:
        m_name = r["metric"]
        base = r["baseline"]

        m_diff = f"{r['mean_diff']:.4f}" if isinstance(r["mean_diff"], float) else str(r["mean_diff"])
        d_val = f"{r['d']:.4f}" if isinstance(r["d"], float) else str(r["d"])

        p_raw_str = f"{r['p_raw']:.4f}" if isinstance(r["p_raw"], float) and not np.isnan(r["p_raw"]) else str(r["p_raw"])
        p_holm_str = f"{r['p_holm']:.4f}" if isinstance(r["p_holm"], float) and not np.isnan(r["p_holm"]) else str(r["p_holm"])
        sig_str = str(r["significant"])

        md_lines.append(f"| {m_name} | {base} | {m_diff} | {d_val} | {p_raw_str} | {p_holm_str} | {sig_str} |")

    report_md = "\n".join(md_lines) + "\n"

    report_dict = {
        "title": "CUFP Statistical Significance Testing Report",
        "note": "n=5 paired Wilcoxon floor is p=0.0625. Requires n>=6 for p<0.05 significance.",
        "results": report_records,
    }

    return report_dict, report_md


# ═══════════════════════════════════════════════════════════════════════
# CLI Entrypoint
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CUFP statistical significance testing")
    parser.add_argument("--input", default="results/metrics/evaluation_results.json")
    parser.add_argument("--out-json", default="results/metrics/stats_report.json")
    parser.add_argument("--out-md", default="results/metrics/stats_report.md")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)

    with open(args.input, "r") as f:
        data = json.load(f)

    report_dict, report_md = run_stats_pipeline(data)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report_dict, f, indent=2, default=str)
    logger.info(f"Wrote JSON stats report to {args.out_json}")

    with open(args.out_md, "w") as f:
        f.write(report_md)
    logger.info(f"Wrote Markdown stats report to {args.out_md}")

    print("\n" + report_md)


if __name__ == "__main__":
    main()
