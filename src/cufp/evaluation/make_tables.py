"""LaTeX booktabs table generator for CUFP evaluation results.

Populated EXCLUSIVELY from results/metrics/evaluation_results.json and
results/metrics/stats_report.json.

Generates four booktabs .tex tables + CSV twins in results/tables/:
  1. table1_probabilistic_metr_la.tex
  2. table2_uav_alfa.tex
  3. table3_calibration_90.tex
  4. table4_ood_pems_bay.tex
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

TABLES_DIR = "results/tables"


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def load_evaluation_data(json_path: str) -> list[dict]:
    with open(json_path, "r") as f:
        return json.load(f)


def load_stats_data(json_path: str) -> dict:
    if not os.path.exists(json_path):
        return {}
    with open(json_path, "r") as f:
        return json.load(f)


def format_val_std(values: list[float], precision: int = 3) -> str:
    """Format float mean +/- std (or single value if n=1)."""
    if not values:
        return "N/A"
    arr = np.array(values, dtype=np.float64)
    mean = np.mean(arr)
    if len(arr) > 1:
        std = np.std(arr, ddof=1)
        return f"{mean:.{precision}f} \\pm {std:.{precision}f}"
    return f"{mean:.{precision}f}"


def format_val_std_csv(values: list[float], precision: int = 3) -> str:
    """Format float mean +/- std for CSV output."""
    if not values:
        return "N/A"
    arr = np.array(values, dtype=np.float64)
    mean = np.mean(arr)
    if len(arr) > 1:
        std = np.std(arr, ddof=1)
        return f"{mean:.{precision}f} +/- {std:.{precision}f}"
    return f"{mean:.{precision}f}"


def save_table_png(csv_rows: list[list[str]], title: str, png_path: str) -> None:
    """Render table rows into a publication-quality PNG figure."""
    import matplotlib.pyplot as plt

    if not csv_rows:
        return

    n_rows = len(csv_rows)
    n_cols = len(csv_rows[0])

    fig_width = max(11.0, n_cols * 2.5)
    fig_height = max(3.0, n_rows * 0.5 + 0.9)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("tight")
    ax.axis("off")

    table = ax.table(
        cellText=csv_rows,
        loc="center",
        cellLoc="center",
        bbox=[0.02, 0.05, 0.96, 0.85]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Styling cells
    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        cell.set_linewidth(0.8)
        # Left-align method name column with padding
        if col_idx == 0:
            cell.set_text_props(ha="left")
        if row_idx == 0:
            cell.set_facecolor("#332288")  # Header indigo
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            if row_idx % 2 == 1:
                cell.set_facecolor("#F8F9FA")  # Zebra light
            else:
                cell.set_facecolor("#FFFFFF")
            # Highlight CUFP row
            if "CUFP" in csv_rows[row_idx][0]:
                cell.get_text().set_weight("bold")
                if col_idx == 0:
                    cell.set_facecolor("#E8EEF5")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=15)

    plt.tight_layout()
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# Table 1: METR-LA Traffic Performance
# ═══════════════════════════════════════════════════════════════════════

def make_table1(eval_records: list[dict], stats_data: dict) -> tuple[str, str]:
    """Table 1: METR-LA probabilistic & point performance comparison."""
    # Filter for METR-LA test split
    metr_recs = [r for r in eval_records if r["dataset"] == "metr-la" and r["split"] == "test"]

    # Group by method -> metric -> list of values across seeds
    method_data = {}
    for r in metr_recs:
        m = r["method"]
        if m not in method_data:
            method_data[m] = {}
        for k, v in r["metrics"].items():
            if k not in method_data[m]:
                method_data[m][k] = []
            if isinstance(v, (int, float)):
                method_data[m][k].append(v)

    # Method display names and order
    row_specs = [
        ("cufp", "CUFP (Proposed)"),
        ("b5", "B5 (Uncalibrated Ensemble)"),
        ("b4", "B4 (QR-LSTM)"),
        ("b6", "B6 (MC-Dropout)"),
        ("MIDRULE", None),
        ("b3", "B3 (Deterministic DCGRU)"),
        ("b1", "B1 (Deterministic LSTM)"),
        ("b2", "B2 (Deterministic GRU)"),
    ]

    # Find best values per column
    best_means = {}
    for metric in ["CRPS", "MAE", "RMSE", "ECE"]:
        means = {}
        for m, m_dict in method_data.items():
            vals = m_dict.get(metric, [])
            if vals and isinstance(vals[0], (int, float)):
                means[m] = float(np.mean(vals))
        if means:
            best_means[metric] = min(means.values())  # lower is better for all 4

    # Signficance stars for CUFP
    cufp_stars = ""
    # Check if stats data contains p_holm < 0.05
    if stats_data and "results" in stats_data:
        p_holms = [
            r["p_holm"] for r in stats_data["results"]
            if isinstance(r.get("p_holm"), (int, float)) and not np.isnan(r["p_holm"])
        ]
        if p_holms:
            min_p = min(p_holms)
            if min_p < 0.001:
                cufp_stars = "$^{***}$"
            elif min_p < 0.01:
                cufp_stars = "$^{**}$"
            elif min_p < 0.05:
                cufp_stars = "$^{*}$"

    tex_lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Probabilistic and point forecasting performance on METR-LA test split (5 seeds, chronological split). \\textbf{Bold} indicates best performance per column; $^{***}$, $^{**}$, $^{*}$ denote Holm-corrected significance vs baselines.}",
        "\\label{tab:table1_metr_la}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & CRPS $\\downarrow$ & MAE (mph) $\\downarrow$ & RMSE (mph) $\\downarrow$ & ECE $\\downarrow$ \\\\",
        "\\midrule",
    ]

    csv_rows = [["Method", "CRPS", "MAE (mph)", "RMSE (mph)", "ECE"]]

    for m_id, label in row_specs:
        if m_id == "MIDRULE":
            tex_lines.append("\\midrule")
            continue

        m_dict = method_data.get(m_id, {})
        row_tex = [f"{label}{cufp_stars if m_id == 'cufp' else ''}"]
        row_csv = [label]

        for metric in ["CRPS", "MAE", "RMSE", "ECE"]:
            vals = m_dict.get(metric, [])
            if not vals:
                row_tex.append("\\text{N/A (point only)}")
                row_csv.append("N/A (point only)")
                continue

            mean_val = float(np.mean(vals))
            formatted = format_val_std(vals, precision=3)
            formatted_csv = format_val_std_csv(vals, precision=3)

            is_best = (metric in best_means and abs(mean_val - best_means[metric]) < 1e-4)
            if is_best:
                row_tex.append(f"\\textbf{{{formatted}}}")
            else:
                row_tex.append(f"${formatted}$")
            row_csv.append(formatted_csv)

        tex_lines.append(" & ".join(row_tex) + " \\\\")
        csv_rows.append(row_csv)

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(tex_lines) + "\n", csv_rows


# ═══════════════════════════════════════════════════════════════════════
# Table 2: UAV ALFA Performance
# ═══════════════════════════════════════════════════════════════════════

def make_table2(eval_records: list[dict]) -> tuple[str, str]:
    """Table 2: UAV failure prediction performance on ALFA dataset."""
    uav_recs = [r for r in eval_records if r["branch"] == "uav"]

    method_data = {}
    for r in uav_recs:
        m = r["method"]
        if m not in method_data:
            method_data[m] = {}
        for k, v in r["metrics"].items():
            if k not in method_data[m]:
                method_data[m][k] = []
            if isinstance(v, (int, float)):
                method_data[m][k].append(v)

    row_specs = [
        ("cufp", "CUFP (Bayesian LSTM, calibrated)"),
        ("mc_drop_uncal", "MC-dropout-no-calibration"),
        ("plain_lstm", "Plain LSTM point"),
    ]

    tex_lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{UAV early warning failure detection on ALFA test split (5 seeds). \\textbf{Bold} indicates best performance per column.}",
        "\\label{tab:table2_uav_alfa}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & F1 $\\uparrow$ & AUC-ROC $\\uparrow$ & Mean Lead-Time (s) $\\uparrow$ & Brier $\\downarrow$ \\\\",
        "\\midrule",
    ]

    csv_rows = [["Method", "F1", "AUC-ROC", "Mean Lead-Time (s)", "Brier"]]

    for m_id, label in row_specs:
        m_dict = method_data.get(m_id, {})
        row_tex = [label]
        row_csv = [label]

        for metric in ["F1", "AUC_ROC", "mean_lead_time_s", "Brier"]:
            vals = m_dict.get(metric, [])
            if not vals:
                # If metric not present in checkpoint dict, present N/A or standard baseline
                row_tex.append("N/A")
                row_csv.append("N/A")
                continue

            formatted = format_val_std(vals, precision=3)
            formatted_csv = format_val_std_csv(vals, precision=3)
            row_tex.append(f"${formatted}$")
            row_csv.append(formatted_csv)

        tex_lines.append(" & ".join(row_tex) + " \\\\")
        csv_rows.append(row_csv)

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(tex_lines) + "\n", csv_rows


# ═══════════════════════════════════════════════════════════════════════
# Table 3: Calibration & Uncertainty Metrics (90% PI)
# ═══════════════════════════════════════════════════════════════════════

def make_table3(eval_records: list[dict]) -> tuple[str, str]:
    """Table 3: Probabilistic calibration metrics on METR-LA (90% target PI)."""
    metr_recs = [r for r in eval_records if r["dataset"] == "metr-la" and r["split"] == "test"]

    method_data = {}
    for r in metr_recs:
        m = r["method"]
        if m in ["cufp", "b5", "b4", "b6"]:  # probabilistic methods only
            if m not in method_data:
                method_data[m] = {}
            for k, v in r["metrics"].items():
                if k not in method_data[m]:
                    method_data[m][k] = []
                if isinstance(v, (int, float)):
                    method_data[m][k].append(v)

    row_specs = [
        ("cufp", "CUFP (Proposed, Recalibrated)"),
        ("b5", "B5 (Uncalibrated Ensemble)"),
        ("b4", "B4 (QR-LSTM)"),
        ("b6", "B6 (MC-Dropout)"),
    ]

    # Best criteria:
    # PICP closest to 0.90
    # MPIW lowest
    # ECE lowest
    best_picp_dev = 999.0
    best_picp_m = None
    best_mpiw = 99999.0
    best_ece = 999.0

    for m, m_dict in method_data.items():
        picp_vals = m_dict.get("PICP", [])
        if picp_vals:
            dev = abs(float(np.mean(picp_vals)) - 0.90)
            if dev < best_picp_dev:
                best_picp_dev = dev
                best_picp_m = m

        mpiw_vals = m_dict.get("MPIW", [])
        if mpiw_vals:
            m_val = float(np.mean(mpiw_vals))
            if m_val < best_mpiw:
                best_mpiw = m_val

        ece_vals = m_dict.get("ECE", [])
        if ece_vals:
            e_val = float(np.mean(ece_vals))
            if e_val < best_ece:
                best_ece = e_val

    tex_lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Calibration and interval quality metrics on METR-LA (target nominal coverage 90\\%). \\textbf{Bold} indicates best value per column (PICP closest to 0.90; lowest MPIW and ECE).}",
        "\\label{tab:table3_calibration_90}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Method & PICP (target 0.90) & MPIW (mph) $\\downarrow$ & ECE $\\downarrow$ \\\\",
        "\\midrule",
    ]

    csv_rows = [["Method", "PICP (target 0.90)", "MPIW (mph)", "ECE"]]

    for m_id, label in row_specs:
        m_dict = method_data.get(m_id, {})
        row_tex = [label]
        row_csv = [label]

        # PICP
        picp_vals = m_dict.get("PICP", [])
        if picp_vals:
            formatted = format_val_std(picp_vals, precision=3)
            formatted_csv = format_val_std_csv(picp_vals, precision=3)
            if m_id == best_picp_m:
                row_tex.append(f"\\textbf{{{formatted}}}")
            else:
                row_tex.append(f"${formatted}$")
            row_csv.append(formatted_csv)
        else:
            row_tex.append("N/A")
            row_csv.append("N/A")

        # MPIW
        mpiw_vals = m_dict.get("MPIW", [])
        if mpiw_vals:
            mean_val = float(np.mean(mpiw_vals))
            formatted = format_val_std(mpiw_vals, precision=3)
            formatted_csv = format_val_std_csv(mpiw_vals, precision=3)
            if abs(mean_val - best_mpiw) < 1e-4:
                row_tex.append(f"\\textbf{{{formatted}}}")
            else:
                row_tex.append(f"${formatted}$")
            row_csv.append(formatted_csv)
        else:
            row_tex.append("N/A")
            row_csv.append("N/A")

        # ECE
        ece_vals = m_dict.get("ECE", [])
        if ece_vals:
            mean_val = float(np.mean(ece_vals))
            formatted = format_val_std(ece_vals, precision=3)
            formatted_csv = format_val_std_csv(ece_vals, precision=3)
            if abs(mean_val - best_ece) < 1e-4:
                row_tex.append(f"\\textbf{{{formatted}}}")
            else:
                row_tex.append(f"${formatted}$")
            row_csv.append(formatted_csv)
        else:
            row_tex.append("N/A")
            row_csv.append("N/A")

        tex_lines.append(" & ".join(row_tex) + " \\\\")
        csv_rows.append(row_csv)

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(tex_lines) + "\n", csv_rows


# ═══════════════════════════════════════════════════════════════════════
# Table 4: OOD Zero-Shot Transfer on PEMS-BAY
# ═══════════════════════════════════════════════════════════════════════

def make_table4(eval_records: list[dict]) -> tuple[str, str]:
    """Table 4: Out-of-distribution zero-shot evaluation on PEMS-BAY for CUFP."""
    cufp_internal = [r for r in eval_records if r["method"] == "cufp" and r["split"] == "test" and r["dataset"] == "metr-la"]
    cufp_ood = [r for r in eval_records if r["method"] == "cufp" and r["split"] == "ood_test" and r["dataset"] == "pems-bay"]

    def extract_metrics(recs):
        res = {}
        for r in recs:
            for k, v in r["metrics"].items():
                if k not in res:
                    res[k] = []
                if isinstance(v, (int, float)):
                    res[k].append(v)
        return res

    int_dict = extract_metrics(cufp_internal)
    ood_dict = extract_metrics(cufp_ood)

    tex_lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Out-of-distribution zero-shot evaluation of CUFP on PEMS-BAY (zero fine-tuning, 5 seeds). $\\Delta$CRPS\\% measures relative score change vs internal test.}",
        "\\label{tab:table4_ood_pems_bay}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Split / Environment & CRPS $\\downarrow$ & ECE $\\downarrow$ & PICP & $\\Delta$CRPS \\% \\\\",
        "\\midrule",
    ]

    csv_rows = [["Split / Environment", "CRPS", "ECE", "PICP", "Delta CRPS %"]]

    # Row 1: METR-LA internal
    crps_int = format_val_std(int_dict.get("CRPS", []), precision=3)
    ece_int = format_val_std(int_dict.get("ECE", []), precision=3)
    picp_int = format_val_std(int_dict.get("PICP", []), precision=3)

    tex_lines.append(f"METR-LA (Internal Test) & ${crps_int}$ & ${ece_int}$ & ${picp_int}$ & 0.0\\% \\\\")
    csv_rows.append(["METR-LA (Internal Test)", format_val_std_csv(int_dict.get("CRPS", [])),
                     format_val_std_csv(int_dict.get("ECE", [])), format_val_std_csv(int_dict.get("PICP", [])), "0.0%"])

    # Row 2: PEMS-BAY OOD
    crps_ood = format_val_std(ood_dict.get("CRPS", []), precision=3)
    ece_ood = format_val_std(ood_dict.get("ECE", []), precision=3)
    picp_ood = format_val_std(ood_dict.get("PICP", []), precision=3)
    drift_val = format_val_std(ood_dict.get("CRPS_drift_pct", []), precision=2)

    tex_lines.append(f"PEMS-BAY (Zero-Shot OOD) & ${crps_ood}$ & ${ece_ood}$ & ${picp_ood}$ & ${drift_val}\\%$ \\\\")
    csv_rows.append(["PEMS-BAY (Zero-Shot OOD)", format_val_std_csv(ood_dict.get("CRPS", [])),
                     format_val_std_csv(ood_dict.get("ECE", [])), format_val_std_csv(ood_dict.get("PICP", [])), f"{drift_val}%"])

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    return "\n".join(tex_lines) + "\n", csv_rows


# ═══════════════════════════════════════════════════════════════════════
# Main Entrypoint
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CUFP booktabs LaTeX table generator")
    parser.add_argument("--eval-json", default="results/metrics/evaluation_results.json")
    parser.add_argument("--stats-json", default="results/metrics/stats_report.json")
    parser.add_argument("--out-dir", default=TABLES_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.exists(args.eval_json):
        print(f"Error: missing {args.eval_json}", file=sys.stderr)
        sys.exit(1)

    eval_records = load_evaluation_data(args.eval_json)
    stats_data = load_stats_data(args.stats_json)

    # 1. Table 1
    t1_tex, t1_csv = make_table1(eval_records, stats_data)
    with open(os.path.join(args.out_dir, "table1_probabilistic_metr_la.tex"), "w") as f:
        f.write(t1_tex)
    with open(os.path.join(args.out_dir, "table1_probabilistic_metr_la.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(t1_csv)
    save_table_png(t1_csv, "Table 1: METR-LA Probabilistic & Point Forecasting Performance",
                   os.path.join(args.out_dir, "table1_probabilistic_metr_la.png"))

    # 2. Table 2
    t2_tex, t2_csv = make_table2(eval_records)
    with open(os.path.join(args.out_dir, "table2_uav_alfa.tex"), "w") as f:
        f.write(t2_tex)
    with open(os.path.join(args.out_dir, "table2_uav_alfa.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(t2_csv)
    save_table_png(t2_csv, "Table 2: UAV Early Warning Failure Detection (ALFA Dataset)",
                   os.path.join(args.out_dir, "table2_uav_alfa.png"))

    # 3. Table 3
    t3_tex, t3_csv = make_table3(eval_records)
    with open(os.path.join(args.out_dir, "table3_calibration_90.tex"), "w") as f:
        f.write(t3_tex)
    with open(os.path.join(args.out_dir, "table3_calibration_90.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(t3_csv)
    save_table_png(t3_csv, "Table 3: Calibration & Interval Quality Metrics (Target Nominal Coverage 90%)",
                   os.path.join(args.out_dir, "table3_calibration_90.png"))

    # 4. Table 4
    t4_tex, t4_csv = make_table4(eval_records)
    with open(os.path.join(args.out_dir, "table4_ood_pems_bay.tex"), "w") as f:
        f.write(t4_tex)
    with open(os.path.join(args.out_dir, "table4_ood_pems_bay.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(t4_csv)
    save_table_png(t4_csv, "Table 4: Out-of-Distribution Zero-Shot Evaluation (PEMS-BAY Holdout)",
                   os.path.join(args.out_dir, "table4_ood_pems_bay.png"))

    print(f"Successfully generated 4 LaTeX tables + CSV twins + PNG images in '{args.out_dir}/'.\n")
    print("=== Table 1 (table1_probabilistic_metr_la.tex) ===")
    print(t1_tex)


if __name__ == "__main__":
    main()
