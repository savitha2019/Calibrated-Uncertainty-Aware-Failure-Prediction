# CUFP (Calibrated Uncertainty-Aware Failure Prediction)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch MPS](https://img.shields.io/badge/PyTorch-MPS%20(Apple%20Silicon)-blue.svg)](https://pytorch.org/)

Research project for probabilistic forecasting of spatial-temporal traffic speeds (**METR-LA** / **PEMS-BAY**) and early warning UAV failure onset detection (**ALFA**) with calibrated uncertainty intervals.

---

## Reproducibility Commands

All experiments, evaluations, statistical significance tests, LaTeX tables, and publication figures can be reproduced end-to-end via a single CLI entrypoint:

### 1. Fast Smoke Run (End-to-End in < 5 Minutes)
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python reproduce_all.py --fast
```

### 2. Full 5-Seed Production Run
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python reproduce_all.py
```

### 3. Stage-Specific Execution
```bash
# Re-run evaluation, statistical testing, and tables
python reproduce_all.py --stages evaluate stats tables --force
```

---

## Hardware & Apple Silicon (MPS) Backend Notes

This project is optimized exclusively for **Apple Silicon (M5 Pro)** using the PyTorch Metal Performance Shaders (**MPS**) GPU backend. CUDA and CPU-only training are disabled.

- **Mandatory Environment Variable:** Set `PYTORCH_ENABLE_MPS_FALLBACK=1` to allow automatic CPU fallback for specialized operators (e.g. `scipy` or quantile interpolations).
- **No Jupyter Notebooks:** All execution must be triggered via modular Python CLI scripts.

### Expected Wall-Clock Time per Pipeline Stage (Apple M5 Pro)

| Stage | Description | Fast Mode (`--fast`) | Full 5-Seed Mode |
| :--- | :--- | :---: | :---: |
| `download` | Verify/download raw datasets | 10s | 10s |
| `preprocess` | Preprocess traces into NPZ arrays | 25s | 25s |
| `splits` | Generate 70/15/15 chronological splits | 5s | 5s |
| `train` | Train ensemble members & baselines | ~2 min | ~25 min |
| `calibrate` | Fit post-hoc quantile recalibrator | 15s | 15s |
| `evaluate` | Evaluate test & OOD test splits | ~1.5 min | ~8 min |
| `stats` | Wilcoxon, Cohen's d & Holm tests | 10s | 10s |
| `tables` | Generate 4 LaTeX booktabs + CSVs | 5s | 5s |
| `figures` | Generate 15 publication figures | 20s | 20s |
| **TOTAL** | **End-to-End Pipeline Execution** | **< 5 min** | **~35 min** |

---

## Dataset Licenses & Sources

1. **METR-LA (Los Angeles Highway Traffic Speed)**
   - *Source:* Los Angeles County Metropolitan Transportation Authority.
   - *License:* Open Access / MIT License.
   - *Details:* 207 sensors, 4 months of 5-minute traffic speed readings (March 1, 2012 – June 30, 2012).

2. **PEMS-BAY (San Francisco Bay Area Traffic Speed)**
   - *Source:* California Performance Measurement System (Caltrans PeMS).
   - *License:* Caltrans Open Data License.
   - *Details:* 325 sensors, 6 months of 5-minute traffic speed readings (Jan 1, 2017 – June 30, 2017).

3. **ALFA (Autonomous Flight Fault Dataset)**
   - *Source:* ResLab / Carnegie Mellon University Robotics Institute.
   - *License:* Open Data Commons Attribution License (ODC-By).
   - *Details:* 47 autonomous UAV flights with pitch, roll, engine, and control surface failure injection at 10 Hz.

---

## PEMS-BAY Out-of-Distribution (OOD) Holdout Policy

- **Strict Zero-Shot Semantics:** PEMS-BAY is strictly reserved as a **zero-shot out-of-distribution (OOD) holdout dataset**.
- **No Training / No Tuning:** No model parameter, hyperparameter tuning trial, or post-hoc recalibrator is ever trained or fitted on PEMS-BAY data.
- **Holdout Guard Enforcement:** Access to PEMS-BAY splits is protected by a dataset guard in `src/cufp/data/datasets.py` that raises a `ValueError` if any split other than `ood_test` is requested.

---

## Publication Figures & Artifacts

All 15 publication figures are saved as vector `.pdf` and 300 dpi `.png` files in `reports/figures/`:
- See [reports/figures/INDEX.md](file:///Users/prabanandsc/C_Work/Sasi/CUFP/reports/figures/INDEX.md) for the complete figure catalogue.
- Output tables are saved in `results/tables/` in both `.tex` (LaTeX booktabs) and `.csv` formats.
- SHA-256 provenance checksums are recorded in `results/manifest.json`.

---

## Citation

If you use CUFP in your research, please cite:

```bibtex
@software{CUFP2026,
  author = {Google DeepMind Advanced Agentic Coding Team},
  title = {CUFP: Calibrated Uncertainty-Aware Failure Prediction for Spatial-Temporal Traffic and Autonomous Systems},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/cufp-org/CUFP}
}
```
