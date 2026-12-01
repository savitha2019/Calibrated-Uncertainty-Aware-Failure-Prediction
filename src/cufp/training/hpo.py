"""Hyperparameter Optimization (HPO) orchestrator using Optuna."""

import os
import argparse
import subprocess
import yaml
import optuna
import pandas as pd
from loguru import logger

from cufp.utils.io import load_yaml, save_yaml

METHOD_CONFIG_MAP = {
    "cufp": "configs/traffic.yaml",
    "b1": "configs/baselines/b1.yaml",
    "b2": "configs/baselines/b2.yaml",
    "b3": "configs/baselines/b3.yaml",
    "b4": "configs/baselines/b4.yaml",
    "b6": "configs/baselines/b6.yaml"
}

METHOD_SCRIPT_MAP = {
    "cufp": ["python", "-m", "cufp.training.train_traffic", "--seed", "0"],
    "b1": ["python", "-m", "cufp.baselines.b1_lstm_point", "traffic", "--seed", "0"],
    "b2": ["python", "-m", "cufp.baselines.b2_gru_point", "--seed", "0"],
    "b3": ["python", "-m", "cufp.baselines.b3_gnn_det", "--seed", "0"],
    "b4": ["python", "-m", "cufp.baselines.b4_qr_lstm", "--seed", "0"],
    "b6": ["python", "-m", "cufp.baselines.b6_mcdropout", "--seed", "0"]
}

METHOD_CSV_MAP = {
    "cufp": "results/metrics/curves/traffic_seed0_m0.csv",
    "b1": "results/metrics/curves/b1_traffic_seed0.csv",
    "b2": "results/metrics/curves/b2_gru_seed0.csv",
    "b3": "results/metrics/curves/b3_dcgru_seed0.csv",
    "b4": "results/metrics/curves/b4_qrlstm_seed0.csv",
    "b6": "results/metrics/curves/b6_mcdropout_seed0.csv"
}

def objective(trial, method, base_config_path, script_cmd, csv_path):
    # Sample hyperparameters
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    hidden = trial.suggest_categorical("hidden", [64, 128, 256])
    dropout = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3])
    
    # Load base config
    with open(base_config_path, "r") as f:
        config = yaml.safe_load(f)
        
    # Guard against PEMS-BAY
    if config.get("dataset") == "pems-bay":
        raise ValueError("PEMS-BAY holdout dataset must never be used for HPO!")
        
    # Apply hyperparameters and fixed budget
    config["lr"] = lr
    config["weight_decay"] = weight_decay
    config["dropout"] = dropout
    if "lstm" in config:
        config["lstm"]["hidden"] = hidden
        
    # Budget for fast-track HPO is fixed to 2 epochs
    config["max_epochs"] = 2
    config["patience"] = 15 # disable early stopping
    
    # Save to temp yaml
    temp_yaml = f"configs/hpo_temp_{method}.yaml"
    save_yaml(config, temp_yaml)
    
    # Remove old csv if exists to avoid reading stale results
    if os.path.exists(csv_path):
        os.remove(csv_path)
        
    # Run trainer with --fast to truncate dataset
    cmd = script_cmd + ["--config", temp_yaml, "--fast"]
    logger.info(f"Running trial {trial.number} for {method}: {cmd}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        logger.error(f"Trial failed: {result.stderr}")
        raise optuna.exceptions.TrialPruned()
        
    # Parse CSV for best validation metric
    if not os.path.exists(csv_path):
        logger.error("CSV curve not found after training.")
        raise optuna.exceptions.TrialPruned()
        
    df = pd.read_csv(csv_path)
    # The objective is to minimize validation loss
    best_val_loss = df["val_loss"].min()
    
    return best_val_loss

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHOD_CONFIG_MAP.keys(), required=True)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    
    method = args.method
    base_config_path = METHOD_CONFIG_MAP[method]
    script_cmd = METHOD_SCRIPT_MAP[method]
    csv_path = METHOD_CSV_MAP[method]
    
    db_path = "sqlite:///results/hpo.db"
    os.makedirs("results", exist_ok=True)
    
    study_name = f"hpo_{method}"
    study = optuna.create_study(
        study_name=study_name, 
        storage=db_path, 
        load_if_exists=True,
        direction="minimize"
    )
    
    trials_to_run = args.trials - len(study.trials)
    if trials_to_run > 0:
        logger.info(f"Starting {trials_to_run} trials for {method} (Total budget: {args.trials})")
        study.optimize(
            lambda trial: objective(trial, method, base_config_path, script_cmd, csv_path), 
            n_trials=trials_to_run
        )
    else:
        logger.info(f"Study {method} already has {len(study.trials)} trials. Skipping optimization.")
        
    # Log results
    best_params = study.best_params
    best_value = study.best_value
    logger.info(f"Best params for {method}: {best_params} (Val Loss: {best_value:.4f})")
    
    # Write tuned block to original YAML
    with open(base_config_path, "r") as f:
        config = yaml.safe_load(f)
        
    config["tuned"] = best_params
    save_yaml(config, base_config_path)
    logger.info(f"Wrote tuned block to {base_config_path}")
    
    # Append to summary markdown
    summary_path = "results/metrics/hpo_summary.md"
    os.makedirs("results/metrics", exist_ok=True)
    
    mode = "a" if os.path.exists(summary_path) else "w"
    with open(summary_path, mode) as f:
        if mode == "w":
            f.write("# CUFP Phase 3: Hyperparameter Optimization Summary\n\n")
            f.write("This document tracks the Optuna-tuned hyperparameters for reproducibility.\n")
            f.write("Search Space: LR loguniform(1e-4..3e-3), WD loguniform(1e-6..1e-3), Hidden {64,128,256}, Dropout {0.0,0.1,0.2,0.3}.\n\n")
            
        f.write(f"## Method: `{method}`\n")
        f.write(f"- **Best Validation Metric (Loss/MAE)**: {best_value:.6f}\n")
        for k, v in best_params.items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n")

if __name__ == "__main__":
    main()
