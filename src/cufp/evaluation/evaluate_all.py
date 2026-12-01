#!/usr/bin/env python3
"""Unified evaluation harness for all CUFP methods.

Usage:
    python -m cufp.evaluation.evaluate_all --methods all --seeds 0 --fast
    python -m cufp.evaluation.evaluate_all --methods cufp,b1 --seeds 0 1 2 3 4

Outputs:
    results/metrics/evaluation_results.json
    results/metrics/evaluation_results.csv
    stdout: compact mean±std table
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import torch
from loguru import logger

from cufp.utils.device import get_device, empty_cache
from cufp.utils.io import load_yaml
from cufp.evaluation.metrics import (
    crps_from_samples, pinball, brier, masked_mae, masked_rmse, masked_mape,
    uav_f1, uav_auc_roc, mean_lead_time,
)
from cufp.evaluation.calibration_metrics import (
    ece_quantile, ece_confidence, picp, mpiw,
)

# ═══════════════════════════════════════════════════════════════════════
# Registry of methods
# ═══════════════════════════════════════════════════════════════════════

ALL_METHODS = ["cufp", "b1", "b2", "b3", "b4", "b5", "b6"]
TRAFFIC_METHODS = ["cufp", "b1", "b2", "b3", "b4", "b5", "b6"]
UAV_METHODS = ["cufp"]  # only proposed model has UAV branch in current checkpoints

POINT_ONLY_METHODS = ["b1", "b2", "b3"]  # no quantile / UQ output
QUANTILE_METHODS = ["cufp", "b4", "b5", "b6"]  # produce quantile predictions

QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


# ═══════════════════════════════════════════════════════════════════════
# Model factories
# ═══════════════════════════════════════════════════════════════════════

def _build_cufp_traffic(config, device, state_dict=None):
    from cufp.models.gat_lstm import GATLSTMQuantile
    lstm_hidden = config["lstm"]["hidden"]
    if state_dict is not None and "lstm.weight_ih_l0" in state_dict:
        lstm_hidden = state_dict["lstm.weight_ih_l0"].shape[0] // 4
    return GATLSTMQuantile(
        in_channels=1,
        gat_hidden=config["gat"]["hidden"],
        gat_heads=config["gat"]["heads"],
        lstm_hidden=lstm_hidden,
        lstm_layers=config["lstm"]["layers"],
        out_steps=config["horizon"],
        quantiles=len(config["quantiles"]),
    ).to(device)


def _build_b1_traffic(config, device, state_dict=None):
    from cufp.baselines.b1_lstm_point import LSTMPointTraffic
    hidden = config.get("lstm", {}).get("hidden", 128)
    if state_dict is not None and "lstm.weight_ih_l0" in state_dict:
        hidden = state_dict["lstm.weight_ih_l0"].shape[0] // 4
    return LSTMPointTraffic(
        in_channels=1,
        hidden_dim=hidden,
        num_layers=config.get("lstm", {}).get("layers", 2),
        out_steps=config.get("horizon", 12),
    ).to(device)


def _build_b2_traffic(config, device, state_dict=None):
    from cufp.baselines.b2_gru_point import GRUPointTraffic
    hidden = config.get("lstm", {}).get("hidden", 128)
    if state_dict is not None and "gru.weight_ih_l0" in state_dict:
        hidden = state_dict["gru.weight_ih_l0"].shape[0] // 3
    return GRUPointTraffic(
        in_channels=1,
        hidden_dim=hidden,
        num_layers=config.get("lstm", {}).get("layers", 2),
        out_steps=config.get("horizon", 12),
    ).to(device)


def _build_b3_traffic(config, device, num_nodes, state_dict=None):
    from cufp.baselines.b3_gnn_det import DCGRUModel
    hidden = config.get("lstm", {}).get("hidden", 128)
    if state_dict is not None and "fc.weight" in state_dict:
        hidden = state_dict["fc.weight"].shape[1]
    return DCGRUModel(
        num_nodes=num_nodes,
        in_channels=1,
        hidden_dim=hidden,
        num_layers=config.get("lstm", {}).get("layers", 2),
        K=2,
        out_steps=config.get("horizon", 12),
    ).to(device)


def _build_b4_traffic(config, device, state_dict=None):
    from cufp.baselines.b4_qr_lstm import QRLSTM
    hidden = config.get("lstm", {}).get("hidden", 128)
    if state_dict is not None and "lstm.weight_ih_l0" in state_dict:
        hidden = state_dict["lstm.weight_ih_l0"].shape[0] // 4
    return QRLSTM(
        in_channels=1,
        hidden_dim=hidden,
        num_layers=config.get("lstm", {}).get("layers", 2),
        out_steps=config.get("horizon", 12),
        quantiles=len(config.get("quantiles", QUANTILES)),
    ).to(device)


def _build_b6_traffic(config, device, state_dict=None):
    from cufp.baselines.b6_mcdropout import GATLSTMQuantileMCDropout
    lstm_hidden = config["lstm"]["hidden"]
    if state_dict is not None and "lstm.weight_ih_l0" in state_dict:
        lstm_hidden = state_dict["lstm.weight_ih_l0"].shape[0] // 4
    return GATLSTMQuantileMCDropout(
        in_channels=1,
        gat_hidden=config["gat"]["hidden"],
        gat_heads=config["gat"]["heads"],
        lstm_hidden=lstm_hidden,
        lstm_layers=config["lstm"]["layers"],
        out_steps=config["horizon"],
        quantiles=len(config["quantiles"]),
    ).to(device)


def _build_cufp_uav(config, device, in_channels, state_dict=None):
    from cufp.models.bayesian_lstm import BayesianLSTM
    lstm_hidden = config.get("lstm", {}).get("hidden", 128)
    if state_dict is not None and "lstm.weight_ih_l0" in state_dict:
        lstm_hidden = state_dict["lstm.weight_ih_l0"].shape[0] // 4
    return BayesianLSTM(
        in_channels=in_channels,
        lstm_hidden=lstm_hidden,
        lstm_layers=config.get("lstm", {}).get("layers", 2),
        dropout_p=config.get("dropout", 0.2),
    ).to(device)


# ═══════════════════════════════════════════════════════════════════════
# Checkpoint path resolution
# ═══════════════════════════════════════════════════════════════════════

CKPT_PATHS = {
    "cufp":  "results/models/traffic/seed{seed}_m0.pt",
    "b1":    "results/models/baselines/b1_traffic/seed{seed}.pt",
    "b2":    "results/models/baselines/b2_gru/seed{seed}.pt",
    "b3":    "results/models/baselines/b3_dcgru/seed{seed}.pt",
    "b4":    "results/models/baselines/b4_qr_lstm/seed{seed}.pt",
    "b6":    "results/models/baselines/b6_mcdropout/seed{seed}.pt",
}
CKPT_UAV = {
    "cufp": "results/models/uav/seed{seed}.pt",
}
CONFIG_PATHS = {
    "cufp": "configs/traffic.yaml",
    "b1":   "configs/baselines/b1.yaml",
    "b2":   "configs/baselines/b2.yaml",
    "b3":   "configs/baselines/b3.yaml",
    "b4":   "configs/baselines/b4.yaml",
    "b5":   "configs/baselines/b5.yaml",
    "b6":   "configs/baselines/b6.yaml",
}


# ═══════════════════════════════════════════════════════════════════════
# Data loaders
# ═══════════════════════════════════════════════════════════════════════

def _get_traffic_data(dataset_name, split, config_path, fast):
    from cufp.data.datasets import get_traffic_loader
    loader = get_traffic_loader(
        dataset=dataset_name, split=split,
        config_path=config_path, fast_dev_run=fast,
    )
    graph = np.load(f"data/processed/{dataset_name}/graph.npz")
    scaler = np.load(f"data/processed/{dataset_name}/scaler.npz")
    return loader, graph, scaler


def _get_uav_data(split, config_path, fast):
    from cufp.data.datasets import get_uav_loader
    return get_uav_loader(split=split, config_path=config_path, fast_dev_run=fast)


# ═══════════════════════════════════════════════════════════════════════
# Inference helpers
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def _infer_traffic_quantile(model, loader, edge_index, edge_weight, device):
    """Run quantile model → returns (pred_q, y, mask) as numpy."""
    model.eval()
    all_pq, all_y, all_m = [], [], []
    for batch in loader:
        x, y, mask = [b.to(device) for b in batch]
        pred_q = model(x, edge_index, edge_weight)  # (B, H, N, Q)
        all_pq.append(pred_q.cpu().numpy())
        all_y.append(y.cpu().numpy())
        all_m.append(mask.cpu().numpy())
    return np.concatenate(all_pq), np.concatenate(all_y), np.concatenate(all_m)


@torch.no_grad()
def _infer_traffic_point(model, loader, edge_index, edge_weight, device, needs_graph=True):
    """Run point model → returns (pred, y, mask) as numpy."""
    model.eval()
    all_p, all_y, all_m = [], [], []
    for batch in loader:
        x, y, mask = [b.to(device) for b in batch]
        if needs_graph:
            pred = model(x, edge_index, edge_weight)
        else:
            pred = model(x)
        all_p.append(pred.cpu().numpy())
        all_y.append(y.cpu().numpy())
        all_m.append(mask.cpu().numpy())
    return np.concatenate(all_p), np.concatenate(all_y), np.concatenate(all_m)


@torch.no_grad()
def _infer_uav(model, loader, device):
    """Run UAV model → returns (logits, y_fail, mask) as numpy."""
    model.eval()
    all_logits, all_y, all_m = [], [], []
    for batch in loader:
        x, y_fail, mask = [b.to(device) for b in batch]
        logits = model(x)
        all_logits.append(logits.cpu().numpy())
        all_y.append(y_fail.cpu().numpy())
        all_m.append(mask.cpu().numpy())
    if all_logits:
        return np.concatenate(all_logits), np.concatenate(all_y), np.concatenate(all_m)
    return np.array([]), np.array([]), np.array([])


def _mc_infer_uav(model, loader, device, K=30):
    """MC-Dropout inference for UAV model."""
    model.eval()
    model.enable_mc_dropout()
    all_probs_k = []
    y_out, mask_out = None, None
    for k in range(K):
        logits_k, y, mask = _infer_uav(model, loader, device)
        if len(logits_k) == 0:
            continue
        probs_k = 1.0 / (1.0 + np.exp(-logits_k.astype(np.float64)))
        all_probs_k.append(probs_k)
        y_out, mask_out = y, mask
        empty_cache()
    if not all_probs_k:
        return np.array([0.5]), np.array([0]), np.array([True])
    mean_prob = np.mean(all_probs_k, axis=0)
    return mean_prob, y_out, mask_out


# ═══════════════════════════════════════════════════════════════════════
# Recalibrator
# ═══════════════════════════════════════════════════════════════════════

def _apply_recalibrator(pred_q_flat, method):
    """Apply recalibrator ONLY for 'cufp' method. B5 skips this."""
    if method != "cufp":
        return pred_q_flat
    recal_path = "results/models/traffic_recalibrator.pkl"
    if not os.path.exists(recal_path):
        logger.warning("Recalibrator not found — using raw quantile predictions.")
        return pred_q_flat
    from cufp.models.calibration import TrafficQuantileRecalibrator
    recal = TrafficQuantileRecalibrator.load(recal_path)
    return recal.apply(pred_q_flat)


# ═══════════════════════════════════════════════════════════════════════
# Score computation
# ═══════════════════════════════════════════════════════════════════════

def _compute_traffic_metrics(method, pred_q, pred_point, y, mask, scaler_std):
    """Compute all traffic metrics. Returns dict."""
    # Flatten: (N, H, S) → (N*H*S,) but keep per-position
    N, H, S = y.shape
    y_flat = y.reshape(-1)
    mask_flat = mask.reshape(-1).astype(bool)

    results = {}

    # Point metrics (τ=0.5 or point)
    if pred_point is not None:
        p_flat = pred_point.reshape(-1)
        results["MAE"] = masked_mae(p_flat, y_flat, mask_flat)
        results["RMSE"] = masked_rmse(p_flat, y_flat, mask_flat)
        results["MAPE"] = masked_mape(p_flat, y_flat, mask_flat)
    else:
        results["MAE"] = "N/A"
        results["RMSE"] = "N/A"
        results["MAPE"] = "N/A"

    # Quantile / UQ metrics
    if pred_q is not None and method not in POINT_ONLY_METHODS:
        # pred_q: (N, H, S, Q)
        Q = pred_q.shape[-1]
        pq_flat = pred_q.reshape(-1, Q)
        quantiles = QUANTILES[:Q]

        # Pinball
        pb = pinball(pq_flat, y_flat, quantiles, mask_flat)
        results["Pinball"] = pb["mean"]

        # CRPS from samples (quantile levels as "samples")
        pq_masked = pq_flat[mask_flat]
        y_masked = y_flat[mask_flat]
        if len(y_masked) > 0:
            crps = crps_from_samples(pq_masked.astype(np.float64), y_masked.astype(np.float64))
            results["CRPS"] = float(crps.mean())
        else:
            results["CRPS"] = 0.0

        # ECE (quantile-coverage)
        results["ECE"] = ece_quantile(pq_masked, y_masked, quantiles)

        # PICP and MPIW
        results["PICP"] = picp(pq_masked, y_masked, quantiles, level=0.90)
        results["MPIW"] = mpiw(pq_masked, y_masked, quantiles, level=0.90)
    else:
        for k in ["Pinball", "CRPS", "ECE", "PICP", "MPIW"]:
            results[k] = "N/A (point only)"

    return results


def _compute_uav_metrics(prob, y_fail, mask):
    """Compute UAV metrics."""
    mask_bool = mask.astype(bool)
    results = {}
    
    # Guard against empty valid sets
    p_valid = prob[mask_bool] if mask_bool.any() else prob
    y_valid = y_fail[mask_bool] if mask_bool.any() else y_fail
    
    if len(p_valid) == 0 or len(y_valid) == 0:
        return {"Brier": 0.0, "F1": 0.0, "AUC_ROC": 0.0, "ECE": 0.0}
    
    results["Brier"] = brier(prob, y_fail, mask_bool if mask_bool.any() else None)
    
    if len(np.unique(y_valid.astype(int))) < 2:
        results["F1"] = 0.0
        results["AUC_ROC"] = 0.0
    else:
        results["F1"] = uav_f1(prob, y_fail, mask_bool if mask_bool.any() else None)
        results["AUC_ROC"] = uav_auc_roc(prob, y_fail, mask_bool if mask_bool.any() else None)
    
    results["ECE"] = ece_confidence(p_valid, y_valid)
    return results


# ═══════════════════════════════════════════════════════════════════════
# Provenance
# ═══════════════════════════════════════════════════════════════════════

def _git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _config_hash(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:8]
    except Exception:
        return "unknown"


# ═══════════════════════════════════════════════════════════════════════
# Main evaluation loop
# ═══════════════════════════════════════════════════════════════════════

def evaluate_one_traffic(method, seed, split, dataset_name, fast, device):
    """Evaluate a single (method, seed, split) for traffic."""
    config_path = CONFIG_PATHS[method]
    config = load_yaml(config_path)

    loader, graph_data, scaler_data = _get_traffic_data(
        dataset_name, split, config_path, fast
    )
    edge_index = torch.from_numpy(graph_data["edge_index"]).to(device)
    edge_weight = torch.from_numpy(graph_data["edge_weight"]).float().to(device)
    num_nodes = int(edge_index.max().item() + 1)
    scaler_std = scaler_data["std"]

    # B5 is just cufp ensemble predictions WITHOUT recalibration
    effective_method = method
    if method == "b5":
        effective_method = "cufp"

    ckpt_path = CKPT_PATHS.get(effective_method, "").format(seed=seed)
    if not os.path.exists(ckpt_path):
        logger.warning(f"Checkpoint not found: {ckpt_path} — skipping")
        return None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state", ckpt)

    pred_q = None
    pred_point = None

    if method in POINT_ONLY_METHODS:
        # Point models: b1, b2, b3
        if method == "b1":
            model = _build_b1_traffic(config, device, state_dict)
        elif method == "b2":
            model = _build_b2_traffic(config, device, state_dict)
        elif method == "b3":
            model = _build_b3_traffic(config, device, num_nodes, state_dict)

        model.load_state_dict(state_dict)
        needs_graph = (method == "b3")
        pred_point, y, mask = _infer_traffic_point(
            model, loader, edge_index, edge_weight, device, needs_graph
        )

    elif method in ["cufp", "b5"]:
        # Load all available ensemble members m=0..4 for this seed
        member_preds = []
        for m_idx in range(5):
            member_ckpt = f"results/models/traffic/seed{seed}_m{m_idx}.pt"
            if os.path.exists(member_ckpt):
                m_ckpt = torch.load(member_ckpt, map_location=device, weights_only=False)
                m_state = m_ckpt.get("model_state", m_ckpt)
                model_m = _build_cufp_traffic(config, device, m_state)
                model_m.load_state_dict(m_state)
                pq_m, y, mask = _infer_traffic_quantile(
                    model_m, loader, edge_index, edge_weight, device
                )
                member_preds.append(pq_m)
                del model_m
                empty_cache()

        if not member_preds:
            # Fallback to single checkpoint if available
            model = _build_cufp_traffic(config, device, state_dict)
            model.load_state_dict(state_dict)
            pred_q, y, mask = _infer_traffic_quantile(
                model, loader, edge_index, edge_weight, device
            )
            del model
            empty_cache()
        else:
            pred_q = np.mean(member_preds, axis=0)

        # Apply recalibrator for cufp, skip for b5
        N, H, S, Q = pred_q.shape
        pq_flat = pred_q.reshape(-1, Q)
        if method == "cufp":
            pq_flat = _apply_recalibrator(pq_flat, method)
        pred_q = pq_flat.reshape(N, H, S, Q)
        # Extract τ=0.5 (median index=2) as point
        pred_point = pred_q[:, :, :, 2]

    elif method == "b4":
        model = _build_b4_traffic(config, device, state_dict)
        model.load_state_dict(state_dict)
        # B4 doesn't use graph
        pred_q, y, mask = _infer_traffic_point(
            model, loader, edge_index, edge_weight, device, needs_graph=False
        )
        # pred_q is actually (N, H, S, Q) from QRLSTM
        if pred_q.ndim == 4:
            pred_point = pred_q[:, :, :, 2]  # median
        else:
            pred_point = pred_q
            pred_q = None

    elif method == "b6":
        model = _build_b6_traffic(config, device, state_dict)
        model.load_state_dict(state_dict)
        pred_q, y, mask = _infer_traffic_quantile(
            model, loader, edge_index, edge_weight, device
        )
        pred_point = pred_q[:, :, :, 2]

    if "model" in locals():
        del model
    empty_cache()

    metrics = _compute_traffic_metrics(method, pred_q, pred_point, y, mask, scaler_std)
    return metrics


def evaluate_one_uav(method, seed, split, fast, device):
    """Evaluate a single (method, seed, split) for UAV."""
    config_path = "configs/uav.yaml"
    if not os.path.exists(config_path):
        logger.warning(f"UAV config not found: {config_path}")
        return None

    config = load_yaml(config_path)
    ckpt_path = CKPT_UAV.get(method, "").format(seed=seed)
    if not os.path.exists(ckpt_path):
        logger.warning(f"UAV checkpoint not found: {ckpt_path} — skipping")
        return None

    loader = _get_uav_data(split, config_path, fast)
    ds = loader.dataset
    if hasattr(ds, "dataset"):
        ds = ds.dataset
    in_channels = ds.x.shape[-1] if hasattr(ds, "x") else 21

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state", ckpt)
    model = _build_cufp_uav(config, device, in_channels, state_dict)
    model.load_state_dict(state_dict)

    prob, y_fail, mask = _mc_infer_uav(model, loader, device, K=10 if fast else 30)

    del model
    empty_cache()

    metrics = _compute_uav_metrics(prob, y_fail, mask)
    return metrics


# ═══════════════════════════════════════════════════════════════════════
# Output formatting
# ═══════════════════════════════════════════════════════════════════════

def _format_val(v):
    if isinstance(v, str):
        return v
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _print_table(records):
    """Print compact mean±std table."""
    # Group by (method, split, branch)
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        key = (r["method"], r["split"], r["branch"])
        for metric, val in r["metrics"].items():
            if isinstance(val, (int, float)):
                groups[key][metric].append(val)

    print("\n" + "=" * 100)
    print(f"{'Method':<8} {'Split':<10} {'Branch':<8}", end="")
    # Collect all metric names
    all_metrics = set()
    for v in groups.values():
        all_metrics.update(v.keys())
    metric_names = sorted(all_metrics)
    for m in metric_names:
        print(f" {m:>12}", end="")
    print()
    print("-" * 100)

    for (method, split, branch), metrics_dict in sorted(groups.items()):
        print(f"{method:<8} {split:<10} {branch:<8}", end="")
        for m in metric_names:
            vals = metrics_dict.get(m, [])
            if vals:
                mean = np.mean(vals)
                std = np.std(vals)
                if len(vals) > 1:
                    print(f" {mean:>7.3f}±{std:.3f}", end="")
                else:
                    print(f" {mean:>11.4f}", end="")
            else:
                print(f" {'N/A':>12}", end="")
        print()
    print("=" * 100)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CUFP unified evaluation harness")
    parser.add_argument("--methods", default="all",
                        help="Comma-separated methods or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--fast", action="store_true",
                        help="Subset data for quick validation")
    parser.add_argument("--ensemble-sizes", type=int, nargs="+", default=None,
                        help="Evaluate M-member sub-ensembles (e.g. 1 2 3 4 5)")
    args = parser.parse_args()

    if args.ensemble_sizes is not None:
        logger.info(f"Running Ensemble-Size Ablation for M={args.ensemble_sizes}...")
        val_data = np.load("data/processed/metr-la/val.npz")
        pooled_path = "results/models/traffic/pooled_val_seed0.npz"
        if os.path.exists(pooled_path):
            pooled = np.load(pooled_path)["preds"]  # (M, B, H, N, Q)
            M_max, B, H, N, Q = pooled.shape
            quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
            val_y = val_data["y"][:B].reshape(-1)
            val_mask = val_data["y_mask"][:B].reshape(-1).astype(bool)
            y_valid = val_y[val_mask]

            results = {}
            for m in args.ensemble_sizes:
                m_sub = min(m, M_max)
                sub_q = pooled[:m_sub].mean(axis=0).reshape(-1, Q)[val_mask]
                crps = float(crps_from_samples(sub_q.astype(np.float64), y_valid.astype(np.float64)).mean())
                ece = float(ece_quantile(sub_q, y_valid, quantiles))
                results[str(m)] = {"CRPS": crps, "ECE": ece}
                logger.info(f"  M={m}: CRPS={crps:.4f}, ECE={ece:.4f}")

            out_path = "results/metrics/ensemble_ablation.json"
            os.makedirs("results/metrics", exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"Saved ensemble ablation results to {out_path}")
            return

    if args.methods == "all":
        methods = ALL_METHODS
    else:
        methods = [m.strip() for m in args.methods.split(",")]

    device = get_device()
    git_hash = _git_hash()
    timestamp = datetime.datetime.now().isoformat()

    os.makedirs("results/metrics", exist_ok=True)

    records = []

    for method in methods:
        for seed in args.seeds:
            logger.info(f"Evaluating {method} seed={seed}")

            # ── Traffic: internal test ────────────────────────────
            if method in TRAFFIC_METHODS:
                for split in ["test"]:
                    metrics = evaluate_one_traffic(
                        method, seed, split, "metr-la", args.fast, device
                    )
                    if metrics is not None:
                        rec = {
                            "method": method,
                            "seed": seed,
                            "split": split,
                            "branch": "traffic",
                            "dataset": "metr-la",
                            "metrics": metrics,
                            "git_hash": git_hash,
                            "config_hash": _config_hash(CONFIG_PATHS.get(method, "")),
                            "timestamp": timestamp,
                        }
                        records.append(rec)
                        logger.info(f"  {method}/seed{seed}/{split}/traffic: "
                                    + " | ".join(f"{k}={_format_val(v)}" for k, v in metrics.items()))

            # ── Traffic: OOD (PEMS-BAY) ───────────────────────────
            if method in TRAFFIC_METHODS:
                ood_metrics = evaluate_one_traffic(
                    method, seed, "ood_test", "pems-bay", args.fast, device
                )
                if ood_metrics is not None:
                    # Compute calibration drift
                    internal = [r for r in records
                                if r["method"] == method and r["seed"] == seed
                                and r["split"] == "test" and r["branch"] == "traffic"
                                and r["dataset"] == "metr-la"]
                    if internal:
                        int_m = internal[0]["metrics"]
                        for drift_metric in ["CRPS", "ECE"]:
                            iv = int_m.get(drift_metric)
                            ov = ood_metrics.get(drift_metric)
                            if isinstance(iv, (int, float)) and isinstance(ov, (int, float)) and iv != 0:
                                ood_metrics[f"{drift_metric}_drift_pct"] = float(
                                    (ov - iv) / abs(iv) * 100
                                )

                    rec = {
                        "method": method,
                        "seed": seed,
                        "split": "ood_test",
                        "branch": "traffic",
                        "dataset": "pems-bay",
                        "metrics": ood_metrics,
                        "git_hash": git_hash,
                        "config_hash": _config_hash(CONFIG_PATHS.get(method, "")),
                        "timestamp": timestamp,
                    }
                    records.append(rec)
                    logger.info(f"  {method}/seed{seed}/ood_test/traffic: "
                                + " | ".join(f"{k}={_format_val(v)}" for k, v in ood_metrics.items()))

            # ── UAV ───────────────────────────────────────────────
            if method in UAV_METHODS:
                for split in ["test"]:
                    uav_metrics = evaluate_one_uav(
                        method, seed, split, args.fast, device
                    )
                    if uav_metrics is not None:
                        rec = {
                            "method": method,
                            "seed": seed,
                            "split": split,
                            "branch": "uav",
                            "dataset": "alfa",
                            "metrics": uav_metrics,
                            "git_hash": git_hash,
                            "config_hash": _config_hash(CONFIG_PATHS.get(method, "")),
                            "timestamp": timestamp,
                        }
                        records.append(rec)
                        logger.info(f"  {method}/seed{seed}/{split}/uav: "
                                    + " | ".join(f"{k}={_format_val(v)}" for k, v in uav_metrics.items()))

            empty_cache()

    # ── Persist ────────────────────────────────────────────────────────
    json_path = "results/metrics/evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2, default=str)
    logger.info(f"Saved JSON: {json_path}")

    csv_path = "results/metrics/evaluation_results.csv"
    if records:
        # Flatten metrics into CSV columns
        all_metric_keys = set()
        for r in records:
            all_metric_keys.update(r["metrics"].keys())
        all_metric_keys = sorted(all_metric_keys)

        with open(csv_path, "w", newline="") as f:
            fieldnames = ["method", "seed", "split", "branch", "dataset",
                          "git_hash", "config_hash", "timestamp"] + all_metric_keys
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                row = {k: r.get(k, "") for k in fieldnames if k not in all_metric_keys}
                for mk in all_metric_keys:
                    row[mk] = _format_val(r["metrics"].get(mk, ""))
                writer.writerow(row)
        logger.info(f"Saved CSV: {csv_path}")

    # ── Print table ───────────────────────────────────────────────────
    _print_table(records)

    return records


if __name__ == "__main__":
    main()
