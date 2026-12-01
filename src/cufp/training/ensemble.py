"""Orchestrator for the M=5-member Traffic deep ensemble."""

import os
import argparse
import subprocess
import torch
import numpy as np
from loguru import logger

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_traffic_loader
from cufp.models.gat_lstm import GATLSTMQuantile

def pooled_predict(config, seed, split, fast):
    """Run inference on all M members and pool into one tensor."""
    device = get_device()
    
    dataset_name = config.get("dataset", "metr-la")
    loader = get_traffic_loader(
        dataset=dataset_name,
        split=split,
        config_path=config.get("config_path", "configs/traffic.yaml"),
        fast_dev_run=fast
    )
    
    # Load graph
    import numpy as np
    graph_data = np.load(f"data/processed/{dataset_name}/graph.npz")
    edge_index = torch.from_numpy(graph_data["edge_index"]).to(device)
    edge_weight = torch.from_numpy(graph_data["edge_weight"]).float().to(device)
    
    all_preds = [] # List of M tensors
    
    for m in range(5):
        ckpt_path = f"results/models/traffic/seed{seed}_m{m}.pt"
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint {ckpt_path} not found! Skipping member {m}.")
            continue
            
        model = GATLSTMQuantile(
            in_channels=1,
            gat_hidden=config["gat"]["hidden"],
            gat_heads=config["gat"]["heads"],
            lstm_hidden=config["lstm"]["hidden"],
            lstm_layers=config["lstm"]["layers"],
            out_steps=config["horizon"],
            quantiles=len(config["quantiles"])
        ).to(device)
        
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        
        member_preds = []
        with torch.no_grad():
            for batch in loader:
                x, y, mask = [b.to(device) for b in batch]
                pred_q = model(x, edge_index, edge_weight)
                member_preds.append(pred_q.cpu())
                
        # (B_total, out_steps, N, Q)
        member_preds = torch.cat(member_preds, dim=0)
        all_preds.append(member_preds)
        
        empty_cache()
        
    if not all_preds:
        raise RuntimeError(f"No members found for seed {seed}")
        
    # Stack into (M, B, out_steps, N, Q)
    pooled = torch.stack(all_preds, dim=0).numpy()
    
    out_path = f"results/models/traffic/pooled_{split}_seed{seed}.npz"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    np.savez(out_path, preds=pooled)
    logger.info(f"Saved pooled predictions for seed {seed}, split '{split}' to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/traffic.yaml")
    parser.add_argument("--fast", action="store_true", help="Run in fast mode for CI")
    args = parser.parse_args()
    
    config = load_yaml(args.config)
    seeds = config.get("seeds", [0, 1, 2, 3, 4])
    
    if args.fast:
        # Just run one seed for fast testing
        seeds = [seeds[0]]
        
    for seed in seeds:
        logger.info(f"=== Starting Ensemble for Seed {seed} ===")
        for m in range(5):
            logger.info(f"--- Training Member {m} ---")
            
            cmd = [
                "python", "-m", "cufp.training.train_traffic",
                "--config", args.config,
                "--seed", str(seed),
                "--member-id", str(m)
            ]
            
            if args.fast:
                cmd.append("--fast")
                
            subprocess.run(cmd, check=True)
            
        logger.info(f"--- Pooling Predictions for Seed {seed} (val) ---")
        pooled_predict(config, seed, "val", args.fast)

if __name__ == "__main__":
    main()
