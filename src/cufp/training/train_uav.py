"""Training script for the UAV BayesianLSTM model."""

import os
import time
import argparse
import json
import torch
import numpy as np
from loguru import logger
from sklearn.metrics import roc_auc_score

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_uav_loader
from cufp.models.bayesian_lstm import BayesianLSTM
from cufp.models.losses import total_loss_uav

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/uav.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/uav/")
    parser.add_argument("--fast", action="store_true", help="Run in fast mode for CI")
    args = parser.parse_args()

    config = load_yaml(args.config)
    
    torch.manual_seed(args.seed)
    
    device = get_device()
    logger.info(f"Using device: {device} | Seed: {args.seed}")
    
    # Target summary
    summary_path = "results/metrics/uav_target_summary.json"
    pos_weight = None
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)
            total = sum(v["total"] for v in summary.values())
            pos = sum(v["positives"] for v in summary.values())
            if pos > 0:
                pos_weight = float((total - pos) / pos)
            
    # Dataloaders
    train_loader = get_uav_loader(
        split="train",
        config_path=args.config,
        fast_dev_run=args.fast
    )
    val_loader = get_uav_loader(
        split="val",
        config_path=args.config,
        fast_dev_run=args.fast
    )
    
    ds = train_loader.dataset
    if hasattr(ds, 'dataset'):
        ds = ds.dataset
        
    model = BayesianLSTM(
        in_channels=ds.x.shape[-1],
        lstm_hidden=config["lstm"]["hidden"],
        lstm_layers=config["lstm"]["layers"],
        dropout_p=config.get("dropout_p", 0.2)
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=float(config.get("lr", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4))
    )
    
    max_epochs = 2 if args.fast else 100
    patience = 10
    best_val_auc = -1.0
    epochs_without_improvement = 0
    
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs("results/metrics/curves", exist_ok=True)
    csv_path = f"results/metrics/curves/uav_seed{args.seed}.csv"
    
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,val_auc,time_s\n")
        
    for epoch in range(max_epochs):
        start_t = time.time()
        
        # Train
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        
        for batch in train_loader:
            x, y, mask = [b.to(device) for b in batch]
            
            optimizer.zero_grad()
            logits = model(x)
            
            loss = total_loss_uav(
                logits, y, mask, 
                pos_weight=pos_weight,
                weight_bce=0.4, weight_calib=0.2
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            train_loss_sum += loss.item()
            train_batches += 1
            
        train_loss = train_loss_sum / train_batches if train_batches > 0 else 0.0
        
        # Val
        model.eval()
        all_logits = []
        all_y = []
        
        with torch.no_grad():
            for batch in val_loader:
                x, y, mask = [b.to(device) for b in batch]
                # Plain eval forward (MC off)
                logits = model(x)
                
                valid_logits = logits[mask]
                valid_y = y[mask]
                
                all_logits.append(valid_logits.cpu())
                all_y.append(valid_y.cpu())
                
        if all_logits:
            all_logits = torch.cat(all_logits).numpy()
            all_y = torch.cat(all_y).numpy()
        else:
            all_logits = np.array([0.5])
            all_y = np.array([0])
        
        # Only compute AUC if both classes present
        if len(set(all_y)) > 1:
            val_auc = roc_auc_score(all_y, all_logits)
        else:
            val_auc = 0.5
        
        end_t = time.time()
        epoch_time = end_t - start_t
        
        logger.info(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | Time: {epoch_time:.1f}s")
        
        with open(csv_path, "a") as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_auc:.6f},{epoch_time:.2f}\n")
            
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_without_improvement = 0
            
            save_path = os.path.join(args.outdir, f"seed{args.seed}.pt")
            
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
            }, save_path)
        else:
            epochs_without_improvement += 1
            
        empty_cache()
        
        if epochs_without_improvement >= patience and not args.fast:
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

if __name__ == "__main__":
    main()
