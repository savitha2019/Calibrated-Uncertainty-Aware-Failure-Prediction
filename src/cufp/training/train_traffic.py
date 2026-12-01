"""Training script for a single member of the Traffic deep ensemble."""

import os
import time
import argparse
import json
import torch
from loguru import logger

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_traffic_loader
from cufp.models.gat_lstm import GATLSTMQuantile
from cufp.models.losses import total_loss_traffic, pinball_loss

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/traffic.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--member-id", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/traffic/")
    parser.add_argument("--fast", action="store_true", help="Run in fast mode for CI")
    args = parser.parse_args()

    config = load_yaml(args.config)
    
    # Independent initialization seed
    torch_seed = 1000 * args.seed + args.member_id
    torch.manual_seed(torch_seed)
    
    device = get_device()
    logger.info(f"Using device: {device} | Seed: {args.seed} | Member: {args.member_id}")
    
    dataset_name = config.get("dataset", "metr-la")
    # Dataloaders
    train_loader = get_traffic_loader(
        dataset=dataset_name,
        split="train",
        config_path=args.config,
        fast_dev_run=args.fast
    )
    val_loader = get_traffic_loader(
        dataset=dataset_name,
        split="val",
        config_path=args.config,
        fast_dev_run=args.fast
    )
    
    # Load graph
    import numpy as np
    graph_data = np.load(f"data/processed/{dataset_name}/graph.npz")
    edge_index = torch.from_numpy(graph_data["edge_index"]).to(device)
    edge_weight = torch.from_numpy(graph_data["edge_weight"]).float().to(device)
    
    model = GATLSTMQuantile(
        in_channels=1,
        gat_hidden=config["gat"]["hidden"],
        gat_heads=config["gat"]["heads"],
        lstm_hidden=config["lstm"]["hidden"],
        lstm_layers=config["lstm"]["layers"],
        out_steps=config["horizon"],
        quantiles=len(config["quantiles"])
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=float(config.get("lr", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4))
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    
    max_epochs = 2 if args.fast else 100
    patience = 10
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs("results/metrics/curves", exist_ok=True)
    csv_path = f"results/metrics/curves/traffic_seed{args.seed}_m{args.member_id}.csv"
    
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,val_loss,time_s\n")
        
    for epoch in range(max_epochs):
        start_t = time.time()
        
        # Train
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        
        for batch in train_loader:
            x, y, mask = [b.to(device) for b in batch]
            
            optimizer.zero_grad()
            pred_q = model(x, edge_index, edge_weight)
            
            loss = total_loss_traffic(
                pred_q, y, mask, config["quantiles"], 
                weight_pinball=0.4, weight_calib=0.2
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            train_loss_sum += loss.item()
            train_batches += 1
            
        train_loss = train_loss_sum / train_batches if train_batches > 0 else 0.0
        
        # Val
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                x, y, mask = [b.to(device) for b in batch]
                pred_q = model(x, edge_index, edge_weight)
                
                # Val metric: mean pinball loss
                loss = pinball_loss(pred_q, y, config["quantiles"], mask)
                
                val_loss_sum += loss.item()
                val_batches += 1
                
        val_loss = val_loss_sum / val_batches if val_batches > 0 else float('inf')
        
        scheduler.step(val_loss)
        
        end_t = time.time()
        epoch_time = end_t - start_t
        
        logger.info(f"Epoch {epoch+1:03d} | Train: {train_loss:.4f} | Val PB: {val_loss:.4f} | Time: {epoch_time:.1f}s")
        
        with open(csv_path, "a") as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_loss:.6f},{epoch_time:.2f}\n")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            
            save_path = os.path.join(args.outdir, f"seed{args.seed}_m{args.member_id}.pt")
            
            # Load scaler metadata from dataset
            scaler_meta = train_loader.dataset.scaler.get_metadata() if hasattr(train_loader.dataset, 'scaler') and train_loader.dataset.scaler else {}
            
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "scaler": scaler_meta
            }, save_path)
        else:
            epochs_without_improvement += 1
            
        empty_cache()
        
        if epochs_without_improvement >= patience and not args.fast:
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

if __name__ == "__main__":
    main()
