"""Baseline 6: MC-Dropout GAT-LSTM (Traffic)."""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_traffic_loader
from cufp.models.losses import pinball_loss, total_loss_traffic
from cufp.models.gat_lstm import GATLSTMQuantile

class GATLSTMQuantileMCDropout(GATLSTMQuantile):
    """Overrides the proposed model to keep dropout active during eval()."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Assuming the base class has nn.Dropout layers, we don't need to do much
        # But wait, PyTorch nn.Dropout naturally disables in eval().
        # We must override the forward pass or use a custom dropout layer.
        
        # Let's forcibly apply functional dropout during forward.
        self.dropout_p = 0.2
        
    def forward(self, x, edge_index, edge_weight=None, return_attention=False):
        # Force all dropout layers to be in training mode even during eval
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()
        return super().forward(x, edge_index, edge_weight, return_attention)

def mc_dropout_pooled_predict(model, loader, edge_index, edge_weight, device, K=50, split="val", seed=0):
    logger.info(f"[B6] Executing K={K} MC-Dropout passes...")
    
    all_preds_k = []
    
    # We chunk the MC passes to avoid MPS unified memory crashes, just like in bayesian_lstm
    for k in range(K):
        member_preds = []
        with torch.no_grad():
            for batch in loader:
                x, y, mask = [b.to(device) for b in batch]
                # dropout is active via functional dropout inside forward
                pred_q = model(x, edge_index, edge_weight)
                member_preds.append(pred_q.cpu())
                
        member_preds = torch.cat(member_preds, dim=0) # (B, N, out_steps, Q)
        all_preds_k.append(member_preds)
        empty_cache()
        
    # Stack into (K, B, N, out_steps, Q) -> reshape to match ensemble (K, B, out_steps, N, Q)
    pooled = torch.stack(all_preds_k, dim=0).permute(0, 1, 3, 2, 4).numpy()
    
    out_path = f"results/models/baselines/b6_mcdropout/pooled_{split}_seed{seed}.npz"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, preds=pooled)
    logger.info(f"Saved B6 MC-Dropout pooled predictions to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/b6.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/baselines/b6_mcdropout/")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    torch.manual_seed(args.seed)
    device = get_device()
    
    dataset_name = config.get("dataset", "metr-la")
    train_loader = get_traffic_loader(dataset_name, "train", args.config, fast_dev_run=args.fast)
    val_loader = get_traffic_loader(dataset_name, "val", args.config, fast_dev_run=args.fast)
    
    graph_data = np.load(f"data/processed/{dataset_name}/graph.npz")
    edge_index = torch.from_numpy(graph_data["edge_index"]).to(device)
    edge_weight = torch.from_numpy(graph_data["edge_weight"]).float().to(device)
    
    model = GATLSTMQuantileMCDropout(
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
    
    max_epochs = 2 if args.fast else config.get("max_epochs", 100)
    patience = config.get("patience", 10)
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs("results/metrics/curves", exist_ok=True)
    csv_path = f"results/metrics/curves/b6_mcdropout_seed{args.seed}.csv"
    
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,val_loss,time_s\n")
        
    for epoch in range(max_epochs):
        start_t = time.time()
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss_sum += loss.item()
            train_batches += 1
            
        train_loss = train_loss_sum / train_batches if train_batches > 0 else 0.0
        
        # During val in training loop, we do a single pass (not full MC) for efficiency
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y, mask = [b.to(device) for b in batch]
                pred_q = model(x, edge_index, edge_weight) # dropout still active
                loss = pinball_loss(pred_q, y, config["quantiles"], mask)
                val_loss_sum += loss.item()
                val_batches += 1
                
        val_loss = val_loss_sum / val_batches if val_batches > 0 else float('inf')
        scheduler.step(val_loss)
        
        epoch_time = time.time() - start_t
        logger.info(f"[B6 MCDropout] Epoch {epoch+1} | Train: {train_loss:.4f} | Val PB: {val_loss:.4f} | {epoch_time:.1f}s")
        
        with open(csv_path, "a") as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_loss:.6f},{epoch_time:.2f}\n")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(), "config": config}, 
                       os.path.join(args.outdir, f"seed{args.seed}.pt"))
        else:
            epochs_without_improvement += 1
            
        empty_cache()
        if epochs_without_improvement >= patience and not args.fast:
            logger.info("Early stopping triggered")
            break

    # Execute pooled prediction
    if best_val_loss != float('inf'):
        ckpt = torch.load(os.path.join(args.outdir, f"seed{args.seed}.pt"), weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        
    mc_dropout_pooled_predict(model, val_loader, edge_index, edge_weight, device, K=2 if args.fast else 50, split="val", seed=args.seed)

if __name__ == "__main__":
    main()
