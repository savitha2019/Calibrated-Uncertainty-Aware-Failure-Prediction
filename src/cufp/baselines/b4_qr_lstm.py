"""Baseline 4: Quantile-Regression LSTM (No Spatial GNN)."""

import os
import time
import argparse
import torch
import torch.nn as nn
from loguru import logger

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_traffic_loader
from cufp.models.losses import pinball_loss, total_loss_traffic

class QRLSTM(nn.Module):
    def __init__(self, in_channels: int = 1, hidden_dim: int = 128, num_layers: int = 2, out_steps: int = 12, quantiles: int = 5):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, out_steps * quantiles)
        self.out_steps = out_steps
        self.quantiles = quantiles
        
    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        x_reshaped = x.permute(0, 2, 1, 3).reshape(B * N, T, C)
        out, _ = self.lstm(x_reshaped)
        last_hidden = out[:, -1, :] # (B*N, H)
        
        # Non-crossing quantile sorting (same as proposed model)
        pred_q_raw = self.fc(last_hidden) # (B*N, out_steps * quantiles)
        pred_q_raw = pred_q_raw.reshape(B, N, self.out_steps, self.quantiles).permute(0, 2, 1, 3) # (B, out_steps, N, Q)
        pred_q, _ = torch.sort(pred_q_raw, dim=-1)
        
        return pred_q

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/b4.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/baselines/b4_qr_lstm/")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    torch.manual_seed(args.seed)
    device = get_device()
    
    dataset_name = config.get("dataset", "metr-la")
    train_loader = get_traffic_loader(dataset_name, "train", args.config, fast_dev_run=args.fast)
    val_loader = get_traffic_loader(dataset_name, "val", args.config, fast_dev_run=args.fast)
    
    model = QRLSTM(
        in_channels=1, 
        hidden_dim=config["lstm"]["hidden"], 
        num_layers=config["lstm"]["layers"],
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
    csv_path = f"results/metrics/curves/b4_qrlstm_seed{args.seed}.csv"
    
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
            pred_q = model(x)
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
        
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                x, y, mask = [b.to(device) for b in batch]
                pred_q = model(x)
                loss = pinball_loss(pred_q, y, config["quantiles"], mask)
                val_loss_sum += loss.item()
                val_batches += 1
                
        val_loss = val_loss_sum / val_batches if val_batches > 0 else float('inf')
        scheduler.step(val_loss)
        
        epoch_time = time.time() - start_t
        logger.info(f"[B4 QR-LSTM] Epoch {epoch+1} | Train: {train_loss:.4f} | Val PB: {val_loss:.4f} | {epoch_time:.1f}s")
        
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

if __name__ == "__main__":
    main()
