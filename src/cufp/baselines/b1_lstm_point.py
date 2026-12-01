"""Baseline 1: Deterministic LSTM (Point Forecast)."""

import os
import time
import argparse
import json
import torch
import torch.nn as nn
import numpy as np
from loguru import logger
from sklearn.metrics import roc_auc_score

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_traffic_loader, get_uav_loader
from cufp.models.losses import masked_mae

class LSTMPointTraffic(nn.Module):
    def __init__(self, in_channels: int = 1, hidden_dim: int = 128, num_layers: int = 2, out_steps: int = 12):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, out_steps)
        
    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        x_reshaped = x.permute(0, 2, 1, 3).reshape(B * N, T, C)
        out, _ = self.lstm(x_reshaped)
        last_hidden = out[:, -1, :] # (B*N, H)
        pred = self.fc(last_hidden) # (B*N, out_steps)
        # Reshape to (B, out_steps, N)
        return pred.reshape(B, N, -1).permute(0, 2, 1)

class LSTMPointUAV(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x: (B, T, C)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        logits = self.fc(last_hidden).squeeze(-1) # (B,)
        return logits

def main_traffic():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/b1.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/baselines/b1_traffic/")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    torch.manual_seed(args.seed)
    device = get_device()
    
    dataset_name = config.get("dataset", "metr-la")
    train_loader = get_traffic_loader(dataset_name, "train", args.config, fast_dev_run=args.fast)
    val_loader = get_traffic_loader(dataset_name, "val", args.config, fast_dev_run=args.fast)
    
    model = LSTMPointTraffic(
        in_channels=1, 
        hidden_dim=config["lstm"]["hidden"], 
        num_layers=config["lstm"]["layers"],
        out_steps=config["horizon"]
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
    csv_path = f"results/metrics/curves/b1_traffic_seed{args.seed}.csv"
    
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
            pred = model(x)
            loss = masked_mae(pred, y, mask)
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
                pred = model(x)
                loss = masked_mae(pred, y, mask)
                val_loss_sum += loss.item()
                val_batches += 1
                
        val_loss = val_loss_sum / val_batches if val_batches > 0 else float('inf')
        scheduler.step(val_loss)
        
        epoch_time = time.time() - start_t
        logger.info(f"[B1 Traffic] Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | {epoch_time:.1f}s")
        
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

def main_uav():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/b1.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/baselines/b1_uav/")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    torch.manual_seed(args.seed)
    device = get_device()
    
    summary_path = "results/metrics/uav_target_summary.json"
    pos_weight = None
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)
            total = sum(v["total"] for v in summary.values())
            pos = sum(v["positives"] for v in summary.values())
            if pos > 0:
                pos_weight = float((total - pos) / pos)
                
    train_loader = get_uav_loader("train", args.config, fast_dev_run=args.fast)
    val_loader = get_uav_loader("val", args.config, fast_dev_run=args.fast)
    
    ds = train_loader.dataset
    if hasattr(ds, 'dataset'): ds = ds.dataset
    
    model = LSTMPointUAV(
        in_channels=ds.x.shape[-1],
        hidden_dim=config["lstm"]["hidden"],
        num_layers=config["lstm"]["layers"]
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=float(config.get("lr", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4))
    )
    
    max_epochs = 2 if args.fast else config.get("max_epochs", 100)
    patience = config.get("patience", 10)
    best_val_auc = -1.0
    epochs_without_improvement = 0
    
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs("results/metrics/curves", exist_ok=True)
    csv_path = f"results/metrics/curves/b1_uav_seed{args.seed}.csv"
    
    with open(csv_path, "w") as f:
        f.write("epoch,train_loss,val_auc,time_s\n")
        
    for epoch in range(max_epochs):
        start_t = time.time()
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        
        for batch in train_loader:
            x, y, mask = [b.to(device) for b in batch]
            optimizer.zero_grad()
            logits = model(x)
            
            bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device) if pos_weight else None, reduction='none')
            loss = bce_loss(logits, y.float())
            loss = (loss * mask.float()).sum() / (mask.float().sum() + 1e-8)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss_sum += loss.item()
            train_batches += 1
            
        train_loss = train_loss_sum / train_batches if train_batches > 0 else 0.0
        
        model.eval()
        all_logits = []
        all_y = []
        with torch.no_grad():
            for batch in val_loader:
                x, y, mask = [b.to(device) for b in batch]
                logits = model(x)
                all_logits.append(logits[mask].cpu())
                all_y.append(y[mask].cpu())
                
        if all_logits:
            all_logits = torch.cat(all_logits).numpy()
            all_y = torch.cat(all_y).numpy()
        else:
            all_logits = np.array([0.5])
            all_y = np.array([0])
            
        if len(set(all_y)) > 1:
            val_auc = roc_auc_score(all_y, all_logits)
        else:
            val_auc = 0.5
            
        epoch_time = time.time() - start_t
        logger.info(f"[B1 UAV] Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | {epoch_time:.1f}s")
        
        with open(csv_path, "a") as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_auc:.6f},{epoch_time:.2f}\n")
            
        if val_auc > best_val_auc:
            best_val_auc = val_auc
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
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "uav":
        sys.argv.pop(1)
        main_uav()
    else:
        if len(sys.argv) > 1 and sys.argv[1] == "traffic":
            sys.argv.pop(1)
        main_traffic()
