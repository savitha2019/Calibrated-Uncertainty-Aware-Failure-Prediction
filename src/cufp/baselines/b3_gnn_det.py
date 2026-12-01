"""Baseline 3: Deterministic DCGRU (Traffic Only)."""

import os
import time
import argparse
import torch
import torch.nn as nn
from torch_geometric.utils import add_self_loops
from loguru import logger

from cufp.utils.io import load_yaml
from cufp.utils.device import get_device, empty_cache
from cufp.data.datasets import get_traffic_loader
from cufp.models.losses import masked_mae

class DCRNNCell(nn.Module):
    """Diffusion Convolutional GRU Cell."""
    def __init__(self, in_channels: int, hidden_dim: int, K: int = 2):
        super().__init__()
        self.K = K
        self.hidden_dim = hidden_dim
        
        # Gates (reset, update)
        self.fc_gates = nn.Linear((in_channels + hidden_dim) * (2 * K + 1), 2 * hidden_dim)
        # Candidate
        self.fc_cand = nn.Linear((in_channels + hidden_dim) * (2 * K + 1), hidden_dim)
        
    def _diffusion_conv(self, x, P_fwd, P_bwd):
        """
        x: (B, N, C)
        P_fwd: (N, N) sparse Transition matrix (forward)
        P_bwd: (N, N) sparse Transition matrix (backward)
        returns: (B, N, C * (2*K + 1))
        """
        B, N, C = x.shape
        out = [x]
        
        # We need to do sparse-dense matrix multiplication: (N, N) @ (N, B*C) -> (N, B*C)
        x_reshaped = x.permute(1, 0, 2).reshape(N, B * C)
        
        x_fwd = x_reshaped
        x_bwd = x_reshaped
        
        for k in range(1, self.K + 1):
            x_fwd = P_fwd.matmul(x_fwd)
            out.append(x_fwd.reshape(N, B, C).permute(1, 0, 2))
            
            x_bwd = P_bwd.matmul(x_bwd)
            out.append(x_bwd.reshape(N, B, C).permute(1, 0, 2))
            
        return torch.cat(out, dim=-1)

    def forward(self, x, h, P_fwd, P_bwd):
        """
        x: (B, N, in_channels)
        h: (B, N, hidden_dim)
        """
        inputs = torch.cat([x, h], dim=-1) # (B, N, in_channels + hidden_dim)
        
        diffused = self._diffusion_conv(inputs, P_fwd, P_bwd) # (B, N, (in+hid)*(2K+1))
        
        gates = torch.sigmoid(self.fc_gates(diffused)) # (B, N, 2*hidden_dim)
        r, u = torch.split(gates, self.hidden_dim, dim=-1)
        
        cand_inputs = torch.cat([x, r * h], dim=-1)
        cand_diffused = self._diffusion_conv(cand_inputs, P_fwd, P_bwd)
        c = torch.tanh(self.fc_cand(cand_diffused)) # (B, N, hidden_dim)
        
        h_next = u * h + (1.0 - u) * c
        return h_next

class DCGRUModel(nn.Module):
    def __init__(self, num_nodes: int, in_channels: int = 1, hidden_dim: int = 64, num_layers: int = 2, K: int = 2, out_steps: int = 12):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Stacked DCGRU cells
        self.cells = nn.ModuleList()
        self.cells.append(DCRNNCell(in_channels, hidden_dim, K=K))
        for _ in range(1, num_layers):
            self.cells.append(DCRNNCell(hidden_dim, hidden_dim, K=K))
            
        self.fc = nn.Linear(hidden_dim, out_steps)
        
    def _compute_random_walk_matrix(self, edge_index, edge_weight, num_nodes):
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value=1.0, num_nodes=num_nodes)
        
        # Forward Transition Matrix (Out-Degree Normalized)
        deg_out = torch.zeros(num_nodes, device=edge_index.device).scatter_add_(0, edge_index[0], edge_weight)
        deg_out_inv = deg_out.pow(-1.0)
        deg_out_inv[deg_out_inv == float('inf')] = 0
        edge_weight_fwd = deg_out_inv[edge_index[0]] * edge_weight
        
        P_fwd = torch.zeros((num_nodes, num_nodes), device=edge_index.device)
        P_fwd[edge_index[0], edge_index[1]] = edge_weight_fwd
        
        # Backward Transition Matrix (In-Degree Normalized)
        deg_in = torch.zeros(num_nodes, device=edge_index.device).scatter_add_(0, edge_index[1], edge_weight)
        deg_in_inv = deg_in.pow(-1.0)
        deg_in_inv[deg_in_inv == float('inf')] = 0
        edge_weight_bwd = deg_in_inv[edge_index[1]] * edge_weight
        
        P_bwd = torch.zeros((num_nodes, num_nodes), device=edge_index.device)
        P_bwd[edge_index[1], edge_index[0]] = edge_weight_bwd
        
        return P_fwd, P_bwd

    def forward(self, x, edge_index, edge_weight):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        
        P_fwd, P_bwd = self._compute_random_walk_matrix(edge_index, edge_weight, N)
        
        h = [torch.zeros(B, N, self.hidden_dim, device=x.device) for _ in range(self.num_layers)]
        
        for t in range(T):
            x_t = x[:, t, :, :] # (B, N, C)
            for l, cell in enumerate(self.cells):
                h[l] = cell(x_t, h[l], P_fwd, P_bwd)
                x_t = h[l]
                
        # Use last layer hidden state
        last_hidden = h[-1] # (B, N, hidden_dim)
        pred = self.fc(last_hidden) # (B, N, out_steps)
        return pred.permute(0, 2, 1) # (B, out_steps, N)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines/b3.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="results/models/baselines/b3_dcgru/")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    torch.manual_seed(args.seed)
    device = get_device()
    
    dataset_name = config.get("dataset", "metr-la")
    train_loader = get_traffic_loader(dataset_name, "train", args.config, fast_dev_run=args.fast)
    val_loader = get_traffic_loader(dataset_name, "val", args.config, fast_dev_run=args.fast)
    
    import numpy as np
    graph_data = np.load(f"data/processed/{dataset_name}/graph.npz")
    edge_index = torch.from_numpy(graph_data["edge_index"]).to(device)
    edge_weight = torch.from_numpy(graph_data["edge_weight"]).float().to(device)
    num_nodes = int(edge_index.max().item() + 1)
    
    model = DCGRUModel(
        num_nodes=num_nodes,
        in_channels=1, 
        hidden_dim=config["lstm"]["hidden"] // 2, # Halve hidden dim to match param count approx (~64 instead of 128)
        num_layers=config["lstm"]["layers"],
        K=2,
        out_steps=config["horizon"]
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"DCGRU Model Parameter Count: {total_params}")
    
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
    csv_path = f"results/metrics/curves/b3_dcgru_seed{args.seed}.csv"
    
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
            pred = model(x, edge_index, edge_weight)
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
                pred = model(x, edge_index, edge_weight)
                loss = masked_mae(pred, y, mask)
                val_loss_sum += loss.item()
                val_batches += 1
                
        val_loss = val_loss_sum / val_batches if val_batches > 0 else float('inf')
        scheduler.step(val_loss)
        
        epoch_time = time.time() - start_t
        logger.info(f"[B3 DCGRU] Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | {epoch_time:.1f}s")
        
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
