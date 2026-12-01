"""GAT-LSTM spatial-temporal encoder with non-crossing quantile head for PyTorch MPS."""

import time
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from cufp.utils.io import load_yaml

class GATLSTMQuantile(nn.Module):
    def __init__(self, 
                 in_channels: int = 1, 
                 gat_hidden: int = 64, 
                 gat_heads: int = 8, 
                 lstm_hidden: int = 128, 
                 lstm_layers: int = 2, 
                 out_steps: int = 12, 
                 quantiles: int = 5, 
                 dropout: float = 0.1):
        super().__init__()
        
        self.out_steps = out_steps
        self.quantiles = quantiles
        
        # Spatial Encoder: 2x GATConv
        # Layer 1: heads concatenated, then projected down
        self.gat1 = GATConv(in_channels, gat_hidden // gat_heads, heads=gat_heads, concat=True, dropout=dropout)
        self.proj1 = nn.Linear(gat_hidden, gat_hidden)
        
        self.gat2 = GATConv(gat_hidden, gat_hidden // gat_heads, heads=gat_heads, concat=True, dropout=dropout)
        self.proj2 = nn.Linear(gat_hidden, gat_hidden)
        
        self.dropout = nn.Dropout(dropout)
        
        # Temporal Encoder: LSTM
        self.lstm = nn.LSTM(
            input_size=gat_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0
        )
        
        # Head: MLP
        self.mlp = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(128, out_steps * quantiles)
        )
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None, return_attention: bool = False):
        """
        Args:
            x: (B, T, N, F)
            edge_index: (2, E)
            edge_weight: (E,)
            
        Returns:
            pred_q: (B, out_steps, N, Q)
            (optional) attn_weights: attention weights from GAT layer 2
        """
        B, T, N, F_in = x.shape
        
        # 1. Fold B*T for Spatial Encoder
        x_flat = x.view(B * T, N, F_in)
        
        # Manual batching of static edge_index
        # offset shape: (B*T, 1, 1)
        offset = (torch.arange(B * T, device=x.device) * N).view(-1, 1, 1)
        # batched_edge_index: (2, B*T*E)
        batched_edge_index = (edge_index.unsqueeze(0) + offset).transpose(0, 1).reshape(2, -1)
        
        batched_edge_weight = None
        if edge_weight is not None:
            batched_edge_weight = edge_weight.repeat(B * T)
            
        # Reshape x_flat to (B*T*N, F_in)
        h = x_flat.view(B * T * N, F_in)
        
        # GAT 1
        h = self.gat1(h, batched_edge_index, edge_attr=batched_edge_weight)
        h = F.elu(self.proj1(h))
        h = self.dropout(h)
        
        # GAT 2
        attn_weights = None
        if return_attention:
            h, attn_weights = self.gat2(h, batched_edge_index, edge_attr=batched_edge_weight, return_attention_weights=True)
        else:
            h = self.gat2(h, batched_edge_index, edge_attr=batched_edge_weight)
            
        h = F.elu(self.proj2(h))
        h = self.dropout(h)
        
        # 2. Temporal Encoder
        # h is (B*T*N, gat_hidden). Reshape to (B, T, N, D)
        h = h.view(B, T, N, -1)
        
        # Transpose to (B, N, T, D) then fold nodes to batch -> (B*N, T, D)
        h = h.transpose(1, 2).contiguous().view(B * N, T, -1)
        
        # LSTM
        # output: (B*N, T, lstm_hidden), h_n: (num_layers, B*N, lstm_hidden)
        lstm_out, (h_n, c_n) = self.lstm(h)
        
        # Extract last hidden state from top layer
        last_h = h_n[-1] # (B*N, lstm_hidden)
        
        # 3. Head
        out = self.mlp(last_h) # (B*N, out_steps * Q)
        
        # Reshape
        out = out.view(B, N, self.out_steps, self.quantiles)
        # Transpose to (B, out_steps, N, Q)
        out = out.transpose(1, 2)
        
        # 4. Non-crossing construction
        q_base = out[..., 0:1]
        increments = F.softplus(out[..., 1:])
        q_rest = q_base + torch.cumsum(increments, dim=-1)
        
        pred_q = torch.cat([q_base, q_rest], dim=-1)
        
        if return_attention:
            return pred_q, attn_weights
        return pred_q

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/traffic.yaml")
    args = parser.parse_args()
    
    config = load_yaml(args.config)
    
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")
    
    model = GATLSTMQuantile(
        in_channels=1,
        gat_hidden=config["gat"]["hidden"],
        gat_heads=config["gat"]["heads"],
        lstm_hidden=config["lstm"]["hidden"],
        lstm_layers=config["lstm"]["layers"],
        out_steps=config["horizon"],
        quantiles=len(config["quantiles"])
    ).to(device)
    
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")
    
    # Dummy data
    B = 32
    T = config["history_len"]
    N = 207
    E = N * 3 # roughly
    
    x = torch.randn(B, T, N, 1, dtype=torch.float32, device=device)
    edge_index = torch.randint(0, N, (2, E), dtype=torch.int64, device=device)
    
    # Warmup
    model(x, edge_index)
    
    start = time.time()
    pred_q = model(x, edge_index)
    end = time.time()
    
    print(f"Forward pass time (B=32): {end - start:.4f} seconds")
    print(f"Output shape: {pred_q.shape}")
