"""Bayesian LSTM for UAV failure onset prediction with MC-Dropout inference."""

import torch
import torch.nn as nn

from cufp.utils.device import empty_cache

class BayesianLSTM(nn.Module):
    def __init__(self, in_channels: int, lstm_hidden: int = 128, lstm_layers: int = 2, dropout_p: float = 0.2):
        super().__init__()
        
        self.dropout_p = dropout_p
        
        # Explicit dropout on input
        self.input_dropout = nn.Dropout(p=dropout_p)
        
        # LSTM implicitly applies dropout between its layers
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout_p if lstm_layers > 1 else 0.0
        )
        
        # Explicit dropout on the final hidden state
        self.head_dropout = nn.Dropout(p=dropout_p)
        
        self.head = nn.Linear(lstm_hidden, 1)
        
    def enable_mc_dropout(self) -> None:
        """Force ONLY Dropout and LSTM modules into train mode for MC sampling."""
        for m in self.modules():
            if isinstance(m, nn.Dropout) or isinstance(m, nn.LSTM):
                m.train()
                
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C) float32
            
        Returns:
            logits: (B,) float32
        """
        x = self.input_dropout(x)
        
        # LSTM output: (B, T, hidden)
        out, (h_n, c_n) = self.lstm(x)
        
        # Extract last hidden state
        last_h = h_n[-1] # (B, hidden)
        
        last_h = self.head_dropout(last_h)
        logits = self.head(last_h).squeeze(-1) # (B,)
        
        return logits
        
    def mc_forward(self, x: torch.Tensor, k: int = 50, chunk_size: int = 10) -> torch.Tensor:
        """Run stochastic forward passes using MC-Dropout.
        
        Returns:
            probs: (k, B) float32 probabilities.
        """
        # Ensure eval mode first (freezes BatchNorms if any)
        self.eval()
        self.enable_mc_dropout()
        
        device = x.device
        B = x.shape[0]
        
        probs_all = torch.zeros(k, B, dtype=x.dtype, device=device)
        
        with torch.no_grad():
            for i in range(0, k, chunk_size):
                current_chunk = min(chunk_size, k - i)
                
                # Repeat x for the chunk to batch computation
                x_chunk = x.repeat(current_chunk, 1, 1) # (chunk*B, T, C)
                
                logits = self(x_chunk) # (chunk*B,)
                p = torch.sigmoid(logits)
                
                p = p.view(current_chunk, B)
                probs_all[i : i + current_chunk] = p
                
                # MPS Memory Management
                empty_cache()
                
        return probs_all

def analyze_predictive_distribution(mc_probs: torch.Tensor, threshold: float = 0.5) -> dict:
    """Analyze the (k, B) probability distribution.
    
    Args:
        mc_probs: (k, B) tensor. B corresponds to sequential sliding windows.
        threshold: failure onset threshold.
        
    Returns:
        Dict with mean probability, epistemic std, and TTF predictive distribution.
    """
    mean_prob = mc_probs.mean(dim=0)
    epistemic_std = mc_probs.std(dim=0)
    
    # First-passage over threshold for each of the k passes
    # mc_probs > threshold gives (k, B) boolean tensor
    # argmax on dim=1 finds the FIRST true index. 
    # If a row has no Trues, argmax returns 0, so we must filter those.
    exceeds = (mc_probs > threshold)
    has_failure = exceeds.any(dim=1)
    
    first_passage = exceeds.to(torch.int).argmax(dim=1)
    
    # Only keep valid passages
    valid_passages = first_passage[has_failure]
    
    return {
        "mean_prob": mean_prob,
        "epistemic_std": epistemic_std,
        "first_passage_indices": valid_passages
    }
