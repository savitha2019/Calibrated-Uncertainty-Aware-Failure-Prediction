"""Loss functions for Traffic and UAV tasks, optimized for PyTorch MPS float32."""

import torch
import torch.nn.functional as F

def pinball_loss(pred_q: torch.Tensor, y: torch.Tensor, quantiles: list[float], mask: torch.Tensor) -> torch.Tensor:
    """Compute the quantile pinball loss.
    
    Args:
        pred_q: (B, horizon, nodes, Q) float32
        y: (B, horizon, nodes) float32
        quantiles: List of Q floats, e.g., (0.1, 0.25, 0.5, 0.75, 0.9)
        mask: (B, horizon, nodes) bool
        
    Returns:
        Scalar float32 loss.
    """
    y_exp = y.unsqueeze(-1)
    mask_exp = mask.unsqueeze(-1)
    
    err = y_exp - pred_q
    
    q_tensor = torch.tensor(quantiles, dtype=pred_q.dtype, device=pred_q.device)
    
    loss = torch.max((q_tensor - 1.0) * err, q_tensor * err)
    
    # Apply mask (missing positions contribute zero)
    loss = loss * mask_exp
    
    valid_count = mask_exp.sum()
    if valid_count == 0:
        return torch.tensor(0.0, dtype=pred_q.dtype, device=pred_q.device, requires_grad=True)
        
    return loss.sum() / valid_count

def bce_failure_loss(logits: torch.Tensor, y_fail: torch.Tensor, mask: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    """Compute BCE for failure prediction with optional pos_weight.
    
    Args:
        logits: (B,) float32
        y_fail: (B,) int32 or float32
        mask: (B,) bool
        pos_weight: float for class imbalance
    """
    valid_logits = logits[mask]
    valid_y = y_fail[mask].to(valid_logits.dtype)
    
    if len(valid_logits) == 0:
        return torch.tensor(0.0, dtype=logits.dtype, device=logits.device, requires_grad=True)
        
    weight_tensor = None
    if pos_weight is not None:
        weight_tensor = torch.tensor([pos_weight], dtype=logits.dtype, device=logits.device)
        
    return F.binary_cross_entropy_with_logits(
        valid_logits, valid_y, pos_weight=weight_tensor
    )

def calibration_regularizer(pred_q: torch.Tensor, y: torch.Tensor, quantiles: list[float], mask: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """Differentiable surrogate of reliability-diagram MSE for traffic.
    
    This is the L_calibration term of L = 0.4*L_pinball + 0.4*L_BCE + 0.2*L_calibration.
    
    Args:
        pred_q: (B, horizon, nodes, Q) float32
        y: (B, horizon, nodes) float32
        quantiles: list of Q floats
        mask: (B, horizon, nodes) bool
        temperature: float for sigmoid sharpness
    """
    y_exp = y.unsqueeze(-1)
    mask_exp = mask.unsqueeze(-1)
    
    # smooth indicator of y <= pred_q  => pred_q - y >= 0
    indicator = torch.sigmoid((pred_q - y_exp) / temperature)
    
    # Apply mask
    indicator = indicator * mask_exp
    
    valid_count = mask_exp.sum(dim=(0, 1, 2)) # Shape: (Q,)
    valid_count = valid_count.clamp(min=1.0)
    
    # Empirical coverage per quantile
    coverage = indicator.sum(dim=(0, 1, 2)) / valid_count
    
    q_tensor = torch.tensor(quantiles, dtype=pred_q.dtype, device=pred_q.device)
    
    return torch.mean((coverage - q_tensor) ** 2)

def uav_calibration_reg(logits: torch.Tensor, y_fail: torch.Tensor, mask: torch.Tensor, n_bins: int = 10, temperature: float = 10.0) -> torch.Tensor:
    """Differentiable Brier Reliability decomposition for UAV classification.
    
    This is the L_calibration term for the UAV branch.
    """
    valid_logits = logits[mask]
    valid_y = y_fail[mask].to(valid_logits.dtype)
    
    if len(valid_logits) == 0:
        return torch.tensor(0.0, dtype=logits.dtype, device=logits.device, requires_grad=True)
        
    p = torch.sigmoid(valid_logits)
    
    # Create bin centers
    c = (torch.arange(n_bins, dtype=p.dtype, device=p.device) + 0.5) / n_bins
    # shape (N, 1) and (1, K)
    p_exp = p.unsqueeze(1)
    c_exp = c.unsqueeze(0)
    
    # Soft assignments
    # dist shape: (N, K)
    dist = - (p_exp - c_exp) ** 2 * temperature
    w = F.softmax(dist, dim=1)
    
    # Bin weights
    W_k = w.sum(dim=0) # (K,)
    
    # Avoid division by zero
    W_k_safe = W_k.clamp(min=1e-7)
    
    # P_k and Y_k
    P_k = (w * p_exp).sum(dim=0) / W_k_safe
    Y_k = (w * valid_y.unsqueeze(1)).sum(dim=0) / W_k_safe
    
    # Reliability
    W_total = W_k.sum().clamp(min=1e-7)
    rel = (W_k / W_total) * ((P_k - Y_k) ** 2)
    
    return rel.sum()

def total_loss_traffic(pred_q: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, 
                       quantiles: list[float], weight_pinball: float = 1.0, 
                       weight_calib: float = 0.0) -> torch.Tensor:
    """Assemble weighted sum for traffic."""
    l_pinball = pinball_loss(pred_q, y, quantiles, mask)
    loss = weight_pinball * l_pinball
    
    if weight_calib > 0.0:
        l_calib = calibration_regularizer(pred_q, y, quantiles, mask)
        loss = loss + weight_calib * l_calib
        
    return loss

def total_loss_uav(logits: torch.Tensor, y_fail: torch.Tensor, mask: torch.Tensor,
                   pos_weight: float | None = None,
                   weight_bce: float = 1.0, weight_calib: float = 0.0) -> torch.Tensor:
    """Assemble weighted sum for UAV."""
    l_bce = bce_failure_loss(logits, y_fail, mask, pos_weight)
    loss = weight_bce * l_bce
    
    if weight_calib > 0.0:
        l_calib = uav_calibration_reg(logits, y_fail, mask)
        loss = loss + weight_calib * l_calib
        
    return loss

def masked_mae(preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked Mean Absolute Error."""
    mask = mask.bool()
    if not mask.any():
        return torch.tensor(0.0, device=preds.device, requires_grad=True)
    loss = torch.abs(preds - labels)
    loss = loss[mask]
    return loss.mean()
