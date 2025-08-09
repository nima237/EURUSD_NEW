# losses.py
import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import Optional

def corn_bce_loss(logits: torch.Tensor, y: torch.Tensor, pos_w: torch.Tensor) -> torch.Tensor:
    """
    CORN (Consistent Rank Logits) BCE loss for ordinal classification.
    
    Args:
        logits: (B, 2) logits for thresholds
        y: (B,) target labels in {0, 1, 2}
        pos_w: (2,) positive weights for class balancing
    
    Returns:
        loss: scalar loss value
    """
    # Create binary targets
    t1 = (y >= 1).float()  # P(y >= 1)
    t2 = (y >= 2).float()  # P(y >= 2)
    
    # Clamp pos_weights to prevent extreme values
    pos_w = torch.clamp(pos_w, 0.1, 10.0)
    
    # Binary cross entropy with logits
    b1 = F.binary_cross_entropy_with_logits(logits[:, 0], t1, pos_weight=pos_w[0])
    b2 = F.binary_cross_entropy_with_logits(logits[:, 1], t2, pos_weight=pos_w[1])
    
    # Check for NaN and handle
    if torch.isnan(b1) or torch.isnan(b2):
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    
    return 0.5 * (b1 + b2)

def corn_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert CORN logits to class probabilities.
    
    Args:
        logits: (B, 2) logits for thresholds
    
    Returns:
        probs: (B, 3) class probabilities
    """
    # Apply sigmoid to get cumulative probabilities
    cum_probs = torch.sigmoid(logits)  # (B, 2)
    
    # Convert to class probabilities
    p0 = 1 - cum_probs[:, 0]  # P(y = 0)
    p1 = cum_probs[:, 0] - cum_probs[:, 1]  # P(y = 1)
    p2 = cum_probs[:, 1]  # P(y = 2)
    
    return torch.stack([p0, p1, p2], dim=1)

def corn_logits_to_probs_seq(logits_seq: torch.Tensor) -> torch.Tensor:
    """
    Convert sequence of CORN logits to class probabilities.
    
    Args:
        logits_seq: (B, L, 2) logits for thresholds
    
    Returns:
        probs: (B, L, 3) class probabilities
    """
    B, L, _ = logits_seq.shape
    logits_flat = logits_seq.view(B * L, 2)
    probs_flat = corn_logits_to_probs(logits_flat)
    return probs_flat.view(B, L, 3)

def temporal_consistency_loss(probs_seq: torch.Tensor, lambda_tc: float = 0.05) -> torch.Tensor:
    """
    Temporal consistency loss using Jensen-Shannon divergence.
    
    Args:
        probs_seq: (B, L, C) sequence of probabilities
        lambda_tc: weight for temporal consistency
    
    Returns:
        loss: scalar loss value
    """
    if lambda_tc == 0:
        return torch.tensor(0.0, device=probs_seq.device)
    
    B, L, C = probs_seq.shape
    if L < 2:
        return torch.tensor(0.0, device=probs_seq.device)
    
    # Compute JS divergence between consecutive timesteps
    p_t = probs_seq[:, :-1]  # (B, L-1, C)
    p_t1 = probs_seq[:, 1:]  # (B, L-1, C)
    
    # Jensen-Shannon divergence: 0.5 * (KL(p||m) + KL(q||m)) where m = 0.5*(p+q)
    m = 0.5 * (p_t + p_t1)
    
    # Add small epsilon to avoid log(0)
    eps = 1e-8
    p_t = p_t + eps
    p_t1 = p_t1 + eps
    m = m + eps
    
    # KL divergence
    kl1 = torch.sum(p_t * torch.log(p_t / m), dim=-1)
    kl2 = torch.sum(p_t1 * torch.log(p_t1 / m), dim=-1)
    
    # JS divergence
    js_div = 0.5 * (kl1 + kl2)
    
    return lambda_tc * js_div.mean()

def prior_regularization_loss(probs: torch.Tensor, prior: torch.Tensor, lambda_prior: float = 0.005) -> torch.Tensor:
    """
    Prior regularization loss using KL divergence.
    
    Args:
        probs: (B, C) batch probabilities
        prior: (C,) prior distribution
        lambda_prior: weight for prior regularization
    
    Returns:
        loss: scalar loss value
    """
    if lambda_prior == 0:
        return torch.tensor(0.0, device=probs.device)
    
    # Compute batch mean
    batch_mean = probs.mean(dim=0)  # (C,)
    
    # KL divergence: KL(batch_mean || prior)
    eps = 1e-8
    batch_mean = batch_mean + eps
    prior = prior + eps
    
    kl_div = torch.sum(batch_mean * torch.log(batch_mean / prior))
    
    return lambda_prior * kl_div

def focal_loss(probs: torch.Tensor, y: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    """
    Focal loss for handling class imbalance.
    
    Args:
        probs: (B, C) class probabilities
        y: (B,) target labels
        gamma: focusing parameter
    
    Returns:
        loss: scalar loss value
    """
    # Get probability of correct class
    probs_correct = probs[torch.arange(len(y)), y]
    
    # Focal weight
    focal_weight = (1 - probs_correct) ** gamma
    
    # Cross entropy
    ce_loss = F.cross_entropy(torch.log(probs + 1e-8), y, reduction='none')
    
    return (focal_weight * ce_loss).mean()

def ce_loss(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """
    Standard cross-entropy loss with optional label smoothing.
    
    Args:
        logits: (B, C) logits
        y: (B,) target labels
        label_smoothing: label smoothing factor (0.0 = no smoothing)
    
    Returns:
        loss: scalar loss value
    """
    return F.cross_entropy(logits, y, label_smoothing=label_smoothing) 