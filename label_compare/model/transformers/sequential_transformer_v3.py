#!/usr/bin/env python3
"""
Sequential Transformer v3 - Simple Anti-Collapse
Based on working v1 architecture with minimal, effective anti-collapse mechanisms

Key principles:
1. Keep v1's proven architecture (MCC=0.0968)
2. Add ONLY essential anti-collapse mechanisms
3. Avoid over-engineering that caused v2 failure
4. Focus on stability and consistent class usage
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class SimpleCausalAttention(nn.Module):
    """Simple causal self-attention with anti-collapse features."""
    
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=1000):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Single linear layer for Q, K, V (proven efficient)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        )
        
        # Simple temporal decay (proven to work)
        self.temporal_decay = nn.Parameter(torch.tensor(0.1))
        
        # Anti-collapse: attention diversity regularization
        self.diversity_strength = nn.Parameter(torch.tensor(0.01))
        
    def forward(self, x):
        B, T, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x)  # (B, T, 3*C)
        qkv = qkv.reshape(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, T, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask
        if T <= self.causal_mask.size(0):
            mask = self.causal_mask[:T, :T]
            scores = scores.masked_fill(mask, float('-inf'))
        
        # Apply temporal decay
        time_positions = torch.arange(T, device=x.device).float()
        time_distances = time_positions.unsqueeze(1) - time_positions.unsqueeze(0)
        time_weights = torch.exp(-self.temporal_decay * torch.clamp(time_distances, min=0))
        scores = scores + torch.log(time_weights + 1e-8)
        
        # Anti-collapse: add small random noise to prevent identical attention patterns
        if self.training:
            noise = torch.randn_like(scores) * self.diversity_strength * 0.01
            scores = scores + noise
        
        # Attention weights and output
        attn = torch.nn.functional.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, v)  # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        
        return self.out_proj(out)

class SimpleSequentialBlock(nn.Module):
    """Simple sequential block with minimal anti-collapse features."""
    
    def __init__(self, d_model, n_heads, dropout=0.1, ff_mult=4):
        super().__init__()
        
        self.attention = SimpleCausalAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # Simple feed-forward with anti-collapse dropout scheduling
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
        # Anti-collapse: learnable residual scaling
        self.residual_scale = nn.Parameter(torch.ones(1))
        
    def forward(self, x):
        # Attention with scaled residual (anti-collapse)
        attn_out = self.attention(self.norm1(x))
        x = x + self.residual_scale * attn_out
        
        # Feed-forward with residual
        ff_out = self.ff(self.norm2(x))
        x = x + ff_out
        
        return x

class SequentialTransformerV3(nn.Module):
    """
    Sequential Transformer v3 - Simple and Stable
    
    Key improvements over v1:
    1. Simple attention diversity regularization
    2. Learnable residual scaling
    3. Enhanced class bias initialization
    4. Adaptive dropout during training
    5. Entropy-based anti-collapse monitoring
    """
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=2, dropout=0.1, seq_len=45):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.seq_len = seq_len
        
        # Input projection - direct feature mapping (proven)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        
        # Positional encoding - simple and effective
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        
        # Sequential transformer blocks (proven architecture)
        self.blocks = nn.ModuleList([
            SimpleSequentialBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Simple temporal pooling (proven)
        self.temporal_pooling = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1)
        )
        
        # Simple classification head with anti-collapse bias
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Anti-collapse: enhanced class bias (learnable and stronger)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.bias_strength = nn.Parameter(torch.tensor(1.0))
        
        # Anti-collapse: entropy monitoring for training
        self.register_buffer('prediction_entropy_ema', torch.tensor(0.0))
        self.entropy_momentum = 0.99
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifier with stronger class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                # Initialize class bias with stronger priors
                self.class_bias.data = log_priors * 2.0  # Stronger initialization
                # Also initialize final classifier bias
                self.classifier[-1].bias.data = log_priors * 0.5
                print(f"Initialized with enhanced priors: {class_probs.numpy()}")
    
    def forward(self, x):
        B, T, F = x.shape
        
        # Input projection and normalization
        x = self.input_proj(x)  # (B, T, d_model)
        x = self.input_norm(x)
        
        # Add positional encoding
        if T <= self.pos_embedding.size(1):
            x = x + self.pos_embedding[:, :T, :]
        
        # Apply sequential transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final normalization
        x = self.final_norm(x)
        
        # Temporal pooling with proven strategy
        pool_weights = self.temporal_pooling(x)  # (B, T, 1)
        pool_weights = torch.nn.functional.softmax(pool_weights.squeeze(-1), dim=1)  # (B, T)
        
        # Weighted sum of all timesteps
        pooled = torch.sum(x * pool_weights.unsqueeze(-1), dim=1)  # (B, d_model)
        
        # Classification with enhanced class bias
        logits = self.classifier(pooled)  # (B, num_classes)
        logits = logits + self.bias_strength * self.class_bias
        
        # Anti-collapse: monitor prediction entropy during training
        if self.training:
            with torch.no_grad():
                probs = torch.nn.functional.softmax(logits, dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()
                self.prediction_entropy_ema = (self.entropy_momentum * self.prediction_entropy_ema + 
                                             (1 - self.entropy_momentum) * entropy)
        
        return {
            'logits': logits,
            'pool_weights': pool_weights,
            'representations': pooled,
            'prediction_entropy': getattr(self, 'prediction_entropy_ema', torch.tensor(0.0))
        }
    
    def get_representation(self, x):
        """Get learned representations for analysis."""
        with torch.no_grad():
            output = self.forward(x)
            return output['representations']
    
    def get_collapse_metrics(self):
        """Get anti-collapse monitoring metrics."""
        return {
            'prediction_entropy': self.prediction_entropy_ema.item(),
            'class_bias_strength': self.bias_strength.item(),
            'class_bias_values': self.class_bias.data.cpu().numpy()
        }