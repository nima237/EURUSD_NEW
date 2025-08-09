#!/usr/bin/env python3
"""
Sequential Transformer - Designed from Scratch to Beat LSTM
Philosophy: Combine LSTM's sequential strength with Transformer's pattern recognition

Key Design Principles:
1. Sequential processing with causal attention (like LSTM)
2. Minimal complexity - only what's proven to work
3. Strong temporal bias - recent timesteps matter more
4. No variable selection - direct feature usage
5. Residual connections for gradient flow
6. Simple but effective pooling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class CausalSelfAttention(nn.Module):
    """Causal self-attention that respects temporal order."""
    
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=1000):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # Single linear layer for Q, K, V (more efficient)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # Causal mask - upper triangular matrix
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        )
        
        # Temporal decay - recent timesteps get more weight
        self.temporal_decay = nn.Parameter(torch.tensor(0.1))
        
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
        
        # Apply temporal decay - recent timesteps get exponentially more weight
        time_positions = torch.arange(T, device=x.device).float()
        time_distances = time_positions.unsqueeze(1) - time_positions.unsqueeze(0)
        time_weights = torch.exp(-self.temporal_decay * torch.clamp(time_distances, min=0))
        scores = scores + torch.log(time_weights + 1e-8)
        
        # Attention weights and output
        attn = torch.nn.functional.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, v)  # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        
        return self.out_proj(out)

class SequentialBlock(nn.Module):
    """Sequential transformer block with residual connections."""
    
    def __init__(self, d_model, n_heads, dropout=0.1, ff_mult=4):
        super().__init__()
        
        self.attention = CausalSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # Attention with residual
        x = x + self.attention(self.norm1(x))
        # Feed-forward with residual
        x = x + self.ff(self.norm2(x))
        return x

class SequentialTransformer(nn.Module):
    """
    Sequential Transformer - Simple but Effective
    
    Design principles:
    - Causal attention respects temporal order
    - Minimal layers but sufficient capacity
    - Strong inductive bias for time series
    - Simple pooling strategy
    """
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=2, dropout=0.1, seq_len=45):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.seq_len = seq_len
        
        # Input projection - direct feature mapping
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        
        # Positional encoding - learnable and simple
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        
        # Sequential transformer blocks
        self.blocks = nn.ModuleList([
            SequentialBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Temporal pooling - weighted combination of all timesteps
        self.temporal_pooling = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1)
        )
        
        # Classification head - simple and effective
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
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
        """Initialize classifier with class priors - proven to help."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                # Initialize the final layer bias with log priors
                self.classifier[-1].bias.data = log_priors
                print(f"Initialized classifier with priors: {class_probs.numpy()}")
    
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
        
        # Temporal pooling - learn which timesteps are most important
        pool_weights = self.temporal_pooling(x)  # (B, T, 1)
        pool_weights = torch.nn.functional.softmax(pool_weights.squeeze(-1), dim=1)  # (B, T)
        
        # Weighted sum of all timesteps
        pooled = torch.sum(x * pool_weights.unsqueeze(-1), dim=1)  # (B, d_model)
        
        # Classification
        logits = self.classifier(pooled)  # (B, num_classes)
        
        return {
            'logits': logits,
            'pool_weights': pool_weights,
            'representations': pooled
        }
    
    def get_representation(self, x):
        """Get learned representations for analysis."""
        with torch.no_grad():
            output = self.forward(x)
            return output['representations']