#!/usr/bin/env python3
"""
Optimized TFT Model v2 - Designed to Beat LSTM
Simplified architecture matching LSTM's successful approach
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class OptimizedVariableSelection(nn.Module):
    """Simplified variable selection focused on performance."""
    
    def __init__(self, input_dim, hidden_dim, dropout=0.2):
        super().__init__()
        
        # Simple but effective variable selection
        self.selection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        # Feature transformation
        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.3)
        )
        
    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape
        
        # Variable importance (same for all timesteps - simpler)
        importance = self.selection(x.mean(dim=1))  # (B, input_dim)
        importance = importance.unsqueeze(1).expand(-1, seq_len, -1)  # (B, seq_len, input_dim)
        
        # Apply selection and transform
        selected = x * importance
        transformed = self.transform(selected)
        
        return transformed, importance.mean(dim=1)  # Return mean importance for monitoring

class OptimizedAttention(nn.Module):
    """Simplified multi-head attention optimized for time series."""
    
    def __init__(self, d_model, n_heads, dropout=0.2):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Single linear layer for efficiency
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, seq_len, d_k)
        
        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention
        out = torch.matmul(attn, v)  # (B, n_heads, seq_len, d_k)
        out = out.transpose(1, 2).contiguous().reshape(batch_size, seq_len, d_model)
        
        # Output projection and residual
        out = self.out(out)
        out = self.layer_norm(x + self.dropout(out))
        
        return out

class OptimizedTFTLayer(nn.Module):
    """Single TFT layer optimized for performance."""
    
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.2):
        super().__init__()
        
        self.attention = OptimizedAttention(d_model, n_heads, dropout)
        
        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout * 0.3)
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # Attention
        attn_out = self.attention(x)
        
        # Feed-forward with residual
        ff_out = self.ff(attn_out)
        out = self.layer_norm(attn_out + ff_out)
        
        return out

class OptimizedTFTModel(nn.Module):
    """
    Optimized TFT Model designed to beat LSTM performance.
    Key optimizations:
    - Simplified architecture
    - Matched to LSTM's successful hyperparameters
    - Focused on what matters most
    """
    
    def __init__(self, input_dim, num_classes=3, d_model=128, n_heads=4, n_layers=2, 
                 dropout=0.2, seq_len=45):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Variable selection (key TFT feature)
        self.variable_selection = OptimizedVariableSelection(input_dim, d_model, dropout)
        
        # Positional encoding (simpler approach)
        self.pos_encoding = nn.Parameter(torch.randn(seq_len, d_model) * 0.02)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            OptimizedTFTLayer(d_model, n_heads, d_model * 2, dropout)
            for _ in range(n_layers)
        ])
        
        # Output processing (match LSTM's approach)
        self.temporal_pooling = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Final classifier (simplified)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Calibration (from successful TFT)
        self.temperature = nn.Parameter(torch.ones(1))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with proven approach."""
        if isinstance(module, nn.Linear):
            if module.out_features == self.num_classes:
                nn.init.xavier_uniform_(module.weight, gain=0.1)
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize with class priors like successful models."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.class_bias.data = log_priors
                self.classifier[-1].bias.data = log_priors
    
    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape
        
        # Variable selection (key TFT advantage)
        x_selected, importance = self.variable_selection(x)  # (B, seq_len, d_model)
        
        # Add positional encoding
        if seq_len <= self.seq_len:
            pos_enc = self.pos_encoding[:seq_len].unsqueeze(0).expand(batch_size, -1, -1)
            x_selected = x_selected + pos_enc
        
        # Transformer layers
        hidden = x_selected
        for layer in self.layers:
            hidden = layer(hidden)
        
        # Temporal pooling (attention-based like successful TFT)
        attn_weights = self.temporal_pooling(hidden)  # (B, seq_len, 1)
        pooled = (hidden * attn_weights).sum(dim=1)  # (B, d_model)
        
        # Classification
        logits = self.classifier(pooled)
        
        # Calibration
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        return {
            'logits': logits,
            'h_last': pooled,
            'h_seq': hidden,
            'selection_weights': importance,
            'attention_weights': attn_weights.squeeze(-1),
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach()
        }
    
    def get_representation(self, x):
        """Get learned representations."""
        with torch.no_grad():
            output = self.forward(x)
            return output['h_last']