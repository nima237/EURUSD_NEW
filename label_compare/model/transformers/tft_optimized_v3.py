#!/usr/bin/env python3
"""
TFT Optimized v3 - High-Impact Fixes to Beat LSTM
Key improvements:
1. Fix double class priors issue (major performance killer)
2. CLS token pooling for stronger temporal aggregation  
3. Time-aware variable selection
4. Focal loss with class balancing
5. Increased capacity (d_model=256, seq_len=96)
6. AdamW optimizer with proper weight decay
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

def focal_loss(logits, targets, alpha=None, gamma=1.5):
    """Focal loss with class balancing."""
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    ce = F.nll_loss(logp, targets, weight=alpha, reduction='none')
    loss = ((1 - p.gather(1, targets.unsqueeze(1)).squeeze(1)) ** gamma) * ce
    return loss.mean()

class TimeAwareVariableSelection(nn.Module):
    """Time-aware variable selection with position encoding."""
    
    def __init__(self, input_dim, hidden_dim, dropout=0.15):
        super().__init__()
        
        # Time-aware selection with positional information
        self.time_gate = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # +1 for position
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
        
        # Add positional encoding
        pos = torch.linspace(0, 1, steps=seq_len, device=x.device).view(1, seq_len, 1)
        pos = pos.expand(batch_size, seq_len, 1)
        
        # Time-aware importance (per timestep)
        gate_in = torch.cat([x, pos], dim=-1)  # (B, seq_len, input_dim+1)
        imp_t = self.time_gate(gate_in)  # (B, seq_len, input_dim)
        
        # Apply time-aware selection
        selected = x * imp_t
        transformed = self.transform(selected)
        
        # Return mean importance for monitoring
        importance = imp_t.mean(dim=1)  # (B, input_dim)
        
        return transformed, importance

class StrongerAttention(nn.Module):
    """Multi-head attention with better initialization."""
    
    def __init__(self, d_model, n_heads, dropout=0.15):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Better initialization for attention
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Initialize with smaller variance for stability
        nn.init.xavier_uniform_(self.qkv.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out.weight, gain=0.5)
        
    def forward(self, x, attention_mask=None):
        batch_size, seq_len, d_model = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, seq_len, d_k)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e9)
        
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
    """TFT layer with improved components."""
    
    def __init__(self, d_model, n_heads, ff_dim, dropout=0.15):
        super().__init__()
        
        self.attention = StrongerAttention(d_model, n_heads, dropout)
        
        # Feed-forward with better capacity
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),  # GELU often works better than ReLU
            nn.Dropout(dropout * 0.5),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout * 0.3)
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x, attention_mask=None):
        # Attention
        attn_out = self.attention(x, attention_mask)
        
        # Feed-forward with residual
        ff_out = self.ff(attn_out)
        out = self.layer_norm(attn_out + ff_out)
        
        return out

class OptimizedTFTModelV3(nn.Module):
    """
    TFT Optimized v3 with high-impact fixes:
    - Fixed double class priors issue
    - CLS token pooling  
    - Time-aware variable selection
    - Increased capacity
    - Better optimization setup
    """
    
    def __init__(self, input_dim, num_classes=3, d_model=256, n_heads=8, n_layers=3, 
                 dropout=0.15, seq_len=96):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Time-aware variable selection (key TFT advantage)
        self.variable_selection = TimeAwareVariableSelection(input_dim, d_model, dropout)
        
        # CLS token for stronger pooling
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(seq_len + 1, d_model) * 0.02)  # +1 for CLS
        
        # Transformer layers with increased capacity
        self.layers = nn.ModuleList([
            OptimizedTFTLayer(d_model, n_heads, d_model * 4, dropout)  # 4x expansion
            for _ in range(n_layers)
        ])
        
        # Final classifier (no double bias issue)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Learnable calibration bias (NOT double-counted with classifier bias)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        
        # Temperature scaling
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Initialize weights properly
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Improved weight initialization."""
        if isinstance(module, nn.Linear):
            if module.out_features == self.num_classes:
                # Classifier gets smaller init
                nn.init.xavier_uniform_(module.weight, gain=0.1)
            else:
                nn.init.xavier_uniform_(module.weight, gain=0.8)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize with class priors - FIXED to avoid double counting."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                # CRITICAL FIX: Only use class_bias, keep classifier bias at zero
                self.class_bias.zero_()           # Start from zero
                self.class_bias.add_(log_priors)  # Add priors to class_bias only
                # Do NOT touch self.classifier[-1].bias - keep it at zero!
    
    def forward(self, x, attention_mask=None):
        batch_size, seq_len, input_dim = x.shape
        
        # Time-aware variable selection
        x_selected, importance = self.variable_selection(x)  # (B, seq_len, d_model)
        
        # Prepend CLS token
        cls = self.cls.expand(batch_size, -1, -1)  # (B, 1, d_model)
        hidden = torch.cat([cls, x_selected], dim=1)  # (B, seq_len+1, d_model)
        
        # Add positional encoding
        if seq_len <= self.seq_len:
            pos_enc = self.pos_encoding[:seq_len+1].unsqueeze(0).expand(batch_size, -1, -1)
            hidden = hidden + pos_enc
        
        # Transformer layers
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        
        # Use CLS token for classification (strong pooling)
        pooled = hidden[:, 0]  # (B, d_model) - CLS embedding
        
        # Classification
        logits = self.classifier(pooled)
        
        # Apply calibration bias (NOT double-counted)
        logits = logits + self.class_bias
        
        # Temperature scaling
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        return {
            'logits': logits,
            'h_last': pooled,
            'h_seq': hidden,
            'selection_weights': importance,
            'cls_embedding': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach()
        }
    
    def get_representation(self, x):
        """Get learned representations."""
        with torch.no_grad():
            output = self.forward(x)
            return output['h_last']
    
    def compute_focal_loss(self, logits, targets, alpha=None, gamma=1.5):
        """Compute focal loss with class balancing."""
        return focal_loss(logits, targets, alpha, gamma)
    
    def get_class_balanced_weights(self, y_train):
        """Get class-balanced weights for focal loss."""
        if y_train is None:
            return None
            
        class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
        total = class_counts.sum()
        
        # Inverse frequency weighting
        weights = total / (len(class_counts) * class_counts.float())
        
        return weights