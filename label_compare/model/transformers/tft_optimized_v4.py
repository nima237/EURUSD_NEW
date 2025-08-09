#!/usr/bin/env python3
"""
TFT Optimized v4 - Anti-Collapse, Stable Architecture
Taking proven elements from v2 + selective improvements from v3
Key principles:
1. Start from TFT v2 stable base (MCC=0.2379)
2. Add ONLY the class priors fix (major impact)
3. Keep simpler attention pooling (not CLS token)
4. Use standard CE loss (focal loss caused collapse)
5. Moderate capacity increase (d_model=192 vs 256)
6. Strong anti-collapse mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class StableVariableSelection(nn.Module):
    """Proven stable variable selection from v2."""
    
    def __init__(self, input_dim, hidden_dim, dropout=0.2):
        super().__init__()
        
        # Simple but effective variable selection
        self.selection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),  # Light dropout
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        # Feature transformation
        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, input_dim = x.shape
        
        # Flatten for selection
        x_flat = x.view(-1, input_dim)  # (B*T, F)
        
        # Variable selection weights
        selection_weights = self.selection(x_flat)  # (B*T, F)
        
        # Apply selection
        selected = x_flat * selection_weights
        
        # Transform selected features
        transformed = self.transform(selected)  # (B*T, H)
        
        # Reshape back
        output = transformed.view(batch_size, seq_len, -1)  # (B, T, H)
        selection_weights = selection_weights.view(batch_size, seq_len, -1)  # (B, T, F)
        
        return output, selection_weights

class StableMultiHeadAttention(nn.Module):
    """Proven stable attention from v2 with small improvements."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Improved initialization
        nn.init.xavier_uniform_(self.w_q.weight)
        nn.init.xavier_uniform_(self.w_k.weight)
        nn.init.xavier_uniform_(self.w_v.weight)
        nn.init.xavier_uniform_(self.w_o.weight)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        residual = x
        
        # Linear transformations
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply attention mask (causal for time series)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        scores.masked_fill_(mask, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        # Output projection and residual connection
        output = self.w_o(attn_output)
        output = self.dropout(output)
        
        # Layer norm with residual
        output = self.layer_norm(output + residual)
        
        return output

class StableTransformerLayer(nn.Module):
    """Proven stable transformer layer."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        
        self.attention = StableMultiHeadAttention(d_model, n_heads, dropout)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # Multi-head attention
        attn_output = self.attention(x)
        
        # Feed-forward with residual
        residual = attn_output
        ffn_output = self.ffn(attn_output)
        output = self.layer_norm(ffn_output + residual)
        
        return output

class ImprovedAttentionPooling(nn.Module):
    """Improved attention pooling - not CLS token but better than v2."""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        # Learnable query for pooling
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,  # Fixed number of heads for pooling
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        batch_size = x.size(0)
        
        # Expand query for batch
        query = self.query.expand(batch_size, -1, -1)  # (B, 1, D)
        
        # Apply attention pooling
        pooled, _ = self.attention(query, x, x)  # (B, 1, D)
        pooled = pooled.squeeze(1)  # (B, D)
        
        # Layer norm for stability
        pooled = self.layer_norm(pooled)
        
        return pooled

class OptimizedTFTModelV4(nn.Module):
    """
    TFT Optimized v4 - Stable Anti-Collapse Architecture
    Built on proven v2 base with selective improvements.
    """
    
    def __init__(self, input_dim, num_classes, d_model=192, n_heads=6, 
                 n_layers=2, dropout=0.15, seq_len=60):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.seq_len = seq_len
        
        print(f"TFT v4 Config: d_model={d_model}, n_heads={n_heads}, n_layers={n_layers}, seq_len={seq_len}")
        
        # Variable selection network
        self.variable_selection = StableVariableSelection(
            input_dim=input_dim,
            hidden_dim=d_model,
            dropout=dropout
        )
        
        # Transformer layers
        self.layers = nn.ModuleList([
            StableTransformerLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Improved attention pooling (not CLS token)
        self.pooling = ImprovedAttentionPooling(d_model, dropout)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout * 0.5),  # Light dropout before classification
            nn.Linear(d_model, num_classes)
        )
        
        # FIXED: Class bias for calibration (not double-counting)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        
        # Anti-collapse tracking
        self.register_buffer('collapse_counter', torch.tensor(0))
        self.register_buffer('last_predictions', torch.zeros(num_classes))
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Improved weight initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def init_classifier_with_priors(self, y_train):
        """FIXED: Initialize class bias only (no double counting)."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                # Keep classifier bias at zero, use class_bias only
                self.classifier[-1].bias.zero_()
                self.class_bias.data = log_priors
                
            print(f"Initialized class bias with priors: {log_priors.tolist()}")
    
    def detect_mode_collapse(self, logits):
        """Detect if model is collapsing to single class."""
        with torch.no_grad():
            preds = torch.argmax(logits, dim=-1)
            pred_counts = torch.bincount(preds, minlength=self.num_classes).float()
            
            # Check if >95% predictions are single class
            max_ratio = pred_counts.max() / pred_counts.sum()
            is_collapsed = max_ratio > 0.95
            
            if is_collapsed:
                self.collapse_counter += 1
                print(f"⚠️ Mode collapse detected! Counter: {self.collapse_counter}")
                
            return is_collapsed, pred_counts
    
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        
        # Variable selection
        selected_features, selection_weights = self.variable_selection(x)
        
        # Apply transformer layers
        hidden = selected_features
        for layer in self.layers:
            hidden = layer(hidden)
        
        # Attention pooling
        pooled = self.pooling(hidden)
        
        # Classification
        logits = self.classifier(pooled)
        
        # Add class bias for calibration (FIXED: no double counting)
        logits = logits + self.class_bias
        
        # Detect mode collapse during training
        if self.training:
            is_collapsed, pred_counts = self.detect_mode_collapse(logits)
            
            # Apply anti-collapse regularization if needed
            if is_collapsed and self.collapse_counter < 3:
                # Add entropy regularization to encourage diversity
                probs = F.softmax(logits, dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
                entropy_loss = -entropy.mean()  # Maximize entropy
                
                # Store for loss combination
                self.entropy_reg = entropy_loss * 0.1
            else:
                self.entropy_reg = torch.tensor(0.0, device=logits.device)
        
        return {
            'logits': logits,
            'selection_weights': selection_weights,
            'entropy_reg': getattr(self, 'entropy_reg', torch.tensor(0.0))
        }
    
    def get_representation(self, x):
        """Get learned representations."""
        selected_features, _ = self.variable_selection(x)
        
        hidden = selected_features
        for layer in self.layers:
            hidden = layer(hidden)
            
        pooled = self.pooling(hidden)
        return pooled