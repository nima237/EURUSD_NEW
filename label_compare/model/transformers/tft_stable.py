import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class StableVariableSelection(nn.Module):
    """Stable Variable Selection with improved feature attention."""
    
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Feature importance scoring
        self.feature_scorer = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, input_dim),
            nn.Sigmoid()
        )
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        
        # Compute feature importance weights
        # Use global average pooling to get feature importance
        global_avg = x.mean(dim=1, keepdim=True)  # (B, 1, input_dim)
        feature_weights = self.feature_scorer(global_avg)  # (B, 1, input_dim)
        
        # Apply feature selection
        selected_x = x * feature_weights  # Broadcast weights
        
        # Project to model dimension
        projected = self.input_proj(selected_x)  # (B, seq_len, d_model)
        
        # Apply layer normalization
        output = self.norm(projected)
        
        return output, feature_weights.squeeze(1)  # Return weights for monitoring

class ImprovedGRN(nn.Module):
    """Improved Gated Residual Network with better stability."""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Two-layer MLP
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        residual = x
        
        # Pre-normalization
        x_norm = self.norm1(x)
        
        # MLP transformation
        transformed = self.mlp(x_norm)
        
        # Gating
        gate_weights = self.gate(x_norm)
        gated = transformed * gate_weights
        
        # Residual connection with post-normalization
        output = self.norm2(gated + residual)
        
        return output

class StableMultiHeadAttention(nn.Module):
    """Stable Multi-Head Attention without in-place operations."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Linear projections
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.w_q.weight)
        nn.init.xavier_uniform_(self.w_k.weight)
        nn.init.xavier_uniform_(self.w_v.weight)
        nn.init.xavier_uniform_(self.w_o.weight)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        residual = x
        
        # Pre-normalization
        x_norm = self.norm(x)
        
        # Linear projections
        Q = self.w_q(x_norm).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x_norm).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x_norm).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        # Output projection and residual
        output = self.w_o(attn_output)
        return output + residual  # Residual connection

class StableTFTModel(nn.Module):
    """Stable TFT model with proven architecture and targeted improvements."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=60):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Enhanced variable selection
        self.variable_selection = StableVariableSelection(input_dim, d_model, dropout)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)
        
        # Attention layers
        self.attention_layers = nn.ModuleList([
            StableMultiHeadAttention(d_model, n_heads, dropout) 
            for _ in range(n_layers)
        ])
        
        # GRN layers
        self.grn_layers = nn.ModuleList([
            ImprovedGRN(d_model, dropout) 
            for _ in range(n_layers)
        ])
        
        # Temporal pooling with attention
        self.temporal_attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Feature enhancement
        self.feature_enhancer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # last + attention pooled
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.25)
        )
        
        # Classifier
        self.classifier = ClassifierHead(d_model, num_classes)
        
        # Class bias and temperature for calibration
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with Xavier initialization."""
        if isinstance(module, nn.Linear):
            if module.out_features == self.num_classes:  # Classifier layer
                nn.init.xavier_uniform_(module.weight, gain=0.1)  # Smaller gain for classifier
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifier with class priors for better calibration."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.class_bias.data = log_priors
                # Initialize classifier output layer bias with log priors
                if hasattr(self.classifier, 'out') and self.classifier.out.bias is not None:
                    self.classifier.out.bias.data = log_priors
    
    def forward(self, x):
        batch_size, seq_len, n_features = x.shape
        
        # Enhanced variable selection
        x, feature_weights = self.variable_selection(x)  # (B, seq_len, d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Multi-layer attention and GRN processing
        for attention_layer, grn_layer in zip(self.attention_layers, self.grn_layers):
            # Apply attention
            x = attention_layer(x)
            # Apply GRN
            x = grn_layer(x)
        
        # Temporal pooling strategies
        # 1. Last timestep
        last_hidden = x[:, -1, :]  # (B, d_model)
        
        # 2. Attention-weighted pooling
        attn_weights = self.temporal_attention(x)  # (B, seq_len, 1)
        attn_pooled = (x * attn_weights).sum(dim=1)  # (B, d_model)
        
        # Combine pooling strategies
        combined_features = torch.cat([last_hidden, attn_pooled], dim=-1)  # (B, 2*d_model)
        
        # Feature enhancement
        enhanced_features = self.feature_enhancer(combined_features)  # (B, d_model)
        
        # Classification with bias and temperature scaling
        logits = self.classifier(enhanced_features)  # (B, num_classes)
        logits = logits + self.class_bias  # Add class bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)  # Temperature scaling
        
        # Calculate balance loss for regularization
        balance_loss = self._compute_balance_loss(feature_weights)
        
        # Return dictionary for compatibility with trainer
        return {
            'logits': logits,
            'h_seq': enhanced_features.unsqueeze(1),  # For compatibility
            'h_last': enhanced_features,
            'selection_weights': feature_weights,  # Feature importance
            'balance_loss': balance_loss,  # For additional regularization
            'temperature': self.temperature.item(),  # For monitoring
            'class_bias': self.class_bias.detach()  # For monitoring
        }
    
    def _compute_balance_loss(self, feature_weights):
        """Compute balance loss to encourage diverse feature usage."""
        # feature_weights: (B, input_dim)
        mean_weights = feature_weights.mean(dim=0)  # (input_dim,)
        uniform_target = torch.ones_like(mean_weights) / len(mean_weights)
        balance_loss = F.kl_div(
            F.log_softmax(mean_weights, dim=0), 
            uniform_target, 
            reduction='batchmean'
        )
        return balance_loss
    
    def get_representation(self, x):
        """Get learned representations."""
        batch_size, seq_len, n_features = x.shape
        
        # Variable selection
        x, _ = self.variable_selection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Process through attention and GRN layers
        for attention_layer, grn_layer in zip(self.attention_layers, self.grn_layers):
            x = attention_layer(x)
            x = grn_layer(x)
        
        # Return mean pooled representation
        return x.mean(dim=1)