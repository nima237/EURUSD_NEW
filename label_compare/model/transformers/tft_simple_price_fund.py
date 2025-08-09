import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class SimpleTFTPriceFundModel(nn.Module):
    """
    Simple TFT using only Price + Fundamental data
    Features: EURUSD OHLCV (5) + Market/Rates/Fundamentals (26) = 31 features
    """
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=60, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        
        # Input projection (31 features → d_model)
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=max(seq_len, 1000))
        
        # Standard transformer encoder layers (stable)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
            layer_norm_eps=1e-5
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Simple classifier head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Calibration parameters
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Learnable residual scaling
        self.learnable_residual_scale = nn.Parameter(torch.ones(1))
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with Xavier initialization."""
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
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with enhanced class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            # Enhanced priors with 2.0x multiplier
            enhanced_log_priors = log_priors * 2.0
            
            with torch.no_grad():
                self.class_bias.data = enhanced_log_priors
                # Also initialize the last layer bias
                self.classifier[-1].bias.data = enhanced_log_priors
    
    def get_representation(self, x):
        """Get learned representations."""
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x_proj = self.input_proj(x)
        
        # Add positional encoding
        x_seq = self.pos_encoding(x_proj)
        
        # Transformer processing
        transformer_out = self.transformer(x_seq)
        
        # Return mean pooled representation
        return transformer_out.mean(dim=1)
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x_proj = self.input_proj(x)  # (B, seq_len, d_model)
        
        # Add positional encoding
        x_seq = self.pos_encoding(x_proj)
        
        # Transformer processing with residual scaling
        transformer_out = self.transformer(x_seq)
        transformer_out = transformer_out * self.learnable_residual_scale
        
        # Final normalization
        transformer_out = self.final_norm(transformer_out)
        
        # Global pooling (mean + max)
        pooled_mean = transformer_out.mean(dim=1)
        pooled_max, _ = transformer_out.max(dim=1)
        pooled = (pooled_mean + pooled_max) / 2
        
        # Classification with calibration
        logits = self.classifier(pooled)
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Attention diversity regularization (small random noise)
        if self.training:
            noise_scale = 0.01
            logits = logits + torch.randn_like(logits) * noise_scale
        
        return {
            'logits': logits,
            'h_seq': transformer_out,
            'h_last': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'residual_scale': self.learnable_residual_scale.item()
        } 