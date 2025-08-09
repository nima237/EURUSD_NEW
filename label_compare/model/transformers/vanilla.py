# model/transformers/vanilla.py
import torch
import torch.nn as nn
import math
from .base import PositionalEncoding, ClassifierHead
import numpy as np

class TSTModel(nn.Module):
    """Vanilla Transformer for Time Series Classification."""
    
    def __init__(self, n_features: int, num_classes: int, d_model: int = 128, 
                 n_heads: int = 8, n_layers: int = 4, dropout: float = 0.1,
                 pooling: str = "last", loss_kind: str = "ce"):
        super().__init__()
        
        self.n_features = n_features
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.pooling = pooling
        self.loss_kind = loss_kind
        
        # Input projection
        self.input_proj = nn.Linear(n_features, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer encoder (pre-norm)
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
        
        # Classifier head
        if loss_kind == "ce":
            self.classifier = nn.Linear(d_model, num_classes)
        else:  # ordinal
            self.classifier = nn.Linear(d_model, num_classes - 1)  # 2 thresholds for 3 classes
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        # Xavier initialization for linear layers
        for module in [self.input_proj, self.classifier]:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with log-priors for better training stability."""
        priors = np.bincount(y_train, minlength=3) + 1e-6
        priors = priors / priors.sum()
        
        with torch.no_grad():
            # Initialize weights with small values
            nn.init.normal_(self.classifier.weight, std=1e-3)
            # Set bias to log-priors
            self.classifier.bias.copy_(torch.log(torch.tensor(priors, dtype=torch.float32)))
        
        print(f"Initialized classifier with log-priors: {np.log(priors)}")
    
    def get_representation(self, x):
        """Get representation before classifier (for diagnostics)."""
        B, L, F = x.shape
        
        # Project to d_model
        x = self.input_proj(x)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model) - Transformer best practice
        x = x * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoder (pre-norm)
        h = self.transformer(x)  # (B, L, d_model)
        
        # Pooling: use last token
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization before classifier
        h_last = self.final_norm(h_last)
        
        return h_last
    
    def logits_stats(self, logits):
        """Debug utility to compute logits statistics."""
        with torch.no_grad():
            return {
                'mean': logits.mean().item(),
                'std': logits.std().item(),
                'min': logits.min().item(),
                'max': logits.max().item(),
                'nan_count': torch.isnan(logits).sum().item()
            }
    
    def forward(self, x, mask=None):
        """
        Forward pass.
        
        Args:
            x: (B, L, F) input sequences
            mask: (B, L) attention mask (optional)
        
        Returns:
            dict with 'logits' and 'features'
        """
        B, L, F = x.shape
        
        # Project to d_model
        x = self.input_proj(x)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model) - Transformer best practice
        x = x * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoder (pre-norm) - no padding mask needed
        h = self.transformer(x)  # (B, L, d_model)
        
        # Pooling: use last token
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization before classifier
        h_last = self.final_norm(h_last)
        
        # Classifier
        logits = self.classifier(h_last)
        
        # Ensure proper shape for CE
        assert logits.dim() == 2, f"CE logits should be 2D, got {logits.dim()}D"
        assert logits.size(1) == 3, f"CE logits should have 3 classes, got {logits.size(1)}"
        
        return {
            'logits': logits,
            'h_seq': h,  # (B, L, d_model)
            'h_last': h_last  # (B, d_model)
        } 