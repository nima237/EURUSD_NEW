import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class SimpleTFTModel(nn.Module):
    """
    Simplified TFT with minimal, effective anti-collapse mechanisms
    Based on Sequential Transformer v3's successful approach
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
        
        # Simple variable selection (learnable feature weights)
        self.feature_weights = nn.Parameter(torch.ones(input_dim))
        
        # Input projection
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
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # SIMPLE Anti-collapse mechanisms (from Sequential Transformer v3)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.bias_strength = nn.Parameter(torch.tensor(1.0))
        
        # Simple attention diversity regularization
        self.diversity_strength = nn.Parameter(torch.tensor(0.01))
        
        # Anti-collapse: entropy monitoring for training
        self.register_buffer('prediction_entropy_ema', torch.tensor(0.0))
        self.entropy_momentum = 0.99
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights with enhanced stability."""
        def init_module(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        self.apply(init_module)
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with enhanced priors (from Sequential Transformer v3)."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                # Initialize class bias with stronger priors (key improvement from v3)
                self.class_bias.data = log_priors * 2.0  # Stronger initialization
                # Also initialize final classifier bias
                self.classifier[-1].bias.data = log_priors * 0.5
                print(f"Simple TFT initialized with enhanced priors: {class_probs.numpy()}")
    
    def get_representation(self, x):
        """Get representation before classifier (for diagnostics)."""
        B, L, F = x.shape
        
        # Simple variable selection via learnable weights
        feature_weights = torch.nn.functional.softmax(self.feature_weights, dim=0)
        x_selected = x * feature_weights.unsqueeze(0).unsqueeze(0)  # (1, 1, F)
        
        # Project to d_model
        x = self.input_proj(x_selected)  # (B, L, d_model)
        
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
    
    def forward(self, x, mask=None):
        """
        Forward pass with simple anti-collapse mechanisms.
        
        Args:
            x: (B, L, F) input sequences
            mask: (B, L) attention mask (optional)
        
        Returns:
            dict with 'logits' and other outputs
        """
        B, L, F = x.shape
        
        # Simple variable selection via learnable weights
        feature_weights = torch.nn.functional.softmax(self.feature_weights, dim=0)
        x_selected = x * feature_weights.unsqueeze(0).unsqueeze(0)  # (1, 1, F)
        
        # Project to d_model
        x = self.input_proj(x_selected)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model) - Transformer best practice
        x = x * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Simple attention diversity during training (from Sequential Transformer v3)
        if self.training:
            # Add small random noise to prevent identical attention patterns
            noise = torch.randn_like(x) * self.diversity_strength * 0.01
            x = x + noise
        
        # Transformer encoder (pre-norm)
        h = self.transformer(x)  # (B, L, d_model)
        
        # Pooling: use last token
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization before classifier
        h_last = self.final_norm(h_last)
        
        # Classification with enhanced class bias
        logits = self.classifier(h_last)  # (B, num_classes)
        logits = logits + self.bias_strength * self.class_bias
        
        # Anti-collapse: monitor prediction entropy during training
        if self.training:
            with torch.no_grad():
                probs = torch.nn.functional.softmax(logits, dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()
                self.prediction_entropy_ema = (self.entropy_momentum * self.prediction_entropy_ema + 
                                             (1 - self.entropy_momentum) * entropy)
        
        # Ensure proper shape for CE
        assert logits.dim() == 2, f"CE logits should be 2D, got {logits.dim()}D"
        assert logits.size(1) == 3, f"CE logits should have 3 classes, got {logits.size(1)}"
        
        return {
            'logits': logits,
            'h_seq': h_last.unsqueeze(1),  # For compatibility
            'h_last': h_last,
            'selection_weights': feature_weights,  # Feature importance
            'balance_loss': torch.tensor(0.0, device=logits.device),  # Placeholder
            'temperature': 1.0,  # For monitoring
            'class_bias': self.class_bias.detach(),  # For monitoring
            'prediction_entropy': getattr(self, 'prediction_entropy_ema', torch.tensor(0.0))
        }