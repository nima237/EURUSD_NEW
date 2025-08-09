import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class GroupedTFTModel(nn.Module):
    """Feature-Group-Aware TFT Model with specialized processing for different feature types."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=8, 
                 n_layers=3, dropout=0.1, seq_len=60):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Feature group definitions (based on your 89 features)
        self.feature_groups = {
            "price": list(range(0, 5)),      # EURUSD OHLCV (features 1-5)
            "market": list(range(5, 9)),     # VIX, DXY, Gold, Oil (features 6-9)  
            "rates": list(range(9, 19)),     # Interest rates & yields (features 10-19, 24-31)
            "fundamentals": list(range(19, 31)),  # Economic data (features 12-23)
            "technical": list(range(31, 66)), # Technical indicators (features 32-66)
            "patterns": list(range(66, 73)),  # Heikin Ashi (features 67-73)
            "sentiment": list(range(73, 89))  # Sentiment data (features 74-89)
        }
        
        # Group-specific processors
        self.group_processors = nn.ModuleDict()
        group_output_dim = d_model // 8  # Each group gets 1/8 of d_model
        
        for group_name, indices in self.feature_groups.items():
            if len(indices) > 0:
                group_size = min(len(indices), input_dim - min(indices)) if indices else 0
                if group_size > 0:
                    self.group_processors[group_name] = nn.Sequential(
                        nn.Linear(group_size, group_output_dim),
                        nn.LayerNorm(group_output_dim),
                        nn.GELU(),
                        nn.Dropout(dropout * 0.5)
                    )
        
        # Fusion layer to combine all groups
        total_group_dim = len(self.group_processors) * group_output_dim
        self.fusion_layer = nn.Sequential(
            nn.Linear(total_group_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            layer_norm_eps=1e-5
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Temporal attention pooling
        self.temporal_attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Feature enhancement
        self.feature_enhancer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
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
        
        # Calibration parameters
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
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
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifier with class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.class_bias.data = log_priors
                if hasattr(self.classifier, "out") and self.classifier.out.bias is not None:
                    self.classifier.out.bias.data = log_priors
    
    def forward(self, x):
        batch_size, seq_len, n_features = x.shape
        
        # Process each feature group separately
        group_outputs = []
        group_importance = {}
        
        for group_name, indices in self.feature_groups.items():
            if group_name in self.group_processors and len(indices) > 0:
                # Extract group features (with bounds checking)
                valid_indices = [i for i in indices if i < n_features]
                if valid_indices:
                    x_group = x[:, :, valid_indices]  # (B, seq_len, group_size)
                    
                    # Process group
                    group_output = self.group_processors[group_name](x_group)
                    group_outputs.append(group_output)
                    
                    # Track group importance
                    group_importance[group_name] = x_group.abs().mean().item()
        
        if not group_outputs:
            # Fallback: use all features if no groups processed
            x = nn.Linear(n_features, self.d_model).to(x.device)(x)
        else:
            # Concatenate all group outputs
            combined_output = torch.cat(group_outputs, dim=-1)  # (B, seq_len, total_group_dim)
            
            # Fusion layer
            x = self.fusion_layer(combined_output)  # (B, seq_len, d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer processing
        h = self.transformer(x)  # (B, seq_len, d_model)
        
        # Enhanced pooling
        # 1. Last timestep
        last_hidden = h[:, -1, :]  # (B, d_model)
        
        # 2. Attention-weighted pooling
        attn_weights = self.temporal_attention(h)  # (B, seq_len, 1)
        attn_pooled = (h * attn_weights).sum(dim=1)  # (B, d_model)
        
        # Combine pooling strategies
        combined_features = torch.cat([last_hidden, attn_pooled], dim=-1)
        
        # Feature enhancement
        enhanced_features = self.feature_enhancer(combined_features)
        
        # Classification with calibration
        logits = self.classifier(enhanced_features)
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Create dummy feature weights for compatibility
        feature_weights = torch.ones(batch_size, n_features, device=x.device)
        
        return {
            "logits": logits,
            "h_seq": enhanced_features.unsqueeze(1),
            "h_last": enhanced_features,
            "selection_weights": feature_weights,
            "balance_loss": torch.tensor(0.0, device=x.device),
            "temperature": self.temperature.item(),
            "class_bias": self.class_bias.detach(),
            "group_importance": group_importance
        }
    
    def get_representation(self, x):
        """Get learned representations."""
        # Use forward pass and extract representations
        output = self.forward(x)
        return output["h_last"]