import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

# Simplified feature group definitions (4 groups)
FEATURE_GROUPS = {
    "price_group": {
        "indices": [1, 2, 3, 4, 5],  # EURUSD OHLCV
        "size": 5,
        "description": "Core price action",
        "processing_type": "temporal"
    },
    "fundamental_group": {
        "indices": list(range(6, 32)),  # Market + Rates + Economic fundamentals (6-31)
        "size": 26,
        "description": "Market environment, rates, and economic fundamentals",
        "processing_type": "regime"
    },
    "technical_group": {
        "indices": list(range(32, 74)),  # Technical indicators + Patterns (32-73)
        "size": 42,
        "description": "Technical indicators and patterns",
        "processing_type": "momentum"
    },
    "sentiment_group": {
        "indices": list(range(74, 89)),  # News sentiment (74-88)
        "size": 15,
        "description": "News sentiment indicators",
        "processing_type": "sentiment"
    }
}

class FeatureGroupProcessor(nn.Module):
    """Process each feature group with specialized attention."""
    
    def __init__(self, group_size, d_model, processing_type="standard", dropout=0.1):
        super().__init__()
        self.group_size = group_size
        self.d_model = d_model
        self.processing_type = processing_type
        
        # Group-specific input projection
        self.input_proj = nn.Linear(group_size, d_model // 4)
        
        # Calculate embed_dim that's divisible by num_heads
        embed_dim = d_model // 4
        if processing_type == "temporal":
            # Price data: focus on temporal patterns
            num_heads = 2
            embed_dim = (embed_dim // num_heads) * num_heads  # Ensure divisibility
            self.attention = nn.MultiheadAttention(
                embed_dim, 
                num_heads=num_heads,
                dropout=dropout * 0.5,
                batch_first=True
            )
        elif processing_type == "regime":
            # Fundamental data: focus on regime changes
            num_heads = 4
            embed_dim = (embed_dim // num_heads) * num_heads  # Ensure divisibility
            self.attention = nn.MultiheadAttention(
                embed_dim, 
                num_heads=num_heads,
                dropout=dropout * 0.3,
                batch_first=True
            )
        elif processing_type == "momentum":
            # Technical indicators: focus on momentum
            num_heads = 3
            embed_dim = (embed_dim // num_heads) * num_heads  # Ensure divisibility
            self.attention = nn.MultiheadAttention(
                embed_dim, 
                num_heads=num_heads,
                dropout=dropout * 0.4,
                batch_first=True
            )
        else:
            # Standard processing
            num_heads = 2
            embed_dim = (embed_dim // num_heads) * num_heads  # Ensure divisibility
            self.attention = nn.MultiheadAttention(
                embed_dim, 
                num_heads=num_heads,
                dropout=dropout * 0.5,
                batch_first=True
            )
        
        # Adjust input projection if needed
        if embed_dim != d_model // 4:
            self.input_proj = nn.Linear(group_size, embed_dim)
        
        # Output projection
        self.output_proj = nn.Linear(embed_dim, d_model // 4)
        self.dropout = nn.Dropout(dropout * 0.5)
        
    def forward(self, x_group):
        # x_group: (batch_size, seq_len, group_size)
        batch_size, seq_len, _ = x_group.shape
        
        # Project group features
        projected = self.input_proj(x_group)  # (B, seq_len, d_model//4)
        
        # Self-attention processing
        attended, _ = self.attention(projected, projected, projected)
        
        # Global pooling
        pooled = attended.mean(dim=1)  # (B, d_model//4)
        
        # Output projection with dropout
        output = self.output_proj(pooled)  # (B, d_model//4)
        output = self.dropout(output)
        
        return output

class GroupedVariableSelection(nn.Module):
    """Variable selection with simplified feature group awareness."""
    
    def __init__(self, input_dim, d_model, feature_groups, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.feature_groups = feature_groups
        
        # Create processors for each feature group
        self.group_processors = nn.ModuleDict()
        total_output_dim = 0
        
        for group_name, group_info in feature_groups.items():
            processor = FeatureGroupProcessor(
                group_info["size"], 
                d_model, 
                group_info["processing_type"],
                dropout
            )
            self.group_processors[group_name] = processor
            total_output_dim += d_model // 4  # Each group outputs d_model//4
        
        # Final fusion layer to combine all groups
        if total_output_dim != d_model:
            self.fusion_layer = nn.Sequential(
                nn.Linear(total_output_dim, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        else:
            # If dimensions match, just use identity with normalization
            self.fusion_layer = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        
        # Global feature importance (for monitoring)
        self.global_importance = nn.Parameter(torch.ones(input_dim))
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        
        group_outputs = []
        feature_weights = []
        
        # Process each feature group
        for group_name, group_info in self.feature_groups.items():
            # Extract group features (convert to 0-based indexing)
            group_indices = [i-1 for i in group_info["indices"]]
            if max(group_indices) < x.size(-1):  # Safety check
                x_group = x[:, :, group_indices]  # (B, seq_len, group_size)
                
                # Process group
                group_output = self.group_processors[group_name](x_group)
                group_outputs.append(group_output)
                
                # Track feature importance for this group
                group_weights = F.softmax(self.global_importance[group_indices], dim=0)
                feature_weights.append(group_weights)
        
        if not group_outputs:
            # Fallback if no groups processed
            return x.mean(dim=1), torch.ones(batch_size, x.size(-1)), {}
            
        # Concatenate all group outputs
        combined_output = torch.cat(group_outputs, dim=-1)  # (B, total_output_dim)
        
        # Fusion layer
        fused_output = self.fusion_layer(combined_output)  # (B, d_model)
        
        # Combine feature weights for monitoring
        if feature_weights:
            all_weights = torch.cat(feature_weights, dim=0)  # (total_processed_features,)
            # Pad to match input_dim if needed
            if all_weights.size(0) < self.input_dim:
                padding = torch.ones(self.input_dim - all_weights.size(0))
                all_weights = torch.cat([all_weights, padding], dim=0)
        else:
            all_weights = torch.ones(self.input_dim)
        
        return fused_output, all_weights.unsqueeze(0).expand(batch_size, -1), {}

class SimpleTFTGroupedModel(nn.Module):
    """
    Simple TFT with simplified feature grouping (4 groups)
    Based on Simple TFT's successful approach with feature awareness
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
        
        # Feature-group-aware variable selection
        self.variable_selection = GroupedVariableSelection(
            input_dim, d_model, FEATURE_GROUPS, dropout
        )
        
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
        
        # Variable selection
        x_processed, _, _ = self.variable_selection(x)
        
        # Expand and add positional encoding
        x_seq = x_processed.unsqueeze(1).expand(-1, seq_len, -1)
        x_seq = self.pos_encoding(x_seq)
        
        # Transformer processing
        transformer_out = self.transformer(x_seq)
        
        # Return mean pooled representation
        return transformer_out.mean(dim=1)
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Feature-group-aware variable selection
        x_processed, feature_weights, _ = self.variable_selection(x)
        
        # Expand processed features to sequence
        x_seq = x_processed.unsqueeze(1).expand(-1, seq_len, -1)  # (B, seq_len, d_model)
        
        # Add positional encoding
        x_seq = self.pos_encoding(x_seq)
        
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
            'selection_weights': feature_weights,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'residual_scale': self.learnable_residual_scale.item()
        } 