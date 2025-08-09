import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

# Feature group definitions for your 89 features
FEATURE_GROUPS = {
    "price_group": {
        "indices": [1, 2, 3, 4, 5],  # EURUSD OHLCV
        "size": 5,
        "description": "Core price action",
        "attention_type": "temporal"
    },
    "market_group": {
        "indices": [6, 7, 8, 9],  # VIX, DXY, Gold, Oil
        "size": 4,
        "description": "Market environment",
        "attention_type": "correlation"
    },
    "rates_group": {
        "indices": [10, 11, 24, 25, 26, 27, 28, 29, 30, 31],  # Interest rates & yields
        "size": 10,
        "description": "Interest rate complex",
        "attention_type": "yield_curve"
    },
    "fundamental_group": {
        "indices": list(range(12, 24)),  # Economic fundamentals
        "size": 12,
        "description": "Economic fundamentals",
        "attention_type": "regime"
    },
    "technical_group": {
        "indices": list(range(32, 67)),  # Technical indicators
        "size": 35,
        "description": "Technical indicators",
        "attention_type": "momentum"
    },
    "pattern_group": {
        "indices": list(range(67, 74)),  # Heikin Ashi patterns
        "size": 7,
        "description": "Advanced patterns",
        "attention_type": "pattern"
    },
    "sentiment_group": {
        "indices": list(range(74, 90)),  # Sentiment indicators
        "size": 16,
        "description": "Market sentiment",
        "attention_type": "sentiment"
    }
}

class FeatureGroupProcessor(nn.Module):
    """Process each feature group with specialized attention."""
    
    def __init__(self, group_size, d_model, attention_type="standard", dropout=0.1):
        super().__init__()
        self.group_size = group_size
        self.d_model = d_model
        self.attention_type = attention_type
        
        # Group-specific projection
        self.group_proj = nn.Linear(group_size, d_model // 4)  # Smaller projection per group
        
        # Specialized processing based on attention type
        if attention_type == "temporal":
            # Focus on temporal patterns (for price data)
            self.processor = nn.Sequential(
                nn.Linear(d_model // 4, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5)
            )
        elif attention_type == "correlation":
            # Focus on cross-correlations (for market data)
            self.processor = nn.Sequential(
                nn.Linear(d_model // 4, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.Tanh(),  # Different activation for correlation
                nn.Dropout(dropout * 0.3)
            )
        elif attention_type == "momentum":
            # Focus on momentum patterns (for technical indicators)
            self.processor = nn.Sequential(
                nn.Linear(d_model // 4, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.ReLU(),  # ReLU for momentum
                nn.Dropout(dropout * 0.4)
            )
        else:
            # Standard processing
            self.processor = nn.Sequential(
                nn.Linear(d_model // 4, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5)
            )
        
        # Group attention mechanism
        self.group_attention = nn.MultiheadAttention(
            d_model // 2, 
            num_heads=2,  # Fewer heads per group
            dropout=dropout,
            batch_first=True
        )
        
        # Final projection to match output size
        self.final_proj = nn.Linear(d_model // 2, d_model // 4)
        
    def forward(self, x_group):
        # x_group: (batch_size, seq_len, group_size)
        batch_size, seq_len, _ = x_group.shape
        
        # Project group features
        projected = self.group_proj(x_group)  # (B, seq_len, d_model//4)
        
        # Specialized processing
        processed = self.processor(projected)  # (B, seq_len, d_model//2)
        
        # Apply group-specific attention
        attended, _ = self.group_attention(processed, processed, processed)
        
        # Final projection
        output = self.final_proj(attended)  # (B, seq_len, d_model//4)
        
        return output

class GroupedVariableSelection(nn.Module):
    """Variable selection with feature group awareness."""
    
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
                group_info["attention_type"],
                dropout
            )
            self.group_processors[group_name] = processor
            total_output_dim += d_model // 4  # Each group outputs d_model//4
        
        # Final fusion layer to combine all groups
        self.fusion_layer = nn.Sequential(
            nn.Linear(total_output_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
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
            return x[:, :, :self.d_model], torch.ones(batch_size, x.size(-1))
            
        # Concatenate all group outputs
        combined_output = torch.cat(group_outputs, dim=-1)  # (B, seq_len, total_output_dim)
        
        # Fusion layer
        fused_output = self.fusion_layer(combined_output)  # (B, seq_len, d_model)
        
        # Combine feature weights for monitoring
        if feature_weights:
            all_weights = torch.cat(feature_weights, dim=0)  # (total_processed_features,)
            # Pad to match input_dim if needed
            if all_weights.size(0) < self.input_dim:
                padding = torch.ones(self.input_dim - all_weights.size(0))
                all_weights = torch.cat([all_weights, padding], dim=0)
        else:
            all_weights = torch.ones(self.input_dim)
        
        return fused_output, all_weights.unsqueeze(0).expand(batch_size, -1)

class GroupedTFTModel(nn.Module):
    """Feature-Group-Aware TFT Model for enhanced performance."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=8, 
                 n_layers=3, dropout=0.1, seq_len=60):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Feature-group-aware variable selection
        self.variable_selection = GroupedVariableSelection(
            input_dim, d_model, FEATURE_GROUPS, dropout
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)
        
        # Multi-head attention layers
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
        
        # Enhanced pooling mechanism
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
        
        # Feature-group-aware variable selection
        x, feature_weights = self.variable_selection(x)  # (B, seq_len, d_model)
        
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
        
        # Balance loss
        balance_loss = self._compute_balance_loss(feature_weights)
        
        return {
            "logits": logits,
            "h_seq": enhanced_features.unsqueeze(1),
            "h_last": enhanced_features,
            "selection_weights": feature_weights,
            "balance_loss": balance_loss,
            "temperature": self.temperature.item(),
            "class_bias": self.class_bias.detach(),
            "group_info": self._get_group_importance(feature_weights)
        }
    
    def _compute_balance_loss(self, feature_weights):
        """Compute balance loss to encourage diverse feature usage."""
        mean_weights = feature_weights.mean(dim=0)
        uniform_target = torch.ones_like(mean_weights) / len(mean_weights)
        balance_loss = F.kl_div(
            F.log_softmax(mean_weights, dim=0), 
            uniform_target, 
            reduction="batchmean"
        )
        return balance_loss
    
    def _get_group_importance(self, feature_weights):
        """Get importance scores for each feature group."""
        group_importance = {}
        
        for group_name, group_info in FEATURE_GROUPS.items():
            group_indices = [i-1 for i in group_info["indices"]]
            if len(group_indices) <= feature_weights.size(1) and max(group_indices) < feature_weights.size(1):
                group_weights = feature_weights[:, group_indices].mean()
                group_importance[group_name] = group_weights.item()
        
        return group_importance
    
    def get_representation(self, x):
        """Get learned representations."""
        batch_size, seq_len, n_features = x.shape
        
        # Variable selection
        x, _ = self.variable_selection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Process through transformer
        h = self.transformer(x)
        
        # Return mean pooled representation
        return h.mean(dim=1)
