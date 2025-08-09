import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class SimplifiedMultiScaleAttention(nn.Module):
    """Simplified multi-scale attention with fewer parameters"""
    
    def __init__(self, d_model, n_heads, scales=[1, 2, 4], dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.scales = scales
        
        # Single attention head for efficiency
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # Scale fusion layer (simplified)
        self.scale_fusion = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Apply attention at different scales
        scale_outputs = []
        
        # Original scale
        attn_out, _ = self.attention(x, x, x)
        scale_outputs.append(attn_out)
        
        # Downsampled scales
        for scale in self.scales[1:]:
            # Downsample
            pooled = F.avg_pool1d(x.transpose(1, 2), kernel_size=scale).transpose(1, 2)
            attn_out, _ = self.attention(pooled, pooled, pooled)
            # Upsample back
            attn_out = F.interpolate(attn_out.transpose(1, 2), size=x.size(1), mode='linear').transpose(1, 2)
            scale_outputs.append(attn_out)
        
        # Simple averaging instead of concatenation
        fused = torch.stack(scale_outputs).mean(dim=0)
        fused = self.scale_fusion(fused)
        fused = self.layer_norm(fused + x)  # Residual connection
        return self.dropout(fused)

class SimplifiedFeatureGroupEncoder(nn.Module):
    """Simplified encoder for feature groups"""
    
    def __init__(self, input_dim, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=1000)
        
        # Simplified attention layers
        self.attention_layers = nn.ModuleList([
            SimplifiedMultiScaleAttention(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        # Simplified feed-forward networks
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),  # Reduced from 4x to 2x
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
        
    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        
        for i in range(len(self.attention_layers)):
            # Attention
            attn_out = self.attention_layers[i](x)
            x = self.layer_norms[i](x + attn_out)
            
            # Feed-forward
            ffn_out = self.ffn_layers[i](x)
            x = self.layer_norms[i](x + ffn_out)
            
        return x

class SimplifiedCrossGroupAttention(nn.Module):
    """Simplified cross-group attention"""
    
    def __init__(self, d_model, n_heads, n_groups, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_groups = n_groups
        
        # Single cross-attention layer
        self.cross_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        # Simplified group projections
        self.group_projections = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(n_groups)
        ])
        
        # Simplified fusion
        self.fusion = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, group_outputs):
        # group_outputs: list of [batch, seq_len, d_model]
        batch_size, seq_len, d_model = group_outputs[0].shape
        
        # Project each group
        projected_groups = [proj(group) for group, proj in zip(group_outputs, self.group_projections)]
        
        # Concatenate along sequence dimension for cross-attention
        concatenated = torch.cat(projected_groups, dim=1)  # [batch, seq_len*n_groups, d_model]
        
        # Apply cross-attention
        attended, _ = self.cross_attention(concatenated, concatenated, concatenated)
        
        # Split back to groups
        split_size = seq_len
        group_attended = torch.split(attended, split_size, dim=1)
        
        # Average across groups for global representation
        fused_global = torch.stack(group_attended).mean(dim=0)
        fused_global = self.fusion(fused_global)
        fused_global = self.layer_norm(fused_global)
        fused_global = self.dropout(fused_global)
        
        return fused_global, group_attended

class SimplifiedMSHT(nn.Module):
    """
    Simplified Multi-Scale Hierarchical Transformer
    Reduced complexity while maintaining sophisticated features
    """
    
    def __init__(self, input_dim, num_classes, d_model=64, n_heads=4, 
                 n_layers=2, dropout=0.2, seq_len=45, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        
        # Simplified feature group definitions
        self.feature_groups = {
            'price': (0, 5),      # EURUSD OHLCV
            'fundamental': (5, 31), # Market/Rates/Economic
            'technical': (31, 73),  # Technical indicators
            'sentiment': (73, 88)   # News sentiment
        }
        
        # Group-specific encoders (simplified)
        self.group_encoders = nn.ModuleDict()
        for group_name, (start_idx, end_idx) in self.feature_groups.items():
            group_dim = end_idx - start_idx
            self.group_encoders[group_name] = SimplifiedFeatureGroupEncoder(
                group_dim, d_model, n_heads, n_layers, dropout
            )
        
        # Simplified cross-group attention
        self.cross_group_attention = SimplifiedCrossGroupAttention(
            d_model, n_heads, len(self.feature_groups), dropout
        )
        
        # Simplified hierarchical fusion
        self.hierarchical_fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Simplified temporal convolution
        self.temporal_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        
        # Simplified classifier
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, num_classes)
        )
        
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
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with enhanced class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            # Enhanced priors with 1.5x multiplier (reduced from 2.0x)
            enhanced_log_priors = log_priors * 1.5
            
            with torch.no_grad():
                self.class_bias.data = enhanced_log_priors
                # Also initialize the last layer bias
                self.classifier[-1].bias.data = enhanced_log_priors
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Split input into feature groups
        group_outputs = {}
        for group_name, (start_idx, end_idx) in self.feature_groups.items():
            group_data = x[:, :, start_idx:end_idx]
            group_outputs[group_name] = self.group_encoders[group_name](group_data)
        
        # Cross-group attention
        group_list = list(group_outputs.values())
        fused_global, group_attended = self.cross_group_attention(group_list)
        
        # Simplified hierarchical fusion
        hierarchical_out = self.hierarchical_fusion(fused_global)
        
        # Simplified temporal convolution
        conv_input = hierarchical_out.transpose(1, 2)  # [batch, d_model, seq_len]
        conv_out = self.temporal_conv(conv_input)
        conv_out = conv_out.transpose(1, 2)  # [batch, seq_len, d_model]
        
        # Global pooling (mean + max)
        pooled_mean = conv_out.mean(dim=1)
        pooled_max, _ = conv_out.max(dim=1)
        pooled = (pooled_mean + pooled_max) / 2
        
        # Classification with calibration
        logits = self.classifier(pooled)
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        return {
            'logits': logits,
            'h_seq': conv_out,
            'h_last': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'group_outputs': {k: v.mean(dim=1) for k, v in group_outputs.items()}
        } 