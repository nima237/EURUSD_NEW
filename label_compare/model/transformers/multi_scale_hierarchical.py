import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class MultiScaleAttention(nn.Module):
    """Multi-scale attention mechanism for different temporal patterns"""
    
    def __init__(self, d_model, n_heads, scales=[1, 2, 4, 8], dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.scales = scales
        
        # Separate attention heads for each scale
        self.scale_attentions = nn.ModuleList([
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            for _ in scales
        ])
        
        # Scale fusion layer
        self.scale_fusion = nn.Linear(d_model * len(scales), d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Apply different scale attentions
        scale_outputs = []
        for i, (scale, attention) in enumerate(zip(self.scales, self.scale_attentions)):
            if scale == 1:
                # Standard attention
                attn_out, _ = attention(x, x, x)
            else:
                # Downsample for larger scales
                pooled = F.avg_pool1d(x.transpose(1, 2), kernel_size=scale).transpose(1, 2)
                attn_out, _ = attention(pooled, pooled, pooled)
                # Upsample back to original length
                attn_out = F.interpolate(attn_out.transpose(1, 2), size=x.size(1), mode='linear').transpose(1, 2)
            
            scale_outputs.append(attn_out)
        
        # Concatenate and fuse
        concatenated = torch.cat(scale_outputs, dim=-1)
        fused = self.scale_fusion(concatenated)
        fused = self.layer_norm(fused + x)  # Residual connection
        return self.dropout(fused)

class FeatureGroupEncoder(nn.Module):
    """Specialized encoder for different feature groups"""
    
    def __init__(self, input_dim, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=1000)
        
        # Multi-scale attention layers
        self.attention_layers = nn.ModuleList([
            MultiScaleAttention(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        # Feed-forward networks
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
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

class CrossGroupAttention(nn.Module):
    """Cross-group attention for feature interaction"""
    
    def __init__(self, d_model, n_heads, n_groups, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_groups = n_groups
        
        # Cross-group attention
        self.cross_attention = nn.MultiheadAttention(
            d_model * n_groups, n_heads, dropout=dropout, batch_first=True
        )
        
        # Group-specific projections
        self.group_projections = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(n_groups)
        ])
        
        self.fusion = nn.Linear(d_model * n_groups, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, group_outputs):
        # group_outputs: list of [batch, seq_len, d_model]
        batch_size, seq_len, _ = group_outputs[0].shape
        
        # Apply group-specific projections
        projected = [proj(out) for proj, out in zip(self.group_projections, group_outputs)]
        
        # Concatenate along feature dimension
        concatenated = torch.cat(projected, dim=-1)  # [batch, seq_len, d_model * n_groups]
        
        # Cross-group attention
        attended, _ = self.cross_attention(concatenated, concatenated, concatenated)
        
        # Split back to groups and fuse
        split_size = self.d_model
        split_outputs = torch.split(attended, split_size, dim=-1)
        
        # Global fusion
        fused = self.fusion(attended)
        fused = self.layer_norm(fused)
        
        return fused, split_outputs

class MultiScaleHierarchicalTransformer(nn.Module):
    """
    Multi-Scale Hierarchical Transformer for Financial Time Series
    Novel architecture combining:
    1. Multi-scale temporal attention
    2. Feature group specialization
    3. Cross-group interaction
    4. Hierarchical representation learning
    """
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=8, 
                 n_layers=3, dropout=0.1, seq_len=60, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        
        # Feature group definitions
        self.feature_groups = {
            'price': (0, 5),      # EURUSD OHLCV
            'fundamental': (5, 31), # Market/Rates/Economic
            'technical': (31, 73),  # Technical indicators
            'sentiment': (73, 88)   # News sentiment
        }
        
        # Group-specific encoders
        self.group_encoders = nn.ModuleDict()
        for group_name, (start_idx, end_idx) in self.feature_groups.items():
            group_dim = end_idx - start_idx
            self.group_encoders[group_name] = FeatureGroupEncoder(
                group_dim, d_model, n_heads, n_layers, dropout
            )
        
        # Cross-group attention
        self.cross_group_attention = CrossGroupAttention(
            d_model, n_heads, len(self.feature_groups), dropout
        )
        
        # Hierarchical fusion layers
        self.hierarchical_fusion = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for _ in range(2)  # 2 hierarchical levels
        ])
        
        # Temporal convolution for multi-scale patterns
        self.temporal_convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=k, padding=k//2)
            for k in [3, 5, 7, 11]
        ])
        
        # Final classifier with sophisticated head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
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
            
            # Enhanced priors with 2.0x multiplier
            enhanced_log_priors = log_priors * 2.0
            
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
        
        # Hierarchical fusion
        hierarchical_out = fused_global
        for fusion_layer in self.hierarchical_fusion:
            # Combine with residual
            combined = torch.cat([hierarchical_out, fused_global], dim=-1)
            hierarchical_out = fusion_layer(combined)
        
        # Multi-scale temporal convolution
        conv_input = hierarchical_out.transpose(1, 2)  # [batch, d_model, seq_len]
        conv_outputs = []
        for conv in self.temporal_convs:
            conv_out = conv(conv_input)
            conv_outputs.append(conv_out)
        
        # Average multi-scale conv outputs
        conv_avg = torch.stack(conv_outputs).mean(dim=0)
        conv_avg = conv_avg.transpose(1, 2)  # [batch, seq_len, d_model]
        
        # Final fusion with residual scaling
        final_out = conv_avg * self.learnable_residual_scale
        
        # Global pooling (mean + max + attention)
        pooled_mean = final_out.mean(dim=1)
        pooled_max, _ = final_out.max(dim=1)
        
        # Attention-based pooling
        attention_weights = F.softmax(torch.matmul(final_out, final_out.transpose(-2, -1)) / math.sqrt(self.d_model), dim=-1)
        pooled_attn = torch.matmul(attention_weights, final_out).mean(dim=1)
        
        # Combine pooling methods
        pooled = (pooled_mean + pooled_max + pooled_attn) / 3
        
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
            'h_seq': final_out,
            'h_last': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'residual_scale': self.learnable_residual_scale.item(),
            'group_outputs': {k: v.mean(dim=1) for k, v in group_outputs.items()}
        } 