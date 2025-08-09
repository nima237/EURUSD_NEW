import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class RobustMultiScaleAttention(nn.Module):
    """Robust multi-scale attention with anti-collapse mechanisms"""
    
    def __init__(self, d_model, n_heads, scales=[1, 2, 4], dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.scales = scales
        
        # Single attention head for efficiency
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # Scale fusion layer with residual
        self.scale_fusion = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Anti-collapse: Add small random noise during training
        self.noise_scale = 0.01
        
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
        
        # Anti-collapse: Add small noise during training
        if self.training:
            fused = fused + torch.randn_like(fused) * self.noise_scale
            
        return self.dropout(fused)

class RobustFeatureGroupEncoder(nn.Module):
    """Robust encoder for feature groups with anti-collapse"""
    
    def __init__(self, input_dim, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=1000)
        
        # Robust attention layers
        self.attention_layers = nn.ModuleList([
            RobustMultiScaleAttention(d_model, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        
        # Simplified feed-forward networks
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout)
            ) for _ in range(n_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
        
        # Anti-collapse: Feature diversity regularization
        self.feature_diversity_weight = 0.01
        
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
            
            # Anti-collapse: Feature diversity regularization
            if self.training and i == len(self.attention_layers) - 1:
                # Encourage feature diversity
                feature_std = x.std(dim=-1, keepdim=True)
                diversity_loss = -feature_std.mean()
                if hasattr(self, 'diversity_loss'):
                    self.diversity_loss = diversity_loss
                else:
                    self.diversity_loss = diversity_loss
            
        return x

class RobustCrossGroupAttention(nn.Module):
    """Robust cross-group attention with diversity"""
    
    def __init__(self, d_model, n_heads, n_groups, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_groups = n_groups
        
        # Single cross-attention layer
        self.cross_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        # Group projections with diversity
        self.group_projections = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(n_groups)
        ])
        
        # Robust fusion
        self.fusion = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Anti-collapse: Group diversity
        self.group_diversity_weight = 0.01
        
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
        
        # Anti-collapse: Group diversity regularization
        if self.training:
            group_means = torch.stack([g.mean(dim=1) for g in group_attended], dim=1)  # [batch, n_groups, d_model]
            group_diversity = torch.std(group_means, dim=1).mean()  # Encourage group diversity
            if hasattr(self, 'group_diversity_loss'):
                self.group_diversity_loss = -group_diversity
            else:
                self.group_diversity_loss = -group_diversity
        
        return fused_global, group_attended

class RobustMSHT(nn.Module):
    """
    Robust Multi-Scale Hierarchical Transformer
    Enhanced with strong anti-collapse mechanisms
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
        
        # Feature group definitions
        self.feature_groups = {
            'price': (0, 5),      # EURUSD OHLCV
            'fundamental': (5, 31), # Market/Rates/Economic
            'technical': (31, 73),  # Technical indicators
            'sentiment': (73, 88)   # News sentiment
        }
        
        # Robust group encoders
        self.group_encoders = nn.ModuleDict()
        for group_name, (start_idx, end_idx) in self.feature_groups.items():
            group_dim = end_idx - start_idx
            self.group_encoders[group_name] = RobustFeatureGroupEncoder(
                group_dim, d_model, n_heads, n_layers, dropout
            )
        
        # Robust cross-group attention
        self.cross_group_attention = RobustCrossGroupAttention(
            d_model, n_heads, len(self.feature_groups), dropout
        )
        
        # Robust hierarchical fusion
        self.hierarchical_fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Robust temporal convolution
        self.temporal_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        
        # Robust classifier with multiple heads
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, num_classes)
        )
        
        # Enhanced calibration parameters
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Anti-collapse: Multiple prediction heads
        self.auxiliary_heads = nn.ModuleList([
            nn.Linear(d_model, num_classes) for _ in range(2)
        ])
        
        # Anti-collapse: Prediction diversity
        self.diversity_weight = 0.01
        
        # Initialize weights with better initialization
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with better initialization for robustness."""
        if isinstance(module, nn.Linear):
            if module.out_features == self.num_classes:
                # Initialize classifier with smaller weights
                nn.init.xavier_uniform_(module.weight, gain=0.05)
            else:
                nn.init.xavier_uniform_(module.weight, gain=1.0)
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
        """Initialize classifier with balanced priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            # Balanced priors (1.0x multiplier instead of 1.5x)
            balanced_log_priors = log_priors * 1.0
            
            with torch.no_grad():
                self.class_bias.data = balanced_log_priors
                # Initialize all classifier heads
                self.classifier[-1].bias.data = balanced_log_priors
                for aux_head in self.auxiliary_heads:
                    aux_head.bias.data = balanced_log_priors
    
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
        hierarchical_out = self.hierarchical_fusion(fused_global)
        
        # Temporal convolution
        conv_input = hierarchical_out.transpose(1, 2)  # [batch, d_model, seq_len]
        conv_out = self.temporal_conv(conv_input)
        conv_out = conv_out.transpose(1, 2)  # [batch, seq_len, d_model]
        
        # Global pooling (mean + max)
        pooled_mean = conv_out.mean(dim=1)
        pooled_max, _ = conv_out.max(dim=1)
        pooled = (pooled_mean + pooled_max) / 2
        
        # Main classification
        logits = self.classifier(pooled)
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Anti-collapse: Multiple auxiliary predictions
        aux_logits = []
        for aux_head in self.auxiliary_heads:
            aux_out = aux_head(pooled)
            aux_logits.append(aux_out)
        
        # Anti-collapse: Prediction diversity regularization
        if self.training and len(aux_logits) > 0:
            all_logits = torch.stack([logits] + aux_logits, dim=0)  # [n_heads, batch, num_classes]
            logits_std = all_logits.std(dim=0)  # [batch, num_classes]
            diversity_loss = -logits_std.mean()  # Encourage prediction diversity
            if hasattr(self, 'prediction_diversity_loss'):
                self.prediction_diversity_loss = diversity_loss
            else:
                self.prediction_diversity_loss = diversity_loss
        
        return {
            'logits': logits,
            'aux_logits': aux_logits,
            'h_seq': conv_out,
            'h_last': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'group_outputs': {k: v.mean(dim=1) for k, v in group_outputs.items()}
        } 