import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class AdaptiveFeatureGate(nn.Module):
    """Adaptive gating mechanism for feature importance"""
    
    def __init__(self, input_dim, d_model):
        super().__init__()
        self.feature_importance = nn.Sequential(
            nn.Linear(input_dim, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, input_dim),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Compute feature importance weights
        importance = self.feature_importance(x.mean(dim=1))  # [batch, input_dim]
        # Apply gating
        gated = x * importance.unsqueeze(1)  # [batch, seq_len, input_dim]
        return gated, importance

class TemporalPatternExtractor(nn.Module):
    """Extract temporal patterns at multiple scales"""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Multi-scale temporal attention
        self.short_term_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.medium_term_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.long_term_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # Temporal convolution kernels
        self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.medium_conv = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3)
        self.long_conv = nn.Conv1d(d_model, d_model, kernel_size=15, padding=7)
        
        # Pattern fusion
        self.pattern_fusion = nn.Linear(d_model * 3, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Multi-scale attention
        short_attn, _ = self.short_term_attn(x, x, x)
        medium_attn, _ = self.medium_term_attn(x, x, x)
        long_attn, _ = self.long_term_attn(x, x, x)
        
        # Multi-scale convolution
        x_conv = x.transpose(1, 2)  # [batch, d_model, seq_len]
        short_conv = self.short_conv(x_conv).transpose(1, 2)
        medium_conv = self.medium_conv(x_conv).transpose(1, 2)
        long_conv = self.long_conv(x_conv).transpose(1, 2)
        
        # Combine patterns
        patterns = torch.cat([short_attn, medium_attn, long_attn], dim=-1)
        fused = self.pattern_fusion(patterns)
        fused = self.layer_norm(fused + x)  # Residual connection
        
        return self.dropout(fused)

class FeatureInteractionModule(nn.Module):
    """Dynamic feature interaction learning"""
    
    def __init__(self, d_model, n_heads, n_features, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_features = n_features
        
        # Feature interaction matrix
        self.interaction_matrix = nn.Parameter(torch.randn(n_features, n_features) * 0.1)
        
        # Cross-feature attention
        self.cross_feature_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        # Feature importance learning
        self.feature_importance = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_features),
            nn.Softmax(dim=-1)
        )
        
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # Compute feature importance
        importance = self.feature_importance(x.mean(dim=1))  # [batch, n_features]
        
        # Apply interaction matrix
        interaction_weights = F.softmax(self.interaction_matrix, dim=-1)
        enhanced_importance = torch.matmul(importance, interaction_weights)
        
        # Cross-feature attention
        attn_out, _ = self.cross_feature_attn(x, x, x)
        
        # Combine with original features
        combined = torch.cat([x, attn_out], dim=-1)
        fused = self.fusion(combined)
        fused = self.layer_norm(fused + x)  # Residual connection
        
        return self.dropout(fused), enhanced_importance

class AdaptiveFeatureInteractionNetwork(nn.Module):
    """
    Adaptive Feature Interaction Network
    Novel architecture featuring:
    1. Adaptive feature gating
    2. Multi-scale temporal pattern extraction
    3. Dynamic feature interaction learning
    4. Adaptive importance weighting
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
        
        # Adaptive feature gate
        self.feature_gate = AdaptiveFeatureGate(input_dim, d_model)
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=1000)
        
        # Temporal pattern extractors
        self.pattern_extractors = nn.ModuleList([
            TemporalPatternExtractor(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Feature interaction modules
        self.interaction_modules = nn.ModuleList([
            FeatureInteractionModule(d_model, n_heads, input_dim, dropout)
            for _ in range(n_layers)
        ])
        
        # Adaptive pooling
        self.adaptive_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Multi-head classifier
        self.classifier_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.LayerNorm(d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(d_model // 2, num_classes)
            ) for _ in range(3)  # 3 different perspectives
        ])
        
        # Head fusion
        self.head_fusion = nn.Linear(num_classes * 3, num_classes)
        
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
                self.head_fusion.bias.data = enhanced_log_priors
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Adaptive feature gating
        gated_x, feature_importance = self.feature_gate(x)
        
        # Input projection
        x_proj = self.input_proj(gated_x)
        x_proj = self.pos_encoding(x_proj)
        
        # Multi-layer processing
        interaction_importances = []
        for i in range(self.n_layers):
            # Temporal pattern extraction
            x_proj = self.pattern_extractors[i](x_proj)
            
            # Feature interaction
            x_proj, interaction_imp = self.interaction_modules[i](x_proj)
            interaction_importances.append(interaction_imp)
        
        # Apply residual scaling
        x_proj = x_proj * self.learnable_residual_scale
        
        # Adaptive pooling
        pool_weights = self.adaptive_pool(x_proj)  # [batch, seq_len, 1]
        pooled = torch.sum(x_proj * pool_weights, dim=1)  # [batch, d_model]
        
        # Multi-head classification
        head_outputs = []
        for head in self.classifier_heads:
            head_out = head(pooled)
            head_outputs.append(head_out)
        
        # Fuse head outputs
        concatenated_heads = torch.cat(head_outputs, dim=-1)
        logits = self.head_fusion(concatenated_heads)
        
        # Apply calibration
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Attention diversity regularization
        if self.training:
            noise_scale = 0.01
            logits = logits + torch.randn_like(logits) * noise_scale
        
        return {
            'logits': logits,
            'h_seq': x_proj,
            'h_last': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'residual_scale': self.learnable_residual_scale.item(),
            'feature_importance': feature_importance,
            'interaction_importances': interaction_importances,
            'pool_weights': pool_weights.squeeze(-1)
        } 