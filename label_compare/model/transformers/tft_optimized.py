import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class AdaptiveVariableSelection(nn.Module):
    """Advanced Variable Selection with dynamic feature weighting."""
    
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Multi-scale feature attention
        self.global_attention = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, input_dim),
            nn.Sigmoid()
        )
        
        # Local feature importance
        self.local_attention = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, input_dim),
            nn.Sigmoid()
        )
        
        # Input projection with residual
        self.input_proj = nn.Linear(input_dim, d_model)
        self.residual_proj = nn.Linear(input_dim, d_model) if input_dim != d_model else nn.Identity()
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        
        # Global attention across all features
        global_weights = self.global_attention(x.mean(dim=1, keepdim=True))  # (B, 1, input_dim)
        
        # Local attention per timestep
        local_weights = self.local_attention(x)  # (B, seq_len, input_dim)
        
        # Combine attention weights
        combined_weights = 0.7 * global_weights + 0.3 * local_weights
        
        # Apply attention
        attended_x = x * combined_weights
        
        # Project with residual connection
        projected = self.input_proj(attended_x)
        residual = self.residual_proj(x)
        
        return projected + 0.1 * residual

class EnhancedGatedResidualNetwork(nn.Module):
    """Enhanced GRN with better gradient flow and stability."""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Primary transformation
        self.linear1 = nn.Linear(d_model, d_model * 2)
        self.linear2 = nn.Linear(d_model * 2, d_model)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        residual = x
        
        # First transformation with normalization
        x = self.norm1(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        
        # Second transformation
        x = self.linear2(x)
        
        # Gating
        gate_weights = self.gate(residual)
        x = x * gate_weights
        
        # Residual connection with normalization
        return self.norm2(x + residual)

class MultiScaleAttention(nn.Module):
    """Multi-scale attention with different temporal receptive fields."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Multi-scale projections
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        # Different scales for different heads
        self.scales = nn.Parameter(torch.linspace(0.5, 2.0, n_heads))
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        
        # Initialize with Xavier
        nn.init.xavier_uniform_(self.w_q.weight)
        nn.init.xavier_uniform_(self.w_k.weight)
        nn.init.xavier_uniform_(self.w_v.weight)
        nn.init.xavier_uniform_(self.w_o.weight)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        
        # Linear projections
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention with multi-scale
        scores = torch.matmul(Q, K.transpose(-2, -1))
        
        # Apply different scales to different heads
        for i, scale in enumerate(self.scales):
            scores[:, i] = scores[:, i] * (scale / math.sqrt(self.d_k))
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        # Output projection
        output = self.w_o(attn_output)
        
        # Residual connection with normalization
        return self.norm(output + x)

class OptimizedTFTModel(nn.Module):
    """Optimized TFT model with targeted improvements for better performance."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=60):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Enhanced variable selection
        self.variable_selection = AdaptiveVariableSelection(input_dim, d_model, dropout)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len)
        
        # Multi-scale attention layers
        self.attention_layers = nn.ModuleList([
            MultiScaleAttention(d_model, n_heads, dropout) 
            for _ in range(n_layers)
        ])
        
        # Enhanced GRN layers
        self.grn_layers = nn.ModuleList([
            EnhancedGatedResidualNetwork(d_model, dropout) 
            for _ in range(n_layers)
        ])
        
        # Temporal fusion with multiple pooling strategies
        self.temporal_fusion = nn.ModuleDict({
            'last': nn.Identity(),
            'mean': nn.Identity(),
            'max': nn.Identity(),
            'attention': nn.Sequential(
                nn.Linear(d_model, 1),
                nn.Softmax(dim=1)
            )
        })
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),  # 4 pooling strategies
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )
        
        # Improved classifier with better initialization
        self.classifier = ClassifierHead(d_model, num_classes)
        
        # Class bias for better calibration
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        
        # Temperature for calibration
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with improved strategy."""
        if isinstance(module, nn.Linear):
            if module.out_features == self.num_classes:  # Classifier layer
                nn.init.xavier_uniform_(module.weight, gain=0.1)  # Smaller gain for classifier
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifier with class priors for better calibration."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.class_bias.data = log_priors
                # Initialize classifier output layer bias with log priors
                if hasattr(self.classifier, 'out') and self.classifier.out.bias is not None:
                    self.classifier.out.bias.data = log_priors
    
    def forward(self, x):
        batch_size, seq_len, n_features = x.shape
        
        # Variable selection with enhanced attention
        x = self.variable_selection(x)  # (B, seq_len, d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Multi-layer attention and GRN processing
        for attention_layer, grn_layer in zip(self.attention_layers, self.grn_layers):
            # Multi-scale attention
            x = attention_layer(x)
            # Enhanced gated residual network
            x = grn_layer(x)
        
        # Multiple temporal pooling strategies
        # 1. Last timestep
        last_pool = x[:, -1, :]  # (B, d_model)
        
        # 2. Mean pooling
        mean_pool = x.mean(dim=1)  # (B, d_model)
        
        # 3. Max pooling
        max_pool = x.max(dim=1)[0]  # (B, d_model)
        
        # 4. Attention pooling
        attn_weights = self.temporal_fusion['attention'](x)  # (B, seq_len, 1)
        attn_pool = (x * attn_weights).sum(dim=1)  # (B, d_model)
        
        # Concatenate all pooling strategies
        fused_features = torch.cat([last_pool, mean_pool, max_pool, attn_pool], dim=-1)
        
        # Feature fusion
        fused_features = self.feature_fusion(fused_features)  # (B, d_model)
        
        # Classification with bias and temperature scaling
        logits = self.classifier(fused_features)  # (B, num_classes)
        logits = logits + self.class_bias  # Add class bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)  # Temperature scaling
        
        # Return dictionary for compatibility with trainer
        return {
            'logits': logits,
            'h_seq': fused_features.unsqueeze(1),  # For compatibility
            'h_last': fused_features,
            'temperature': self.temperature.item(),  # For monitoring
            'class_bias': self.class_bias.detach()  # For monitoring
        }
    
    def get_representation(self, x):
        """Get learned representations."""
        batch_size, seq_len, n_features = x.shape
        
        # Variable selection
        x = self.variable_selection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Process through attention and GRN layers
        for attention_layer, grn_layer in zip(self.attention_layers, self.grn_layers):
            x = attention_layer(x)
            x = grn_layer(x)
        
        # Return mean pooled representation
        return x.mean(dim=1)