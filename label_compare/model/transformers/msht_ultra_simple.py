import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class UltraSimpleMultiScaleAttention(nn.Module):
    """Ultra-simple multi-scale attention with minimal parameters"""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        
        # Single attention head
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Simple attention with residual
        attn_out, attn_weights = self.attention(x, x, x, need_weights=True, average_attn_weights=True)
        # Save last attention weights for explainability (shape: [batch, tgt_len, src_len])
        self.last_attn_weights = attn_weights
        out = self.layer_norm(x + attn_out)
        return self.dropout(out)

class UltraSimpleFeatureGroupEncoder(nn.Module):
    """Ultra-simple encoder for feature groups"""
    
    def __init__(self, input_dim, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=1000)
        
        # Single attention layer
        self.attention = UltraSimpleMultiScaleAttention(d_model, n_heads, dropout)
        
        # Simple feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout)
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        
        # Attention
        x = self.attention(x)
        
        # Feed-forward
        ffn_out = self.ffn(x)
        x = self.layer_norm(x + ffn_out)
        
        return x

class UltraSimpleCrossGroupAttention(nn.Module):
    """Ultra-simple cross-group attention"""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # Simple cross-attention
        self.cross_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, group_outputs):
        # group_outputs: list of [batch, seq_len, d_model]
        batch_size, seq_len, d_model = group_outputs[0].shape
        
        # Concatenate groups along sequence dimension
        concatenated = torch.cat(group_outputs, dim=1)  # [batch, seq_len*n_groups, d_model]
        
        # Apply cross-attention
        attended, attn_weights = self.cross_attention(
            concatenated, concatenated, concatenated, need_weights=True, average_attn_weights=True
        )
        # Save last attention weights for explainability
        self.last_attn_weights = attn_weights
        
        # Split back to groups
        split_size = seq_len
        group_attended = torch.split(attended, split_size, dim=1)
        
        # Average across groups
        fused_global = torch.stack(group_attended).mean(dim=0)
        fused_global = self.layer_norm(fused_global)
        fused_global = self.dropout(fused_global)
        
        return fused_global, group_attended

class UltraSimpleMSHT(nn.Module):
    """
    Ultra-Simple Multi-Scale Hierarchical Transformer
    Minimal parameters while maintaining sophisticated features
    """
    
    def __init__(self, input_dim, num_classes, d_model=32, n_heads=2, 
                 dropout=0.3, seq_len=45, group_dropout_p: float = 0.0,
                 residual_concat: bool = False, mlp_head: bool = False,
                 long_fund_branch: bool = False, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        self.seq_len = seq_len
        self.group_dropout_p = float(group_dropout_p) if group_dropout_p is not None else 0.0
        self.use_residual_concat = bool(residual_concat)
        self.use_mlp_head = bool(mlp_head)
        self.use_long_fund_branch = bool(long_fund_branch)
        
        # Feature group definitions
        self.feature_groups = {
            'price': (0, 5),      # EURUSD OHLCV
            'fundamental': (5, 31), # Market/Rates/Economic
            'technical': (31, 73),  # Technical indicators
            'sentiment': (73, 88)   # News sentiment
        }
        
        # Ultra-simple group encoders
        self.group_encoders = nn.ModuleDict()
        for group_name, (start_idx, end_idx) in self.feature_groups.items():
            group_dim = end_idx - start_idx
            self.group_encoders[group_name] = UltraSimpleFeatureGroupEncoder(
                group_dim, d_model, n_heads, dropout
            )
        
        # Ultra-simple cross-group attention
        self.cross_group_attention = UltraSimpleCrossGroupAttention(
            d_model, n_heads, dropout
        )
        
        # Simple temporal convolution
        self.temporal_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)

        # Conditioning: let fundamentals + sentiment modulate the technical stream (FiLM + gate)
        self.film_mlp = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, 2 * d_model)
        )
        self.tech_gate_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        
        # Optional long-horizon branch for fundamentals/sentiment (dilated conv)
        if self.use_long_fund_branch:
            # Larger receptive field to capture slower signals
            self.long_branch_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=5, dilation=5)
            nn.init.kaiming_normal_(self.long_branch_conv.weight, mode='fan_out', nonlinearity='relu')
            if self.long_branch_conv.bias is not None:
                nn.init.constant_(self.long_branch_conv.bias, 0)

        # Classifier (optionally with residual concat and long-branch)
        classifier_in_dim = d_model
        if self.use_residual_concat:
            classifier_in_dim += 2 * d_model
        if self.use_long_fund_branch:
            classifier_in_dim += d_model
        if self.use_mlp_head:
            self.classifier = nn.Sequential(
                nn.Linear(classifier_in_dim, 2 * d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * d_model, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(classifier_in_dim, num_classes)
            )
        
        # Calibration parameters
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with conservative initialization."""
        if isinstance(module, nn.Linear):
            if module.out_features == self.num_classes:
                # Initialize classifier with very small weights
                nn.init.xavier_uniform_(module.weight, gain=0.01)
            else:
                nn.init.xavier_uniform_(module.weight, gain=0.5)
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
        """Initialize classifier with conservative priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            # Conservative priors (0.5x multiplier)
            conservative_log_priors = log_priors * 0.5
            
            with torch.no_grad():
                self.class_bias.data = conservative_log_priors
                # Initialize classifier bias
                self.classifier[-1].bias.data = conservative_log_priors
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Split input into feature groups
        group_outputs = {}
        for group_name, (start_idx, end_idx) in self.feature_groups.items():
            group_data = x[:, :, start_idx:end_idx]
            group_outputs[group_name] = self.group_encoders[group_name](group_data)
        
        # FiLM-condition technical with fundamentals + sentiment context if available
        fund_ctx = None
        sent_ctx = None
        if 'fundamental' in group_outputs:
            fund_ctx = group_outputs['fundamental'].mean(dim=1)                   # [B, D]
        if 'sentiment' in group_outputs:
            sent_ctx = group_outputs['sentiment'].mean(dim=1)                     # [B, D]
        if 'technical' in group_outputs and fund_ctx is not None and sent_ctx is not None:
            tech_seq = group_outputs['technical']                                  # [B, T, D]
            ctx = torch.cat([fund_ctx, sent_ctx], dim=-1)                         # [B, 2D]
            gamma_beta = self.film_mlp(ctx)                                       # [B, 2D]
            gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)                      # [B, D], [B, D]
            alpha = self.tech_gate_mlp(ctx).view(-1, 1, 1)                        # [B,1,1]
            mod_tech = tech_seq * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)  # FiLM
            tech_seq = alpha * mod_tech + (1.0 - alpha) * tech_seq                # gated blend
            group_outputs['technical'] = tech_seq

        # Group dropout: randomly zero the technical stream during training
        if self.training and self.group_dropout_p > 0.0 and 'technical' in group_outputs:
            if torch.rand(1, device=group_outputs['technical'].device).item() < self.group_dropout_p:
                group_outputs['technical'] = torch.zeros_like(group_outputs['technical'])

        # Cross-group attention
        group_names_order = list(group_outputs.keys())
        group_list = [group_outputs[name] for name in group_names_order]
        fused_global, group_attended = self.cross_group_attention(group_list)
        # Build cross-group source spans for attention regularization (per concatenation order)
        cross_group_spans = {}
        start = 0
        for name in group_names_order:
            cross_group_spans[name] = (start, start + seq_len)  # end is exclusive
            start += seq_len
        
        # Temporal convolution
        conv_input = fused_global.transpose(1, 2)  # [batch, d_model, seq_len]
        conv_out = self.temporal_conv(conv_input)
        conv_out = conv_out.transpose(1, 2)  # [batch, seq_len, d_model]
        
        # Global pooling (mean only for simplicity)
        pooled = conv_out.mean(dim=1)
        # Ensure contexts exist for residual concat if requested
        if fund_ctx is None:
            fund_ctx = pooled.new_zeros((pooled.size(0), self.d_model))
        if sent_ctx is None:
            sent_ctx = pooled.new_zeros((pooled.size(0), self.d_model))
        
        # Optional long-horizon pooled feature from fund/sent encoders
        extra_feats = []
        if self.use_residual_concat:
            extra_feats.extend([fund_ctx, sent_ctx])
        if self.use_long_fund_branch:
            # Build a fund/sent sequence to pass through dilated conv
            long_seq = None
            if 'fundamental' in group_outputs:
                long_seq = group_outputs['fundamental']
            if 'sentiment' in group_outputs:
                if long_seq is None:
                    long_seq = group_outputs['sentiment']
                else:
                    long_seq = 0.5 * (long_seq + group_outputs['sentiment'])
            if long_seq is None:
                long_pooled = pooled.new_zeros((pooled.size(0), self.d_model))
            else:
                # [B,T,D] -> [B,D,T]
                long_in = long_seq.transpose(1, 2)
                long_out = self.long_branch_conv(long_in)
                long_out = long_out.transpose(1, 2)
                long_pooled = long_out.mean(dim=1)
            extra_feats.append(long_pooled)

        clf_input = torch.cat([pooled] + extra_feats, dim=-1) if extra_feats else pooled
        
        # Classification with calibration
        logits = self.classifier(clf_input)
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Collect attention weights for explainability
        group_self_attn = {}
        for gname, enc in self.group_encoders.items():
            attn_w = getattr(enc.attention, 'last_attn_weights', None)
            if attn_w is not None:
                group_self_attn[gname] = attn_w.detach()
        cross_attn = getattr(self.cross_group_attention, 'last_attn_weights', None)

        return {
            'logits': logits,
            'h_seq': conv_out,
            'h_last': pooled,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'group_outputs': {k: v.mean(dim=1) for k, v in group_outputs.items()},
            'attn_group': group_self_attn,
            # Do NOT detach cross attention to allow regularization during training
            'attn_cross': cross_attn if cross_attn is not None else None,
            'cross_group_spans': cross_group_spans,
        } 