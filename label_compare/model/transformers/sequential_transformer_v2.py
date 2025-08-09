#!/usr/bin/env python3
"""
Sequential Transformer v2 - Enhanced to Match LSTM Performance
Building on v1's success, adding targeted improvements:

Key Enhancements:
1. Multi-scale temporal attention (short + long term patterns)
2. Residual LSTM-like processing for sequential bias
3. Feature-wise attention for important variable selection
4. Improved positional encoding with learnable temporal patterns
5. Ensemble-style prediction with multiple attention heads
6. Better regularization and training stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class MultiScaleCausalAttention(nn.Module):
    """Multi-scale causal attention for both short and long-term patterns."""
    
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=1000, scales=[1, 3, 7]):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scales = scales
        
        # Multi-scale Q, K, V projections
        self.qkv_projections = nn.ModuleList([
            nn.Linear(d_model, 3 * d_model, bias=False) for _ in scales
        ])
        
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Causal masks for different scales
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        )
        
        # Learnable temporal decay for each scale
        self.temporal_decays = nn.ParameterList([
            nn.Parameter(torch.tensor(0.1 / (scale + 1))) for scale in scales
        ])
        
        # Scale combination weights
        self.scale_weights = nn.Parameter(torch.ones(len(scales)) / len(scales))
        
    def forward(self, x):
        B, T, C = x.shape
        
        scale_outputs = []
        
        for i, (qkv_proj, decay) in enumerate(zip(self.qkv_projections, self.temporal_decays)):
            # Generate Q, K, V for this scale
            qkv = qkv_proj(x)  # (B, T, 3*C)
            qkv = qkv.reshape(B, T, 3, self.n_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, T, head_dim)
            q, k, v = qkv[0], qkv[1], qkv[2]
            
            # Attention scores
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # Apply causal mask
            if T <= self.causal_mask.size(0):
                mask = self.causal_mask[:T, :T]
                scores = scores.masked_fill(mask, float('-inf'))
            
            # Apply scale-specific temporal decay
            time_positions = torch.arange(T, device=x.device).float()
            time_distances = time_positions.unsqueeze(1) - time_positions.unsqueeze(0)
            time_weights = torch.exp(-decay * torch.clamp(time_distances, min=0))
            scores = scores + torch.log(time_weights + 1e-8)
            
            # Attention weights and output
            attn = torch.nn.functional.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            
            out = torch.matmul(attn, v)  # (B, n_heads, T, head_dim)
            out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
            
            scale_outputs.append(out)
        
        # Combine multi-scale outputs
        scale_weights = torch.nn.functional.softmax(self.scale_weights, dim=0)
        combined_output = sum(w * out for w, out in zip(scale_weights, scale_outputs))
        
        return self.out_proj(combined_output)

class LSTMLikeGate(nn.Module):
    """LSTM-like gating mechanism for sequential processing."""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        self.input_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.forget_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.output_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.candidate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Tanh()
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x_curr, h_prev):
        """
        x_curr: (B, d_model) - current input
        h_prev: (B, d_model) - previous hidden state
        """
        combined = torch.cat([x_curr, h_prev], dim=-1)
        
        i_gate = self.input_gate(combined)
        f_gate = self.forget_gate(combined)
        o_gate = self.output_gate(combined)
        candidate = self.candidate(combined)
        
        # LSTM-like update
        h_new = f_gate * h_prev + i_gate * candidate
        h_new = self.dropout(h_new)
        
        output = o_gate * torch.tanh(h_new)
        
        return output, h_new

class FeatureAttention(nn.Module):
    """Feature-wise attention to identify important variables."""
    
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        
        self.feature_importance = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, input_dim),
            nn.Sigmoid()
        )
        
        self.feature_transform = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model)
        )
        
    def forward(self, x):
        """
        x: (B, T, input_dim)
        """
        B, T, F = x.shape
        
        # Compute feature importance weights
        # Average over time to get feature importance
        x_avg = x.mean(dim=1)  # (B, F)
        importance = self.feature_importance(x_avg)  # (B, F)
        
        # Apply feature attention
        x_weighted = x * importance.unsqueeze(1)  # (B, T, F)
        
        # Transform to model dimension
        x_transformed = self.feature_transform(x_weighted)  # (B, T, d_model)
        
        return x_transformed, importance

class EnhancedSequentialBlock(nn.Module):
    """Enhanced sequential block with multi-scale attention and LSTM-like gates."""
    
    def __init__(self, d_model, n_heads, dropout=0.1, ff_mult=4):
        super().__init__()
        
        self.multi_scale_attention = MultiScaleCausalAttention(d_model, n_heads, dropout)
        self.lstm_gate = LSTMLikeGate(d_model, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Enhanced feed-forward with residual connections
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, hidden_state=None):
        B, T, C = x.shape
        
        if hidden_state is None:
            hidden_state = torch.zeros(B, C, device=x.device)
        
        # Multi-scale attention
        attn_out = self.multi_scale_attention(self.norm1(x))
        x = x + attn_out
        
        # Sequential processing with LSTM-like gates
        outputs = []
        for t in range(T):
            x_t = x[:, t, :]  # (B, C)
            out_t, hidden_state = self.lstm_gate(self.norm2(x_t), hidden_state)
            outputs.append(out_t.unsqueeze(1))
        
        sequential_out = torch.cat(outputs, dim=1)  # (B, T, C)
        
        # Feed-forward with residual
        ff_out = self.ff(self.norm3(sequential_out))
        output = sequential_out + ff_out
        
        return output, hidden_state

class SequentialTransformerV2(nn.Module):
    """
    Sequential Transformer v2 - Enhanced Architecture
    
    Combines the best of transformers and LSTMs:
    - Multi-scale temporal attention for pattern recognition
    - LSTM-like sequential processing for temporal bias
    - Feature attention for variable selection
    - Ensemble-style prediction combining multiple perspectives
    """
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=2, dropout=0.1, seq_len=45):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.num_classes = num_classes
        self.seq_len = seq_len
        
        # Feature attention and input projection
        self.feature_attention = FeatureAttention(input_dim, d_model, dropout)
        
        # Enhanced positional encoding with learnable patterns
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.temporal_patterns = nn.Parameter(torch.randn(3, seq_len, d_model) * 0.01)  # Multiple patterns
        
        # Enhanced sequential transformer blocks
        self.blocks = nn.ModuleList([
            EnhancedSequentialBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Multi-perspective pooling
        self.temporal_pooling = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 1)
        )
        
        # Attention-based pooling
        self.attention_pooling = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Ensemble classifier - multiple prediction heads
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(d_model // 2, num_classes)
            ) for _ in range(3)  # 3 different perspectives
        ])
        
        # Ensemble combination
        self.ensemble_weights = nn.Parameter(torch.ones(3) / 3)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifiers with class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                for classifier in self.classifiers:
                    classifier[-1].bias.data = log_priors
                print(f"Initialized {len(self.classifiers)} classifiers with priors: {class_probs.numpy()}")
    
    def forward(self, x):
        B, T, F = x.shape
        
        # Feature attention and projection
        x, feature_importance = self.feature_attention(x)  # (B, T, d_model)
        
        # Enhanced positional encoding with multiple patterns
        if T <= self.pos_embedding.size(1):
            pos_enc = self.pos_embedding[:, :T, :]
            # Add learnable temporal patterns
            pattern_weights = torch.nn.functional.softmax(torch.randn(3, device=x.device), dim=0)
            temporal_pattern = sum(w * pattern[:T, :] for w, pattern in zip(pattern_weights, self.temporal_patterns))
            x = x + pos_enc + temporal_pattern.unsqueeze(0)
        
        # Apply enhanced sequential transformer blocks
        hidden_state = None
        for block in self.blocks:
            x, hidden_state = block(x, hidden_state)
        
        # Final normalization
        x = self.final_norm(x)
        
        # Multi-perspective pooling
        
        # 1. Temporal attention pooling
        pool_weights = self.temporal_pooling(x)  # (B, T, 1)
        pool_weights = torch.nn.functional.softmax(pool_weights.squeeze(-1), dim=1)  # (B, T)
        temporal_pooled = torch.sum(x * pool_weights.unsqueeze(-1), dim=1)  # (B, d_model)
        
        # 2. Attention-based pooling
        query = self.pool_query.expand(B, -1, -1)  # (B, 1, d_model)
        attn_pooled, _ = self.attention_pooling(query, x, x)  # (B, 1, d_model)
        attn_pooled = attn_pooled.squeeze(1)  # (B, d_model)
        
        # 3. Last timestep (LSTM-like)
        last_pooled = x[:, -1, :]  # (B, d_model)
        
        # Ensemble predictions
        pooled_representations = [temporal_pooled, attn_pooled, last_pooled]
        logits_list = [classifier(pooled) for classifier, pooled in zip(self.classifiers, pooled_representations)]
        
        # Combine ensemble predictions
        ensemble_weights = torch.nn.functional.softmax(self.ensemble_weights, dim=0)
        final_logits = sum(w * logits for w, logits in zip(ensemble_weights, logits_list))
        
        return {
            'logits': final_logits,
            'pool_weights': pool_weights,
            'feature_importance': feature_importance,
            'ensemble_weights': ensemble_weights,
            'individual_logits': logits_list,
            'representations': temporal_pooled  # Main representation
        }
    
    def get_representation(self, x):
        """Get learned representations for analysis."""
        with torch.no_grad():
            output = self.forward(x)
            return output['representations']