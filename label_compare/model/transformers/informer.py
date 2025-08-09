import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class ProbAttention(nn.Module):
    """Probabilistic Attention for Informer."""
    def __init__(self, d_model, n_heads, dropout=0.1, factor=5):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def _prob_QK(self, Q, K, sample_k, n_top):
        """Probabilistic attention with sampling."""
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape
        
        # Sample top-k queries
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(0, L_K, (L_Q, sample_k))
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)
        
        # Find the top-k queries
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]
        
        # Use the reduced Q to compute Q_K
        Q_reduce = Q[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))
        
        return Q_K, M_top
    
    def forward(self, x, mask=None):
        # x: (B, L, d_model)
        batch_size, seq_len, _ = x.shape
        
        # Linear transformations
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # For simplicity, use standard attention instead of probabilistic
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Output projection
        output = self.w_o(context)
        
        # Residual connection and layer norm
        return self.layer_norm(x + output)

class InformerEncoderLayer(nn.Module):
    """Informer Encoder Layer."""
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, factor=5):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        
        self.attention = ProbAttention(d_model, n_heads, dropout, factor)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        # Self-attention
        x = self.attention(x, mask)
        
        # Feed-forward with residual
        ff_out = self.feed_forward(x)
        return self.layer_norm(x + ff_out)

class DistilEncoder(nn.Module):
    """Distil Encoder with downsampling."""
    def __init__(self, d_model, n_heads, n_layers, dropout=0.1, factor=5):
        super().__init__()
        self.layers = nn.ModuleList([
            InformerEncoderLayer(d_model, n_heads, dropout=dropout, factor=factor)
            for _ in range(n_layers)
        ])
        
        # Downsampling layers (every 2 layers)
        self.downsample_layers = nn.ModuleList([
            nn.AvgPool1d(kernel_size=2, stride=2) if i % 2 == 1 else nn.Identity()
            for i in range(n_layers)
        ])
        
    def forward(self, x, mask=None):
        # x: (B, L, d_model)
        for i, (layer, downsample) in enumerate(zip(self.layers, self.downsample_layers)):
            x = layer(x, mask)
            
            # Apply downsampling if needed
            if isinstance(downsample, nn.AvgPool1d):
                # Transpose for 1D pooling: (B, L, d_model) -> (B, d_model, L)
                x = x.transpose(1, 2)
                x = downsample(x)
                # Transpose back: (B, d_model, L) -> (B, L, d_model)
                x = x.transpose(1, 2)
                
                # Update mask if provided
                if mask is not None:
                    mask = mask[:, ::2]  # Downsample mask
        
        return x

class InformerModel(nn.Module):
    """Informer model for time series classification with encoder-only architecture."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=60, factor=5, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        self.factor = factor
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model, bias=True)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=max(seq_len + 10, 1000))
        
        # Encoder: Use Informer encoder with distillation
        self.encoder = DistilEncoder(d_model, n_heads, n_layers, dropout, factor)
        
        # Final normalization layers
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout_final = nn.Dropout(dropout * 0.5)  # Lighter dropout before classifier
        
        # Improved classifier head (like successful TFT)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights with improved stability."""
        def init_module(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)  # Slightly smaller initial weights
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        self.apply(init_module)
        
        # Special initialization for classifier final layer
        if isinstance(self.classifier[-1], nn.Linear):
            nn.init.xavier_uniform_(self.classifier[-1].weight, gain=0.1)  # Very small initial weights
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with log-priors for better training stability."""
        priors = np.bincount(y_train, minlength=3) + 1e-6
        priors = priors / priors.sum()
        
        with torch.no_grad():
            # Set bias of final layer to log-priors
            if isinstance(self.classifier[-1], nn.Linear):
                self.classifier[-1].bias.copy_(torch.log(torch.tensor(priors, dtype=torch.float32)))
        
        print(f"Initialized Informer classifier with log-priors: {np.log(priors)}")
    
    def get_representation(self, x):
        """Get representation before classifier (for diagnostics)."""
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_proj(x)  # (B, L, d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply encoder
        x = self.encoder(x)  # (B, L, d_model)
        
        return x
    
    def logits_stats(self, logits):
        """Debug utility to compute logits statistics."""
        with torch.no_grad():
            return {
                'mean': logits.mean().item(),
                'std': logits.std().item(),
                'min': logits.min().item(),
                'max': logits.max().item(),
                'nan_count': torch.isnan(logits).sum().item()
            }
    
    def forward(self, x, mask=None):
        """
        Forward pass with encoder-only classification.
        
        Args:
            x: (B, L, F) input sequences
            mask: (B, L) attention mask (optional)
        
        Returns:
            dict with 'logits'
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_proj(x)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model) - Transformer best practice
        x = x * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply encoder
        x = self.encoder(x)  # (B, L, d_model)
        
        # Better pooling: weighted average of all positions (like successful TFT)
        attention_weights = F.softmax(torch.mean(x, dim=-1), dim=-1)  # (B, L)
        h_pooled = torch.sum(x * attention_weights.unsqueeze(-1), dim=1)  # (B, d_model)
        
        # Final normalization and dropout
        h_pooled = self.final_norm(h_pooled)
        h_pooled = self.dropout_final(h_pooled)
        
        # Classifier
        logits = self.classifier(h_pooled)
        

        
        return {
            'logits': logits,
            'h_seq': x,  # For compatibility 
            'h_pooled': h_pooled
        }