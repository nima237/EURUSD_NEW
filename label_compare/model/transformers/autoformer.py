import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding

class SeriesDecomp(nn.Module):
    """Enhanced Series Decomposition for Autoformer."""
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        # Use multiple kernel sizes for better trend extraction
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size//2)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(kernel_size)
        
        # Learnable trend extraction
        self.trend_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, 
                                  padding=kernel_size//2, bias=False)
        nn.init.constant_(self.trend_conv.weight, 1.0/kernel_size)  # Initialize as moving average
        
    def forward(self, x):
        # x: (B, L, d_model)
        batch_size, seq_len, d_model = x.shape
        
        # Transpose for 1D operations: (B, L, d_model) -> (B, d_model, L)
        x_t = x.transpose(1, 2)
        
        # Extract trend using multiple methods and combine
        trend1 = self.avg_pool(x_t)  # Moving average trend
        
        # Apply learnable trend extraction per feature
        trend2 = []
        for i in range(d_model):
            feature = x_t[:, i:i+1, :]  # (B, 1, L)
            trend_feature = self.trend_conv(feature)
            trend2.append(trend_feature)
        trend2 = torch.cat(trend2, dim=1)  # (B, d_model, L)
        
        # Combine trends with learned weighting
        alpha = 0.7  # Weight for moving average
        x_trend = alpha * trend1 + (1 - alpha) * trend2
        
        # Transpose back: (B, d_model, L) -> (B, L, d_model)
        x_trend = x_trend.transpose(1, 2)
        
        # Seasonal component is the residual
        x_seasonal = x - x_trend
        return x_seasonal, x_trend

class AutoCorrelation(nn.Module):
    """Auto-Correlation Attention for Autoformer."""
    def __init__(self, d_model, n_heads, dropout=0.1, factor=1):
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
        
    def time_delay_agg_training(self, values, corr):
        """Time delay aggregation during training."""
        batch, head, length, d_k = values.shape
        length = values.shape[2]
        
        # Find top-k correlations
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
        weights = torch.stack([mean_value[:, index[i]] for i in range(top_k)], dim=-1)
        
        # Aggregation
        tmp_corr = torch.softmax(weights, dim=-1)
        tmp_values = values
        delays_agg = torch.zeros_like(values).float()
        for i in range(top_k):
            pattern = torch.roll(tmp_values, -int(index[i]), -1)
            delays_agg = delays_agg + pattern * (tmp_corr[:, i:i+1]).unsqueeze(-1).unsqueeze(-1)
        
        return delays_agg
    
    def forward(self, x, mask=None):
        # x: (B, L, d_model)
        batch_size, seq_len, _ = x.shape
        
        # Linear transformations
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Implement simplified autocorrelation mechanism
        # Compute autocorrelation in frequency domain for efficiency
        Q_fft = torch.fft.rfft(Q, dim=-1)
        K_fft = torch.fft.rfft(K, dim=-1)
        
        # Autocorrelation via element-wise multiplication in frequency domain
        corr_fft = Q_fft * torch.conj(K_fft)
        corr = torch.fft.irfft(corr_fft, n=seq_len, dim=-1)
        
        # Normalize correlation
        corr = corr / math.sqrt(self.d_k)
        
        # Apply softmax to get attention weights
        if mask is not None:
            corr = corr.masked_fill(mask.unsqueeze(1).unsqueeze(1) == 0, -1e9)
        
        attn_weights = F.softmax(corr, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Output projection
        output = self.w_o(context)
        
        # Residual connection and layer norm
        return self.layer_norm(x + output)

class AutoformerEncoderLayer(nn.Module):
    """Autoformer Encoder Layer."""
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, factor=1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        
        self.attention = AutoCorrelation(d_model, n_heads, dropout, factor)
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

class AutoformerEncoder(nn.Module):
    """Autoformer Encoder with series decomposition."""
    def __init__(self, d_model, n_heads, n_layers, dropout=0.1, factor=1, kernel_size=25):
        super().__init__()
        self.decomp = SeriesDecomp(kernel_size)
        self.layers = nn.ModuleList([
            AutoformerEncoderLayer(d_model, n_heads, dropout=dropout, factor=factor)
            for _ in range(n_layers)
        ])
        
    def forward(self, x, mask=None):
        # x: (B, L, d_model)
        # Series decomposition
        x_res, x_avg = self.decomp(x)
        
        # Apply encoder layers
        for layer in self.layers:
            x_res = layer(x_res, mask)
        
        # Add back the trend
        return x_res + x_avg

class AutoformerModel(nn.Module):
    """Autoformer model for time series classification with encoder-only architecture."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=60, factor=1, kernel_size=25, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        self.factor = factor
        self.kernel_size = kernel_size
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model, bias=True)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=max(seq_len + 10, 1000))
        
        # Encoder: Use Autoformer encoder with series decomposition
        self.encoder = AutoformerEncoder(d_model, n_heads, n_layers, dropout, factor, kernel_size)
        
        # Final normalization layers
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout_final = nn.Dropout(dropout * 0.5)  # Lighter dropout before classifier
        
        # Even better classifier head with more regularization
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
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
        
        print(f"Initialized Autoformer classifier with log-priors: {np.log(priors)}")
    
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