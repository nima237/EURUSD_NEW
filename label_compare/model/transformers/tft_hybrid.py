import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class ImprovedVariableSelection(nn.Module):
    """Lightweight Variable Selection with attention - key enhancement from enhanced TFT."""
    
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Lightweight feature attention
        self.feature_attention = nn.Sequential(
            nn.Linear(input_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, input_dim),
            nn.Sigmoid()
        )
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        
        # Compute feature attention weights (global across sequence)
        x_pooled = x.mean(dim=1)  # (batch_size, input_dim)
        attention_weights = self.feature_attention(x_pooled)  # (batch_size, input_dim)
        
        # Apply attention to features
        x_weighted = x * attention_weights.unsqueeze(1)  # (batch_size, seq_len, input_dim)
        
        # Project to d_model
        output = self.input_proj(x_weighted)  # (batch_size, seq_len, d_model)
        
        return output, attention_weights

class EnhancedGRN(nn.Module):
    """Simplified but effective Gated Residual Network."""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.hidden_dim = d_model * 2
        
        # Main transformation
        self.linear1 = nn.Linear(d_model, self.hidden_dim)
        self.linear2 = nn.Linear(self.hidden_dim, d_model)
        
        # Gate
        self.gate = nn.Linear(self.hidden_dim, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # Main path
        h = F.gelu(self.linear1(x))
        h = self.dropout(h)
        
        # Gated output
        gate = torch.sigmoid(self.gate(h))
        output = gate * self.linear2(h)
        
        # Residual connection and layer norm
        return self.layer_norm(x + output)

class HybridTFTModel(nn.Module):
    """Hybrid TFT: Proven hyperparameters + selective architectural improvements."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=96, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        
        # KEY IMPROVEMENT 1: Enhanced Variable Selection (from enhanced TFT)
        self.variable_selection = ImprovedVariableSelection(input_dim, d_model, dropout)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=max(seq_len, 1000))
        
        # KEY IMPROVEMENT 2: Enhanced transformer layers with GRN
        encoder_layers = []
        for _ in range(n_layers):
            # Standard transformer layer
            transformer_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,  # Pre-norm for stability
                layer_norm_eps=1e-5
            )
            # Enhanced GRN after transformer
            grn_layer = EnhancedGRN(d_model, dropout)
            
            encoder_layers.append(nn.Sequential(transformer_layer, grn_layer))
        
        self.transformer_layers = nn.ModuleList(encoder_layers)
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # KEY IMPROVEMENT 3: Dual-path classifier (from enhanced TFT but simplified)
        # Main classifier path
        self.main_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Auxiliary classifier for regularization
        self.aux_classifier = nn.Sequential(
            nn.Linear(d_model, num_classes)
        )
        
        # Enhanced anti-collapse mechanisms (proven from original TFT)
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
        # KEY IMPROVEMENT 4: Adaptive mixing weight
        self.mix_weight = nn.Parameter(torch.tensor(0.8))  # Learnable mixing
        
        # Force minimum predictions per class
        self.min_class_prob = 0.05
        self.force_diversity = True
        
        # Class balance tracking (from original)
        self.register_buffer('class_counts', torch.ones(num_classes))
        self.register_buffer('total_samples', torch.tensor(0.0))
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Enhanced weight initialization."""
        def init_module(m):
            if isinstance(m, nn.Linear):
                if m.out_features == self.num_classes:  # Final classifier layers
                    nn.init.xavier_uniform_(m.weight, gain=0.1)
                else:
                    nn.init.xavier_uniform_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        self.apply(init_module)
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with log-priors (same as original)."""
        priors = np.bincount(y_train, minlength=self.num_classes) + 1e-6
        priors = priors / priors.sum()
        
        with torch.no_grad():
            # Initialize both main and auxiliary classifiers
            self.main_classifier[-1].bias.copy_(torch.log(torch.tensor(priors, dtype=torch.float32)))
            self.aux_classifier[-1].bias.copy_(torch.log(torch.tensor(priors, dtype=torch.float32)))
            
            # Enhanced class bias initialization
            inv_priors = 1.0 / (priors + 1e-6)
            inv_priors = inv_priors / inv_priors.sum() * len(priors)
            self.class_bias.copy_(torch.log(torch.tensor(inv_priors, dtype=torch.float32)) * 0.05)
            
            # Initialize class counts
            self.class_counts.copy_(torch.tensor(np.bincount(y_train, minlength=self.num_classes), dtype=torch.float32))
            self.total_samples.copy_(torch.tensor(len(y_train), dtype=torch.float32))
        
        print(f"Hybrid TFT initialized with log-priors: {np.log(priors)}")
        print(f"Enhanced class bias: {self.class_bias.data}")
    
    def update_class_statistics(self, predictions):
        """Update class statistics during training (from original)."""
        if self.training and predictions is not None:
            with torch.no_grad():
                pred_classes = torch.argmax(predictions, dim=-1)
                for class_idx in range(self.num_classes):
                    class_count = (pred_classes == class_idx).sum().float()
                    self.class_counts[class_idx] = 0.9 * self.class_counts[class_idx] + 0.1 * class_count
                self.total_samples = 0.9 * self.total_samples + 0.1 * predictions.size(0)
    
    def enforce_minimum_diversity(self, logits):
        """Enhanced diversity enforcement (from original but improved)."""
        if not self.training or not self.force_diversity:
            return logits
        
        batch_size = logits.size(0)
        probs = F.softmax(logits, dim=-1)
        
        # Calculate how many samples should predict each class (minimum)
        min_samples_per_class = max(1, int(batch_size * self.min_class_prob))
        
        # For each class, if too few predictions, boost the lowest logits
        for class_idx in range(self.num_classes):
            class_probs = probs[:, class_idx]
            predicted_samples = (torch.argmax(probs, dim=-1) == class_idx).sum().item()
            
            if predicted_samples < min_samples_per_class:
                shortage = min_samples_per_class - predicted_samples
                _, lowest_indices = torch.topk(class_probs, k=min(shortage * 2, batch_size), largest=False)
                
                # Adaptive boost amount
                boost_amount = 1.5 + 0.5 * (1 - predicted_samples / max(1, min_samples_per_class))
                logits[lowest_indices, class_idx] += boost_amount
        
        return logits
    
    def get_class_balance_loss(self, logits):
        """Enhanced class balance loss (from enhanced TFT but simplified)."""
        if not self.training:
            return torch.tensor(0.0, device=logits.device)
        
        probs = F.softmax(logits, dim=-1)
        batch_class_probs = torch.mean(probs, dim=0)
        
        # KL divergence from uniform distribution
        uniform_target = torch.ones_like(batch_class_probs) / self.num_classes
        kl_div = F.kl_div(torch.log(batch_class_probs + 1e-8), uniform_target, reduction='sum')
        
        # Penalty for classes with too low probability
        min_prob_penalty = torch.sum(F.relu(self.min_class_prob - batch_class_probs)) * 5.0
        
        return kl_div * 0.03 + min_prob_penalty
    
    def get_representation(self, x):
        """Get representation before classifier (for diagnostics)."""
        batch_size, seq_len, _ = x.shape
        
        # Enhanced variable selection
        h, feature_weights = self.variable_selection(x)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model)
        h = h * math.sqrt(self.d_model)
        
        # Add positional encoding
        h = self.pos_encoding(h)
        
        # Enhanced transformer layers with GRN
        for layer in self.transformer_layers:
            h = layer(h)  # Each layer is transformer + GRN
        
        # Pooling: use last token (proven to work well)
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization
        h_last = self.final_norm(h_last)
        
        return h_last
    
    def forward(self, x, mask=None):
        """Enhanced forward pass with dual classifier."""
        batch_size, seq_len, _ = x.shape
        
        # Enhanced variable selection
        h, feature_weights = self.variable_selection(x)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model)
        h = h * math.sqrt(self.d_model)
        
        # Add positional encoding
        h = self.pos_encoding(h)
        
        # Enhanced transformer layers with GRN
        for layer in self.transformer_layers:
            h = layer(h)  # Each layer is transformer + GRN
        
        # Pooling: use last token
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization
        h_last = self.final_norm(h_last)
        
        # Dual classifier paths
        main_logits = self.main_classifier(h_last)
        aux_logits = self.aux_classifier(h_last)
        
        # Adaptive mixing of classifiers
        mix_alpha = torch.sigmoid(self.mix_weight)
        logits = mix_alpha * main_logits + (1 - mix_alpha) * aux_logits
        
        # Apply class bias
        logits = logits + self.class_bias.unsqueeze(0)
        
        # Enhanced diversity enforcement
        logits = self.enforce_minimum_diversity(logits)
        
        # Temperature scaling
        logits = logits / (self.temperature.clamp(min=0.5, max=2.0) + 1e-8)
        
        # Additional anti-collapse mechanisms during training
        if self.training:
            # Adaptive noise based on prediction confidence
            probs = F.softmax(logits, dim=-1)
            confidence = torch.max(probs, dim=-1)[0]
            noise_scale = 0.015 * (1 - confidence).unsqueeze(-1)
            logits = logits + torch.randn_like(logits) * noise_scale
            
            # Emergency diversity boost (simplified)
            batch_probs = probs.mean(dim=0)
            for class_idx in range(self.num_classes):
                if batch_probs[class_idx] < 0.08:  # Less than 8% of batch
                    boost_mask = torch.rand(batch_size, device=logits.device) < 0.15
                    logits[boost_mask, class_idx] += 0.3
        
        # Update statistics and compute balance loss
        self.update_class_statistics(logits)
        balance_loss = self.get_class_balance_loss(logits)
        
        return {
            'logits': logits,
            'main_logits': main_logits,
            'aux_logits': aux_logits,
            'h_seq': h_last.unsqueeze(1),  # For compatibility
            'h_last': h_last,
            'feature_weights': feature_weights,
            'balance_loss': balance_loss,
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'mix_weight': mix_alpha.item()
        }

# Alias for backward compatibility
TFTHybridModel = HybridTFTModel