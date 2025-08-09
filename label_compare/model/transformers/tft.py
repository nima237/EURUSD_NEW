import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class TFTModel(nn.Module):
    """Simplified and Stable TFT for time series classification."""
    
    def __init__(self, input_dim, num_classes, d_model=128, n_heads=4, 
                 n_layers=3, dropout=0.1, seq_len=60, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        
        # Simple variable selection (learnable feature weights)
        self.feature_weights = nn.Parameter(torch.ones(input_dim))
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len=max(seq_len, 1000))
        
        # Standard transformer encoder layers (stable)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
            layer_norm_eps=1e-5
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)
        
        # Enhanced classifier head with better stability
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),  # Light dropout
            nn.Linear(d_model // 2, num_classes)
        )
        
        # ULTRA-STRONG Anti-collapse mechanisms
        self.class_bias = nn.Parameter(torch.zeros(num_classes))  # Per-class bias
        self.temperature = nn.Parameter(torch.ones(1))  # Temperature scaling
        
        # Force minimum predictions per class
        self.min_class_prob = 0.05  # Minimum 5% predictions per class
        self.force_diversity = True  # Force prediction diversity
        
        # Class balance regularization
        self.register_buffer('class_counts', torch.ones(num_classes))
        self.register_buffer('total_samples', torch.tensor(0.0))
        
        # Adaptive class boosting
        self.register_buffer('class_boost', torch.ones(num_classes))
        self.boost_strength = 0.2
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights with enhanced stability."""
        def init_module(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)  # Smaller initial weights
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
        self.apply(init_module)
        
        # Special initialization for final classifier layer
        if isinstance(self.classifier[-1], nn.Linear):
            nn.init.xavier_uniform_(self.classifier[-1].weight, gain=0.1)  # Very small weights
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Initialize classifier with log-priors for better training stability."""
        priors = np.bincount(y_train, minlength=3) + 1e-6
        priors = priors / priors.sum()
        
        with torch.no_grad():
            # Set bias of final layer to log-priors
            if isinstance(self.classifier[-1], nn.Linear):
                self.classifier[-1].bias.copy_(torch.log(torch.tensor(priors, dtype=torch.float32)))
            
            # Initialize class bias with slight preference for minority classes
            minority_boost = 1.0 / (priors + 1e-6)
            minority_boost = minority_boost / minority_boost.sum() * len(priors)  # Normalize
            self.class_bias.copy_(torch.log(torch.tensor(minority_boost, dtype=torch.float32)) * 0.1)
            
            # Initialize class counts for tracking
            self.class_counts.copy_(torch.tensor(np.bincount(y_train, minlength=3), dtype=torch.float32))
            self.total_samples.copy_(torch.tensor(len(y_train), dtype=torch.float32))
        
        print(f"Enhanced TFT initialized with log-priors: {np.log(priors)}")
        print(f"Class bias initialized: {self.class_bias.data}")
    
    def update_class_statistics(self, predictions):
        """Update class statistics during training for adaptive regularization."""
        if self.training and predictions is not None:
            with torch.no_grad():
                pred_classes = torch.argmax(predictions, dim=-1)
                for class_idx in range(self.num_classes):
                    class_count = (pred_classes == class_idx).sum().float()
                    self.class_counts[class_idx] = 0.9 * self.class_counts[class_idx] + 0.1 * class_count
                self.total_samples = 0.9 * self.total_samples + 0.1 * predictions.size(0)
    
    def enforce_minimum_diversity(self, logits):
        """FORCE minimum diversity in predictions - ULTRA STRONG."""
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
                # Find samples with lowest probability for this class
                shortage = min_samples_per_class - predicted_samples
                _, lowest_indices = torch.topk(class_probs, k=min(shortage * 2, batch_size), largest=False)
                
                # Boost logits for this class for these samples
                boost_amount = 2.0  # Strong boost
                logits[lowest_indices, class_idx] += boost_amount
        
        return logits
    
    def get_class_balance_loss(self, logits):
        """Compute STRONG class balance regularization loss."""
        if not self.training:
            return torch.tensor(0.0, device=logits.device)
        
        probs = F.softmax(logits, dim=-1)
        batch_class_probs = torch.mean(probs, dim=0)  # Average probability per class in batch
        
        # Multiple regularization terms
        losses = []
        
        # 1. KL divergence from uniform distribution
        uniform_target = torch.ones_like(batch_class_probs) / self.num_classes
        kl_div = F.kl_div(torch.log(batch_class_probs + 1e-8), uniform_target, reduction='sum')
        losses.append(kl_div * 0.05)  # Stronger weight
        
        # 2. Penalty for classes with too low probability
        min_prob_penalty = torch.sum(F.relu(self.min_class_prob - batch_class_probs)) * 10.0
        losses.append(min_prob_penalty)
        
        # 3. Entropy regularization - encourage high entropy
        entropy = -torch.sum(batch_class_probs * torch.log(batch_class_probs + 1e-8))
        max_entropy = math.log(self.num_classes)
        entropy_loss = (max_entropy - entropy) * 0.1
        losses.append(entropy_loss)
        
        return sum(losses)
    
    def get_representation(self, x):
        """Get representation before classifier (for diagnostics)."""
        B, L, n_features = x.shape
        
        # Simple variable selection via learnable weights
        feature_weights = F.softmax(self.feature_weights, dim=0)
        x_selected = x * feature_weights.unsqueeze(0).unsqueeze(0)  # (1, 1, F)
        
        # Project to d_model
        x = self.input_proj(x_selected)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model) - Transformer best practice
        x = x * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoder (pre-norm)
        h = self.transformer(x)  # (B, L, d_model)
        
        # Pooling: use last token
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization before classifier
        h_last = self.final_norm(h_last)
        
        return h_last
    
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
        Forward pass.
        
        Args:
            x: (B, L, F) input sequences
            mask: (B, L) attention mask (optional)
        
        Returns:
            dict with 'logits' and 'features'
        """
        B, L, n_features = x.shape
        
        # Simple variable selection via learnable weights
        feature_weights = F.softmax(self.feature_weights, dim=0)
        x_selected = x * feature_weights.unsqueeze(0).unsqueeze(0)  # (1, 1, F)
        
        # Project to d_model
        x = self.input_proj(x_selected)  # (B, L, d_model)
        
        # Scale embeddings by sqrt(d_model) - Transformer best practice
        x = x * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoder (pre-norm)
        h = self.transformer(x)  # (B, L, d_model)
        
        # Pooling: use last token
        h_last = h[:, -1]  # (B, d_model)
        
        # Final normalization before classifier
        h_last = self.final_norm(h_last)
        
        # ULTRA-ENHANCED classification with STRONG anti-collapse mechanisms
        logits = self.classifier(h_last)
        
        # Apply adaptive class bias for better balance
        logits = logits + self.class_bias.unsqueeze(0)
        
        # FORCE minimum diversity - this is the key fix!
        logits = self.enforce_minimum_diversity(logits)
        
        # Temperature scaling for better calibration
        logits = logits / (self.temperature.clamp(min=0.5, max=2.0) + 1e-8)  # Clamp temperature
        
        # Additional anti-collapse mechanisms during training
        if self.training:
            # Stronger random noise to prevent exact collapse
            logits = logits + torch.randn_like(logits) * 0.02
            
            # Adaptive boosting for underrepresented classes
            probs = F.softmax(logits, dim=-1)
            batch_class_counts = torch.sum(torch.argmax(probs, dim=-1).unsqueeze(1) == torch.arange(self.num_classes).to(logits.device), dim=0).float()
            
            # Boost classes that are predicted too rarely in this batch
            for class_idx in range(self.num_classes):
                if batch_class_counts[class_idx] < logits.size(0) * 0.1:  # Less than 10% of batch
                    logits[:, class_idx] += 0.5  # Boost this class
            
            # Final diversity enforcement
            final_probs = F.softmax(logits, dim=-1)
            final_entropy = -torch.sum(final_probs * torch.log(final_probs + 1e-8), dim=-1)
            
            # If STILL low entropy, apply emergency boost
            emergency_mask = final_entropy < 0.8
            if emergency_mask.any():
                # Find the least predicted class and boost it
                class_probs = torch.mean(final_probs[emergency_mask], dim=0)
                min_class = torch.argmin(class_probs)
                logits[emergency_mask, min_class] += 1.0  # Emergency boost
        
        # Ensure proper shape for CE
        assert logits.dim() == 2, f"CE logits should be 2D, got {logits.dim()}D"
        assert logits.size(1) == 3, f"CE logits should have 3 classes, got {logits.size(1)}"
        
        # Update class statistics and compute balance loss
        self.update_class_statistics(logits)
        balance_loss = self.get_class_balance_loss(logits)
        
        return {
            'logits': logits,
            'h_seq': h_last.unsqueeze(1),  # For compatibility
            'h_last': h_last,
            'selection_weights': feature_weights,  # Feature importance
            'balance_loss': balance_loss,  # For additional regularization
            'temperature': self.temperature.item(),  # For monitoring
            'class_bias': self.class_bias.detach()  # For monitoring
        }