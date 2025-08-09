import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from .base import PositionalEncoding, ClassifierHead

class MultiHeadAttention(nn.Module):
    """Enhanced multi-head attention with improved stability."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
        # Initialize with smaller weights for stability
        self._init_weights()
    
    def _init_weights(self):
        for module in [self.w_q, self.w_k, self.w_v, self.w_o]:
            nn.init.xavier_uniform_(module.weight, gain=0.5)
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, query, key, value, mask=None):
        batch_size, seq_len = query.size(0), query.size(1)
        
        # Linear transformations
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        output = self.w_o(context)
        return output, attn_weights

class GatedResidualNetwork(nn.Module):
    """Gated Residual Network for enhanced feature processing."""
    
    def __init__(self, input_dim, hidden_dim=None, output_dim=None, dropout=0.1):
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = input_dim
        if output_dim is None:
            output_dim = input_dim
            
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(hidden_dim, output_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # Skip connection
        if input_dim != output_dim:
            self.skip_connection = nn.Linear(input_dim, output_dim)
        else:
            self.skip_connection = nn.Identity()
    
    def forward(self, x):
        # Main path
        h = F.elu(self.fc1(x))
        h = self.dropout(h)
        
        # Gate and output
        gate = torch.sigmoid(self.gate(h))
        output = gate * self.fc2(h)
        
        # Skip connection and layer norm
        skip = self.skip_connection(x)
        return self.layer_norm(output + skip)

class VariableSelectionNetwork(nn.Module):
    """Enhanced Variable Selection Network with attention mechanism."""
    
    def __init__(self, input_dim, hidden_dim, dropout=0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Feature-wise transformations
        self.feature_grns = nn.ModuleList([
            GatedResidualNetwork(1, hidden_dim // 4, hidden_dim // 4, dropout)
            for _ in range(input_dim)
        ])
        
        # Context vector for attention
        self.context_grn = GatedResidualNetwork(input_dim, hidden_dim, hidden_dim, dropout)
        
        # Attention weights
        self.attention = nn.Linear(hidden_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)
        
        # Output transformation
        self.output_grn = GatedResidualNetwork(input_dim, hidden_dim, hidden_dim, dropout)
    
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        
        # Feature-wise processing
        feature_outputs = []
        for i, grn in enumerate(self.feature_grns):
            feature_input = x[:, :, i:i+1]  # (batch_size, seq_len, 1)
            feature_output = grn(feature_input)  # (batch_size, seq_len, hidden_dim//4)
            feature_outputs.append(feature_output)
        
        # Combine features
        combined_features = torch.cat(feature_outputs, dim=-1)  # (batch_size, seq_len, hidden_dim)
        
        # Context for attention
        context = self.context_grn(x)  # (batch_size, seq_len, hidden_dim)
        
        # Compute attention weights
        attention_input = context.mean(dim=1)  # (batch_size, hidden_dim)
        attention_weights = self.softmax(self.attention(attention_input))  # (batch_size, input_dim)
        
        # Apply attention to original features
        weighted_features = x * attention_weights.unsqueeze(1)  # (batch_size, seq_len, input_dim)
        
        # Final transformation
        output = self.output_grn(weighted_features)  # (batch_size, seq_len, hidden_dim)
        
        return output, attention_weights

class TemporalFusionLayer(nn.Module):
    """Enhanced Temporal Fusion Layer with multi-scale attention."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        
        # Multi-head attention
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        
        # Temporal convolutions for different time scales
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3)
        
        # Fusion gate
        self.fusion_gate = nn.Linear(d_model * 4, d_model)
        
        # Residual connections and normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, mask=None):
        # Self-attention
        attn_output, attn_weights = self.self_attention(x, x, x, mask)
        x = self.norm1(x + attn_output)
        
        # Multi-scale temporal convolutions
        x_conv = x.transpose(1, 2)  # (batch, d_model, seq_len)
        conv1_out = F.gelu(self.conv1(x_conv))
        conv2_out = F.gelu(self.conv2(x_conv))
        conv3_out = F.gelu(self.conv3(x_conv))
        
        # Concatenate all representations
        all_conv = torch.cat([x_conv, conv1_out, conv2_out, conv3_out], dim=1)
        all_conv = all_conv.transpose(1, 2)  # Back to (batch, seq_len, d_model*4)
        
        # Fusion gate
        fused = torch.sigmoid(self.fusion_gate(all_conv)) * x
        
        # Feed-forward
        ffn_output = self.ffn(fused)
        output = self.norm2(fused + ffn_output)
        
        return output, attn_weights

class EnhancedTFTModel(nn.Module):
    """Significantly Enhanced TFT Model with Advanced Architecture."""
    
    def __init__(self, input_dim, num_classes, d_model=256, n_heads=8, 
                 n_layers=4, dropout=0.15, seq_len=60, **kwargs):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.seq_len = seq_len
        
        # Enhanced Variable Selection Network
        self.variable_selection = VariableSelectionNetwork(
            input_dim, d_model, dropout
        )
        
        # Positional encoding with learned components
        self.pos_encoding = PositionalEncoding(d_model, max_len=max(seq_len, 1000))
        self.learned_pos = nn.Parameter(torch.randn(seq_len, d_model) * 0.02)
        
        # Enhanced Temporal Fusion Layers
        self.temporal_layers = nn.ModuleList([
            TemporalFusionLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Multi-scale pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.attention_pool = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        
        # Enhanced classifier with multiple paths
        self.classifier_main = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),  # 3x for multi-pooling
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            nn.Linear(d_model, num_classes)
        )
        
        # Auxiliary classifier for regularization
        self.classifier_aux = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Advanced anti-collapse mechanisms
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        self.diversity_weight = nn.Parameter(torch.tensor(1.0))
        
        # Adaptive class balancing
        self.register_buffer('class_ema', torch.ones(num_classes) / num_classes)
        self.ema_decay = 0.99
        
        # Feature importance tracking
        self.register_buffer('feature_importance', torch.ones(input_dim))
        
        self._init_weights()
    
    def _init_weights(self):
        """Enhanced weight initialization."""
        def init_module(m):
            if isinstance(m, nn.Linear):
                # Use different initialization based on layer type
                if m.out_features == self.num_classes:  # Final classifier layers
                    nn.init.xavier_uniform_(m.weight, gain=0.1)
                else:
                    nn.init.xavier_uniform_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        self.apply(init_module)
    
    def init_classifier_with_priors(self, y_train: np.ndarray):
        """Enhanced initialization with class priors."""
        priors = np.bincount(y_train, minlength=self.num_classes) + 1e-6
        priors = priors / priors.sum()
        
        with torch.no_grad():
            # Initialize both main and auxiliary classifiers
            for classifier in [self.classifier_main, self.classifier_aux]:
                final_layer = classifier[-1]
                if isinstance(final_layer, nn.Linear):
                    final_layer.bias.copy_(torch.log(torch.tensor(priors, dtype=torch.float32)))
            
            # Enhanced class bias initialization
            inv_priors = 1.0 / (priors + 1e-6)
            inv_priors = inv_priors / inv_priors.sum() * len(priors)
            self.class_bias.copy_(torch.log(torch.tensor(inv_priors, dtype=torch.float32)) * 0.05)
            
            # Initialize EMA with true priors
            self.class_ema.copy_(torch.tensor(priors, dtype=torch.float32))
        
        print(f"Enhanced TFT initialized with log-priors: {np.log(priors)}")
        print(f"Enhanced class bias: {self.class_bias.data}")
    
    def update_class_ema(self, predictions):
        """Update exponential moving average of class predictions."""
        if self.training and predictions is not None:
            with torch.no_grad():
                batch_probs = F.softmax(predictions, dim=-1).mean(dim=0)
                self.class_ema = self.ema_decay * self.class_ema + (1 - self.ema_decay) * batch_probs
    
    def get_adaptive_class_weights(self):
        """Compute adaptive class weights based on recent predictions."""
        with torch.no_grad():
            # Inverse frequency weighting
            weights = 1.0 / (self.class_ema + 1e-6)
            weights = weights / weights.sum() * len(weights)
            return weights
    
    def enhanced_diversity_loss(self, logits):
        """Comprehensive diversity and balance loss."""
        if not self.training:
            return torch.tensor(0.0, device=logits.device)
        
        probs = F.softmax(logits, dim=-1)
        batch_probs = probs.mean(dim=0)
        
        losses = []
        
        # 1. Entropy maximization (encourage diversity)
        entropy = -torch.sum(batch_probs * torch.log(batch_probs + 1e-8))
        max_entropy = math.log(self.num_classes)
        entropy_loss = (max_entropy - entropy) * 0.1
        losses.append(entropy_loss)
        
        # 2. Uniform distribution loss
        uniform_target = torch.ones_like(batch_probs) / self.num_classes
        uniform_loss = F.mse_loss(batch_probs, uniform_target) * 0.5
        losses.append(uniform_loss)
        
        # 3. Minimum prediction constraint
        min_prob_loss = torch.sum(F.relu(0.05 - batch_probs)) * 2.0
        losses.append(min_prob_loss)
        
        # 4. Variance penalty (encourage consistent predictions per class)
        class_variances = torch.var(probs, dim=0)
        variance_loss = torch.sum(class_variances) * 0.01
        losses.append(variance_loss)
        
        return sum(losses) * self.diversity_weight
    
    def forward(self, x, mask=None):
        """Enhanced forward pass with multiple improvements."""
        batch_size, seq_len, _ = x.shape
        
        # Enhanced Variable Selection
        h, feature_weights = self.variable_selection(x)  # (B, L, d_model)
        
        # Update feature importance tracking
        if self.training:
            with torch.no_grad():
                self.feature_importance = 0.99 * self.feature_importance + 0.01 * feature_weights.mean(dim=0)
        
        # Enhanced positional encoding (learned + sinusoidal)
        pos_enc = self.pos_encoding(h)
        learned_pos = self.learned_pos[:seq_len].unsqueeze(0).expand(batch_size, -1, -1)
        h = pos_enc + learned_pos * 0.1
        
        # Temporal Fusion Layers with residual connections
        attention_weights = []
        for layer in self.temporal_layers:
            h_new, attn_weights = layer(h, mask)
            h = h + h_new  # Residual connection
            attention_weights.append(attn_weights)
        
        # Multi-scale pooling
        # 1. Global average pooling
        h_avg = self.global_pool(h.transpose(1, 2)).squeeze(-1)  # (B, d_model)
        
        # 2. Global max pooling
        h_max = self.max_pool(h.transpose(1, 2)).squeeze(-1)  # (B, d_model)
        
        # 3. Attention pooling (query is average of sequence)
        query = h.mean(dim=1, keepdim=True)  # (B, 1, d_model)
        h_attn, _ = self.attention_pool(query, h, h)  # (B, 1, d_model)
        h_attn = h_attn.squeeze(1)  # (B, d_model)
        
        # Combine all pooling methods
        h_combined = torch.cat([h_avg, h_max, h_attn], dim=-1)  # (B, d_model*3)
        
        # Main classifier
        main_logits = self.classifier_main(h_combined)
        
        # Auxiliary classifier (for regularization)
        aux_logits = self.classifier_aux(h_avg)
        
        # Combine logits with learnable weight
        alpha = torch.sigmoid(self.diversity_weight)
        logits = alpha * main_logits + (1 - alpha) * aux_logits
        
        # Apply class bias and adaptive weighting
        adaptive_weights = self.get_adaptive_class_weights()
        logits = logits + self.class_bias * adaptive_weights
        
        # Temperature scaling
        logits = logits / self.temperature.clamp(min=0.5, max=2.0)
        
        # Advanced anti-collapse during training
        if self.training:
            # Adaptive noise based on prediction confidence
            probs = F.softmax(logits, dim=-1)
            confidence = torch.max(probs, dim=-1)[0]
            noise_scale = 0.02 * (1 - confidence).unsqueeze(-1)
            logits = logits + torch.randn_like(logits) * noise_scale
            
            # Emergency diversity boost
            batch_probs = probs.mean(dim=0)
            min_prob_threshold = 0.05
            for class_idx in range(self.num_classes):
                if batch_probs[class_idx] < min_prob_threshold:
                    # Boost underrepresented class
                    boost_mask = torch.rand(batch_size, device=logits.device) < 0.2
                    logits[boost_mask, class_idx] += 1.0
        
        # Update class EMA
        self.update_class_ema(logits)
        
        # Compute diversity loss
        diversity_loss = self.enhanced_diversity_loss(logits)
        
        return {
            'logits': logits,
            'main_logits': main_logits,
            'aux_logits': aux_logits,
            'h_seq': h,
            'h_combined': h_combined,
            'feature_weights': feature_weights,
            'attention_weights': attention_weights,
            'diversity_loss': diversity_loss,
            'class_ema': self.class_ema.clone(),
            'feature_importance': self.feature_importance.clone(),
            'temperature': self.temperature.item(),
            'adaptive_weights': adaptive_weights
        }

# Alias for backward compatibility
TFTEnhancedModel = EnhancedTFTModel