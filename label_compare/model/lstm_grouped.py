import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Feature group definitions for your 89 features (simplified to 4 groups)
FEATURE_GROUPS = {
    "price_group": {
        "indices": [1, 2, 3, 4, 5],  # EURUSD OHLCV
        "size": 5,
        "description": "Core price action",
        "processing_type": "temporal"
    },
    "fundamental_group": {
        "indices": list(range(6, 32)),  # Market + Rates + Economic fundamentals (6-31)
        "size": 26,
        "description": "Market environment, rates, and economic fundamentals",
        "processing_type": "regime"
    },
    "technical_group": {
        "indices": list(range(32, 74)),  # Technical indicators + Patterns (32-73)
        "size": 42,
        "description": "Technical indicators and patterns",
        "processing_type": "momentum"
    },
    "sentiment_group": {
        "indices": list(range(74, 89)),  # News sentiment (74-88)
        "size": 15,
        "description": "News sentiment indicators",
        "processing_type": "sentiment"
    }
}

class FeatureGroupProcessor(nn.Module):
    """Process each feature group with specialized LSTM layers."""
    
    def __init__(self, group_size, hidden_size, processing_type="standard", dropout=0.2):
        super().__init__()
        self.group_size = group_size
        self.hidden_size = hidden_size
        self.processing_type = processing_type
        
        # Group-specific input projection
        self.input_proj = nn.Linear(group_size, hidden_size // 4)
        
        # Specialized LSTM based on processing type
        if processing_type == "temporal":
            # Price data: focus on temporal patterns
            self.lstm = nn.LSTM(
                hidden_size // 4, 
                hidden_size // 4, 
                num_layers=2,
                dropout=dropout * 0.5,
                batch_first=True
            )
        elif processing_type == "correlation":
            # Market data: focus on cross-correlations
            self.lstm = nn.LSTM(
                hidden_size // 4, 
                hidden_size // 4, 
                num_layers=1,
                dropout=dropout * 0.3,
                batch_first=True
            )
        elif processing_type == "momentum":
            # Technical indicators: focus on momentum
            self.lstm = nn.LSTM(
                hidden_size // 4, 
                hidden_size // 4, 
                num_layers=2,
                dropout=dropout * 0.4,
                batch_first=True
            )
        else:
            # Standard processing
            self.lstm = nn.LSTM(
                hidden_size // 4, 
                hidden_size // 4, 
                num_layers=1,
                dropout=dropout * 0.5,
                batch_first=True
            )
        
        # Group-specific attention
        self.attention = nn.Sequential(
            nn.Linear(hidden_size // 4, hidden_size // 8),
            nn.Tanh(),
            nn.Linear(hidden_size // 8, 1),
            nn.Softmax(dim=1)
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size // 4, hidden_size // 4)
        self.dropout = nn.Dropout(dropout * 0.5)
        
    def forward(self, x_group):
        # x_group: (batch_size, seq_len, group_size)
        batch_size, seq_len, _ = x_group.shape
        
        # Project group features
        projected = self.input_proj(x_group)  # (B, seq_len, hidden//4)
        
        # LSTM processing
        lstm_out, (h_n, c_n) = self.lstm(projected)  # (B, seq_len, hidden//4)
        
        # Attention-weighted pooling
        attn_weights = self.attention(lstm_out)  # (B, seq_len, 1)
        attended = (lstm_out * attn_weights).sum(dim=1)  # (B, hidden//4)
        
        # Output projection with dropout
        output = self.output_proj(attended)  # (B, hidden//4)
        output = self.dropout(output)
        
        return output, attn_weights.squeeze(-1)  # (B, hidden//4), (B, seq_len)

class GroupedVariableSelection(nn.Module):
    """Variable selection with feature group awareness for LSTM."""
    
    def __init__(self, input_dim, hidden_size, feature_groups, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.feature_groups = feature_groups
        
        # Create processors for each feature group
        self.group_processors = nn.ModuleDict()
        total_output_dim = 0
        
        for group_name, group_info in feature_groups.items():
            processor = FeatureGroupProcessor(
                group_info["size"], 
                hidden_size, 
                group_info["processing_type"],
                dropout
            )
            self.group_processors[group_name] = processor
            total_output_dim += hidden_size // 4  # Each group outputs hidden//4
        
        # Final fusion layer to combine all groups
        # Debug: print dimensions (only once during initialization)
        # print(f"Total output dim from groups: {total_output_dim}")
        # print(f"Target hidden size: {hidden_size}")
        
        # Fix: Make sure we can actually project to target hidden size
        if total_output_dim != hidden_size:
            self.fusion_layer = nn.Sequential(
                nn.Linear(total_output_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        else:
            # If dimensions match, just use identity with normalization
            self.fusion_layer = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        
        # Global feature importance (for monitoring)
        self.global_importance = nn.Parameter(torch.ones(input_dim))
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        batch_size, seq_len, _ = x.shape
        
        group_outputs = []
        attention_weights = []
        feature_weights = []
        
        # Process each feature group
        for group_name, group_info in self.feature_groups.items():
            # Extract group features (convert to 0-based indexing)
            group_indices = [i-1 for i in group_info["indices"]]
            if max(group_indices) < x.size(-1):  # Safety check
                x_group = x[:, :, group_indices]  # (B, seq_len, group_size)
                
                # Process group
                group_output, group_attn = self.group_processors[group_name](x_group)
                group_outputs.append(group_output)
                attention_weights.append(group_attn)
                
                # Track feature importance for this group
                group_weights = F.softmax(self.global_importance[group_indices], dim=0)
                feature_weights.append(group_weights)
        
        if not group_outputs:
            # Fallback if no groups processed
            return x.mean(dim=1), torch.ones(batch_size, x.size(-1)), {}
            
        # Concatenate all group outputs
        combined_output = torch.cat(group_outputs, dim=-1)  # (B, total_output_dim)
        
        # Fusion layer
        fused_output = self.fusion_layer(combined_output)  # (B, hidden_size)
        
        # Combine feature weights for monitoring
        if feature_weights:
            all_weights = torch.cat(feature_weights, dim=0)  # (total_processed_features,)
            # Pad to match input_dim if needed
            if all_weights.size(0) < self.input_dim:
                padding = torch.ones(self.input_dim - all_weights.size(0))
                all_weights = torch.cat([all_weights, padding], dim=0)
        else:
            all_weights = torch.ones(self.input_dim)
        
        # Group attention info
        group_attention_info = {
            group_name: attn.mean().item() 
            for group_name, attn in zip(self.feature_groups.keys(), attention_weights)
        }
        
        return fused_output, all_weights.unsqueeze(0).expand(batch_size, -1), group_attention_info

class GroupedLSTMModel(nn.Module):
    """Feature-Group-Aware LSTM Model for enhanced performance."""
    
    def __init__(self, input_dim, num_classes=3, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Feature-group-aware variable selection
        self.variable_selection = GroupedVariableSelection(
            input_dim, hidden_size, FEATURE_GROUPS, dropout
        )
        
        # Main LSTM layers
        self.lstm = nn.LSTM(
            hidden_size, 
            hidden_size, 
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Enhanced pooling mechanism
        self.temporal_attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 2, 1),
            nn.Softmax(dim=1)
        )
        
        # Feature enhancement
        self.feature_enhancer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # last + attention pooled
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.25)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 2, num_classes)
        )
        
        # Calibration parameters
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = nn.Parameter(torch.ones(1))
        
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
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifier with class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.class_bias.data = log_priors
                # Also initialize the last layer bias
                self.classifier[-1].bias.data = log_priors
    
    def forward(self, x):
        batch_size, seq_len, n_features = x.shape
        
        # Feature-group-aware variable selection
        x_processed, feature_weights, group_attention_info = self.variable_selection(x)
        
        # Expand processed features to sequence
        x_seq = x_processed.unsqueeze(1).expand(-1, seq_len, -1)  # (B, seq_len, hidden_size)
        
        # LSTM processing
        lstm_out, (h_n, c_n) = self.lstm(x_seq)  # (B, seq_len, hidden_size)
        
        # Enhanced pooling
        # 1. Last timestep
        last_hidden = lstm_out[:, -1, :]  # (B, hidden_size)
        
        # 2. Attention-weighted pooling
        attn_weights = self.temporal_attention(lstm_out)  # (B, seq_len, 1)
        attn_pooled = (lstm_out * attn_weights).sum(dim=1)  # (B, hidden_size)
        
        # Combine pooling strategies
        combined_features = torch.cat([last_hidden, attn_pooled], dim=-1)
        
        # Feature enhancement
        enhanced_features = self.feature_enhancer(combined_features)
        
        # Classification with calibration
        logits = self.classifier(enhanced_features)
        logits = logits + self.class_bias
        logits = logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Balance loss
        balance_loss = self._compute_balance_loss(feature_weights)
        
        return {
            "logits": logits,
            "h_seq": enhanced_features.unsqueeze(1),
            "h_last": enhanced_features,
            "selection_weights": feature_weights,
            "balance_loss": balance_loss,
            "temperature": self.temperature.item(),
            "class_bias": self.class_bias.detach(),
            "group_attention_info": group_attention_info
        }
    
    def _compute_balance_loss(self, feature_weights):
        """Compute balance loss to encourage diverse feature usage."""
        mean_weights = feature_weights.mean(dim=0)
        uniform_target = torch.ones_like(mean_weights) / len(mean_weights)
        balance_loss = F.kl_div(
            F.log_softmax(mean_weights, dim=0), 
            uniform_target, 
            reduction="batchmean"
        )
        return balance_loss
    
    def get_representation(self, x):
        """Get learned representations."""
        batch_size, seq_len, n_features = x.shape
        
        # Variable selection
        x_processed, _, _ = self.variable_selection(x)
        
        # Expand and process through LSTM
        x_seq = x_processed.unsqueeze(1).expand(-1, seq_len, -1)
        lstm_out, _ = self.lstm(x_seq)
        
        # Return mean pooled representation
        return lstm_out.mean(dim=1)