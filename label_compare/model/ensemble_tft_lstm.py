#!/usr/bin/env python3
"""
Ensemble Model combining TFT and LSTM for improved performance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .lstm import LSTMClassifier
from .transformers.tft_stable import StableTFTModel

class EnsembleTFTLSTM(nn.Module):
    """
    Ensemble model combining TFT and LSTM with learnable weights
    """
    
    def __init__(self, input_dim, num_classes=3, 
                 lstm_hidden=128, lstm_layers=2, lstm_dropout=0.2,
                 tft_d_model=128, tft_n_heads=8, tft_n_layers=3, tft_dropout=0.1,
                 ensemble_method='weighted', fusion_hidden=64):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.ensemble_method = ensemble_method
        
        # LSTM Model
        self.lstm_model = LSTMClassifier(
            n_features=input_dim,
            hidden=lstm_hidden,
            num_layers=lstm_layers,
            dropout=lstm_dropout,
            n_classes=num_classes
        )
        
        # TFT Model
        self.tft_model = StableTFTModel(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=tft_d_model,
            n_heads=tft_n_heads,
            n_layers=tft_n_layers,
            dropout=tft_dropout,
            seq_len=60  # Fixed sequence length
        )
        
        if ensemble_method == 'weighted':
            # Learnable ensemble weights
            self.ensemble_weights = nn.Parameter(torch.tensor([0.7, 0.3]))  # Start with LSTM bias
            
        elif ensemble_method == 'fusion':
            # Neural fusion layer
            self.fusion_layer = nn.Sequential(
                nn.Linear(num_classes * 2, fusion_hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(fusion_hidden, fusion_hidden // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(fusion_hidden // 2, num_classes)
            )
            
        elif ensemble_method == 'stacking':
            # Meta-learner for stacking
            self.meta_features = fusion_hidden
            self.meta_learner = nn.Sequential(
                nn.Linear(num_classes * 2 + self.meta_features, fusion_hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(fusion_hidden, num_classes)
            )
            
            # Feature extractor for meta-features
            self.feature_extractor = nn.Sequential(
                nn.Linear(input_dim, fusion_hidden),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(fusion_hidden, self.meta_features)
            )
        
        # Calibration parameters
        self.temperature = nn.Parameter(torch.ones(1))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with Xavier initialization."""
        if isinstance(module, nn.Linear):
            if hasattr(module, 'out_features') and module.out_features == self.num_classes:
                nn.init.xavier_uniform_(module.weight, gain=0.1)
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
    
    def init_classifier_with_priors(self, y_train):
        """Initialize ensemble with class priors."""
        if y_train is not None:
            # Initialize individual models
            self.lstm_model.init_classifier_with_priors(y_train)
            self.tft_model.init_classifier_with_priors(y_train)
            
            # Initialize ensemble bias
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.class_bias.data = log_priors
    
    def forward(self, x):
        batch_size, seq_len, n_features = x.shape
        
        # Get predictions from both models
        lstm_output = self.lstm_model(x)
        tft_output = self.tft_model(x)
        
        # Extract logits (handle different output formats)
        if isinstance(lstm_output, dict):
            lstm_logits = lstm_output['logits']
        else:
            lstm_logits = lstm_output
            
        if isinstance(tft_output, dict):
            tft_logits = tft_output['logits']
        else:
            tft_logits = tft_output
        
        # Ensemble combination
        if self.ensemble_method == 'weighted':
            # Weighted average with learnable weights
            weights = F.softmax(self.ensemble_weights, dim=0)
            ensemble_logits = weights[0] * lstm_logits + weights[1] * tft_logits
            
        elif self.ensemble_method == 'fusion':
            # Neural fusion
            combined_logits = torch.cat([lstm_logits, tft_logits], dim=-1)
            ensemble_logits = self.fusion_layer(combined_logits)
            
        elif self.ensemble_method == 'stacking':
            # Stacking with meta-learner
            # Extract meta-features from input
            meta_features = self.feature_extractor(x.mean(dim=1))  # Use mean pooled features
            
            # Combine predictions and meta-features
            combined_input = torch.cat([lstm_logits, tft_logits, meta_features], dim=-1)
            ensemble_logits = self.meta_learner(combined_input)
            
        else:  # simple average
            ensemble_logits = (lstm_logits + tft_logits) / 2
        
        # Apply calibration
        ensemble_logits = ensemble_logits + self.class_bias
        ensemble_logits = ensemble_logits / torch.clamp(self.temperature, min=0.1, max=5.0)
        
        # Compute ensemble confidence
        lstm_probs = F.softmax(lstm_logits, dim=-1)
        tft_probs = F.softmax(tft_logits, dim=-1)
        ensemble_probs = F.softmax(ensemble_logits, dim=-1)
        
        # Diversity loss (encourage different predictions)
        diversity_loss = F.mse_loss(lstm_probs, tft_probs)
        
        # Balance loss
        balance_loss = self._compute_balance_loss(ensemble_probs)
        
        return {
            'logits': ensemble_logits,
            'lstm_logits': lstm_logits,
            'tft_logits': tft_logits,
            'diversity_loss': diversity_loss,
            'balance_loss': balance_loss,
            'ensemble_weights': getattr(self, 'ensemble_weights', None),
            'temperature': self.temperature.item(),
            'class_bias': self.class_bias.detach(),
            'lstm_confidence': lstm_probs.max(dim=-1)[0].mean().item(),
            'tft_confidence': tft_probs.max(dim=-1)[0].mean().item(),
            'ensemble_confidence': ensemble_probs.max(dim=-1)[0].mean().item()
        }
    
    def _compute_balance_loss(self, probs):
        """Compute balance loss to encourage diverse predictions."""
        mean_probs = probs.mean(dim=0)
        uniform_target = torch.ones_like(mean_probs) / len(mean_probs)
        balance_loss = F.kl_div(
            F.log_softmax(mean_probs, dim=0),
            uniform_target,
            reduction="batchmean"
        )
        return balance_loss
    
    def get_representation(self, x):
        """Get combined representations from both models."""
        lstm_repr = self.lstm_model.get_representation(x)
        
        # Handle TFT representation (may not have this method)
        try:
            tft_repr = self.tft_model.get_representation(x)
        except AttributeError:
            # Fallback: use mean of last hidden states
            tft_output = self.tft_model(x)
            if isinstance(tft_output, dict) and 'h_last' in tft_output:
                tft_repr = tft_output['h_last']
            else:
                tft_repr = torch.zeros_like(lstm_repr)
        
        # Combine representations
        combined_repr = torch.cat([lstm_repr, tft_repr], dim=-1)
        return combined_repr
    
    def get_model_contributions(self, x):
        """Analyze individual model contributions."""
        with torch.no_grad():
            lstm_output = self.lstm_model(x)
            tft_output = self.tft_model(x)
            
            lstm_logits = lstm_output['logits'] if isinstance(lstm_output, dict) else lstm_output
            tft_logits = tft_output['logits'] if isinstance(tft_output, dict) else tft_output
            
            lstm_probs = F.softmax(lstm_logits, dim=-1)
            tft_probs = F.softmax(tft_logits, dim=-1)
            
            # Prediction agreement
            lstm_pred = lstm_probs.argmax(dim=-1)
            tft_pred = tft_probs.argmax(dim=-1)
            agreement = (lstm_pred == tft_pred).float().mean().item()
            
            return {
                'agreement': agreement,
                'lstm_confidence': lstm_probs.max(dim=-1)[0].mean().item(),
                'tft_confidence': tft_probs.max(dim=-1)[0].mean().item(),
                'lstm_entropy': -(lstm_probs * torch.log(lstm_probs + 1e-8)).sum(dim=-1).mean().item(),
                'tft_entropy': -(tft_probs * torch.log(tft_probs + 1e-8)).sum(dim=-1).mean().item()
            }

class AdaptiveEnsemble(EnsembleTFTLSTM):
    """
    Adaptive ensemble that adjusts weights based on individual model performance
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Performance tracking
        self.lstm_performance = nn.Parameter(torch.tensor(0.6), requires_grad=False)  # Start with LSTM bias
        self.tft_performance = nn.Parameter(torch.tensor(0.4), requires_grad=False)
        self.performance_momentum = 0.9
        
    def update_performance(self, lstm_acc, tft_acc):
        """Update performance tracking (call this during training)."""
        with torch.no_grad():
            self.lstm_performance.data = (
                self.performance_momentum * self.lstm_performance.data + 
                (1 - self.performance_momentum) * lstm_acc
            )
            self.tft_performance.data = (
                self.performance_momentum * self.tft_performance.data + 
                (1 - self.performance_momentum) * tft_acc
            )
    
    def forward(self, x):
        # Get base ensemble output
        output = super().forward(x)
        
        # Adaptive weighting based on recent performance
        total_perf = self.lstm_performance + self.tft_performance
        if total_perf > 0:
            adaptive_lstm_weight = self.lstm_performance / total_perf
            adaptive_tft_weight = self.tft_performance / total_perf
            
            # Re-weight the logits
            adaptive_logits = (
                adaptive_lstm_weight * output['lstm_logits'] + 
                adaptive_tft_weight * output['tft_logits']
            )
            
            # Apply calibration
            adaptive_logits = adaptive_logits + self.class_bias
            adaptive_logits = adaptive_logits / torch.clamp(self.temperature, min=0.1, max=5.0)
            
            output['logits'] = adaptive_logits
            output['adaptive_weights'] = (adaptive_lstm_weight.item(), adaptive_tft_weight.item())
        
        return output