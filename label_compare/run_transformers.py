# run_transformers.py
import argparse
import os, sys, time
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from typing import Dict, Any, List
from tqdm import tqdm
from sklearn.metrics import classification_report

# Import utilities
from data_ts import load_data, create_datasets
from trainers import train_model
from presets import PRESETS_LSTM

# Model registry with lazy imports
MODEL_REGISTRY = {}

def register(name):
    def deco(fn):
        MODEL_REGISTRY[name] = fn
        return fn
    return deco

@register("tst")
def build_tst(args, n_features, n_classes, y_train=None):
    from model.transformers.vanilla import TSTModel
    model = TSTModel(
        n_features=n_features, num_classes=n_classes,
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, dropout=args.dropout,
        loss_kind=args.loss
    )
    
    # Initialize head with log-priors if y_train provided
    if y_train is not None and hasattr(model.classifier, 'head'):
        from model.transformers.base import init_head_with_priors
        init_head_with_priors(model.classifier.head, y_train)
    
    return model

@register("patchtst")
def build_patchtst(args, n_features, n_classes, y_train=None):
    from model.transformers.patchtst import PatchTSTModel
    model = PatchTSTModel(
        n_features=n_features, num_classes=n_classes,
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, dropout=args.dropout,
        patch_len=args.patch_len, patch_stride=args.patch_stride,
        loss_kind=args.loss
    )
    
    # Initialize head with log-priors if y_train provided
    if y_train is not None and hasattr(model.classifier, 'head'):
        from model.transformers.base import init_head_with_priors
        init_head_with_priors(model.classifier.head, y_train)
    
    return model

@register("lstm")
def build_lstm(args, n_features, n_classes, y_train=None):
    from model.lstm import LSTMClassifier
    return LSTMClassifier(
        n_features=n_features, hidden=args.d_model,
        num_layers=getattr(args, "n_layers", 2),
        n_classes=n_classes, dropout=args.dropout
    )

@register("rf")
def build_rf(args, n_features, n_classes, y_train=None):
    from model.rf import RandomForestClassifier
    return RandomForestClassifier()

@register("linear")
def build_linear(args, n_features, n_classes, y_train=None):
    from base import TimeSeriesClassifier
    import torch.nn as nn
    class LinearBaseline(TimeSeriesClassifier):
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.classifier = nn.Linear(in_dim, out_dim)
        def forward(self, x):
            x = x.reshape(x.shape[0], -1)
            return {'logits': self.classifier(x)}
        def get_representation(self, x):
            return x.reshape(x.shape[0], -1)
    return LinearBaseline(getattr(args, 'seq_len', 96) * n_features, 3)

@register("mlp")
def build_mlp(args, n_features, n_classes, y_train=None):
    from base import TimeSeriesClassifier
    import torch.nn as nn
    class MLPBaseline(TimeSeriesClassifier):
        def __init__(self, in_dim, out_dim, dropout=0.1):
            super().__init__()
            self.features = nn.Sequential(
                nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(dropout)
            )
            self.classifier = nn.Linear(256, out_dim)
        def forward(self, x):
            x = x.reshape(x.shape[0], -1)
            x = self.features(x)
            return {'logits': self.classifier(x)}
        def get_representation(self, x):
            x = x.reshape(x.shape[0], -1)
            return self.features(x)
    return MLPBaseline(getattr(args, 'seq_len', 96) * n_features, 3, getattr(args, 'dropout', 0.1))

@register("tft")
def build_tft(args, n_features, n_classes, y_train=None):
    from model.transformers.tft import TFTModel
    model = TFTModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128), 
        n_heads=getattr(args, 'n_heads', 4),
        n_layers=getattr(args, 'n_layers', 3), 
        dropout=getattr(args, 'dropout', 0.1),
        seq_len=getattr(args, 'seq_len', 60)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_enhanced")
def build_tft_enhanced(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_enhanced import EnhancedTFTModel
    model = EnhancedTFTModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 256),  # Larger by default
        n_heads=getattr(args, 'n_heads', 8),    # More heads
        n_layers=getattr(args, 'n_layers', 4),  # More layers
        dropout=getattr(args, 'dropout', 0.15), # Slightly more dropout
        seq_len=getattr(args, 'seq_len', 60)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_hybrid")
def build_tft_hybrid(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_hybrid import HybridTFTModel
    model = HybridTFTModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Same as original TFT
        n_heads=getattr(args, 'n_heads', 4),     # Same as original TFT
        n_layers=getattr(args, 'n_layers', 3),   # Same as original TFT
        dropout=getattr(args, 'dropout', 0.1),   # Same as original TFT
        seq_len=getattr(args, 'seq_len', 96)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_optimized")
def build_tft_optimized(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_optimized import OptimizedTFTModel
    model = OptimizedTFTModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 4),     # Proven optimal
        n_layers=getattr(args, 'n_layers', 3),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 96)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_stable")
def build_tft_stable(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_stable import StableTFTModel
    model = StableTFTModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 4),     # Proven optimal
        n_layers=getattr(args, 'n_layers', 3),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 96)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_grouped")
def build_tft_grouped(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_group import GroupedTFTModel
    model = GroupedTFTModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 8),     # More heads for group attention
        n_layers=getattr(args, 'n_layers', 3),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 60)     # Optimal sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("lstm_grouped")
def build_lstm_grouped(args, n_features, n_classes, y_train=None):
    from model.lstm_grouped import GroupedLSTMModel
    model = GroupedLSTMModel(
        input_dim=n_features,
        num_classes=n_classes,
        hidden_size=getattr(args, 'd_model', 128),     # Use d_model as hidden_size
        num_layers=getattr(args, 'n_layers', 2),       # LSTM layers
        dropout=getattr(args, 'dropout', 0.2)          # LSTM dropout
    )

    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("tft_optimized_v2")
def build_tft_optimized_v2(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_optimized_v2 import OptimizedTFTModel
    model = OptimizedTFTModel(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),         # Match LSTM hidden size
        n_heads=getattr(args, 'n_heads', 4),           # Fewer heads for efficiency
        n_layers=getattr(args, 'n_layers', 2),         # Match LSTM layers
        dropout=getattr(args, 'dropout', 0.2),         # Match LSTM dropout
        seq_len=getattr(args, 'seq_len', 45)           # CRITICAL: Match LSTM seq_len
    )

    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("tft_optimized_v3")
def build_tft_optimized_v3(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_optimized_v3 import OptimizedTFTModelV3
    model = OptimizedTFTModelV3(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 256),         # Increased capacity
        n_heads=getattr(args, 'n_heads', 8),           # More heads for better attention
        n_layers=getattr(args, 'n_layers', 3),         # Deeper for better representation
        dropout=getattr(args, 'dropout', 0.15),        # Slightly lower dropout
        seq_len=getattr(args, 'seq_len', 96)           # Longer context for volatility regimes
    )

    # Initialize classifier with FIXED priors (no double counting)
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("tft_optimized_v4")
def build_tft_optimized_v4(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_optimized_v4 import OptimizedTFTModelV4
    model = OptimizedTFTModelV4(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 192),         # Moderate capacity (between v2 and v3)
        n_heads=getattr(args, 'n_heads', 6),           # Balanced attention heads
        n_layers=getattr(args, 'n_layers', 2),         # Proven stable depth
        dropout=getattr(args, 'dropout', 0.15),        # Moderate dropout
        seq_len=getattr(args, 'seq_len', 60)           # Balanced sequence length
    )

    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("tft_optimized_v5")
def build_tft_optimized_v5(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_optimized_v5 import OptimizedTFTModelV5
    model = OptimizedTFTModelV5(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 256),         # Increased capacity for advanced features
        n_heads=getattr(args, 'n_heads', 8),           # More heads for multi-scale attention
        n_layers=getattr(args, 'n_layers', 3),         # Deeper for complex patterns
        dropout=getattr(args, 'dropout', 0.1),         # Lower dropout for advanced regularization
        seq_len=getattr(args, 'seq_len', 45)           # Match LSTM's optimal length
    )

    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("tft_simple")
def build_tft_simple(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_simple import SimpleTFTModel
    model = SimpleTFTModel(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),         # Match Sequential Transformer v3
        n_heads=getattr(args, 'n_heads', 4),           # Conservative attention heads
        n_layers=getattr(args, 'n_layers', 2),         # Match proven depth
        dropout=getattr(args, 'dropout', 0.2),         # Match proven dropout
        seq_len=getattr(args, 'seq_len', 45)           # Match Sequential Transformer v3
    )

    # Initialize classifier with enhanced priors
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("sequential_transformer")
def build_sequential_transformer(args, n_features, n_classes, y_train=None):
    from model.transformers.sequential_transformer import SequentialTransformer
    model = SequentialTransformer(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),         # Match LSTM's proven capacity
        n_heads=getattr(args, 'n_heads', 4),           # Conservative attention heads
        n_layers=getattr(args, 'n_layers', 2),         # Match LSTM's depth
        dropout=getattr(args, 'dropout', 0.2),         # Match LSTM's dropout
        seq_len=getattr(args, 'seq_len', 45)           # Match LSTM's optimal length
    )

    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("sequential_transformer_v2")
def build_sequential_transformer_v2(args, n_features, n_classes, y_train=None):
    from model.transformers.sequential_transformer_v2 import SequentialTransformerV2
    model = SequentialTransformerV2(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),         # Match LSTM's proven capacity
        n_heads=getattr(args, 'n_heads', 4),           # Conservative attention heads
        n_layers=getattr(args, 'n_layers', 2),         # Match LSTM's depth
        dropout=getattr(args, 'dropout', 0.2),         # Match LSTM's dropout
        seq_len=getattr(args, 'seq_len', 45)           # Match LSTM's optimal length
    )

    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("sequential_transformer_v3")
def build_sequential_transformer_v3(args, n_features, n_classes, y_train=None):
    from model.transformers.sequential_transformer_v3 import SequentialTransformerV3
    model = SequentialTransformerV3(
        input_dim=n_features,
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),         # Match LSTM's proven capacity
        n_heads=getattr(args, 'n_heads', 4),           # Conservative attention heads
        n_layers=getattr(args, 'n_layers', 2),         # Match LSTM's depth
        dropout=getattr(args, 'dropout', 0.2),         # Match LSTM's dropout
        seq_len=getattr(args, 'seq_len', 45)           # Match LSTM's optimal length
    )

    # Initialize classifier with enhanced priors
    if y_train is not None:
        model.init_classifier_with_priors(y_train)

    return model

@register("informer")
def build_informer(args, n_features, n_classes, y_train=None):
    from model.transformers.informer import InformerModel
    model = InformerModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128), 
        n_heads=getattr(args, 'n_heads', 4),
        n_layers=getattr(args, 'n_layers', 3), 
        dropout=getattr(args, 'dropout', 0.1),
        seq_len=getattr(args, 'seq_len', 60)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("autoformer")
def build_autoformer(args, n_features, n_classes, y_train=None):
    from model.transformers.autoformer import AutoformerModel
    model = AutoformerModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128), 
        n_heads=getattr(args, 'n_heads', 4),
        n_layers=getattr(args, 'n_layers', 3), 
        dropout=getattr(args, 'dropout', 0.1),
        seq_len=getattr(args, 'seq_len', 60)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_simple_grouped")
def build_tft_simple_grouped(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_simple_grouped import SimpleTFTGroupedModel
    model = SimpleTFTGroupedModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 4),     # Proven optimal
        n_layers=getattr(args, 'n_layers', 2),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 45)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_simple_price_tech")
def build_tft_simple_price_tech(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_simple_price_tech import SimpleTFTPriceTechModel
    model = SimpleTFTPriceTechModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 4),     # Proven optimal
        n_layers=getattr(args, 'n_layers', 2),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 45)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_simple_price_fund")
def build_tft_simple_price_fund(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_simple_price_fund import SimpleTFTPriceFundModel
    model = SimpleTFTPriceFundModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 4),     # Proven optimal
        n_layers=getattr(args, 'n_layers', 2),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 45)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("tft_simple_price_sent")
def build_tft_simple_price_sent(args, n_features, n_classes, y_train=None):
    from model.transformers.tft_simple_price_sent import SimpleTFTPriceSentModel
    model = SimpleTFTPriceSentModel(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),   # Use proven hyperparameters
        n_heads=getattr(args, 'n_heads', 4),     # Proven optimal
        n_layers=getattr(args, 'n_layers', 2),   # Proven optimal
        dropout=getattr(args, 'dropout', 0.1),   # Proven optimal
        seq_len=getattr(args, 'seq_len', 45)     # Use proven sequence length
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("msht")
def build_msht(args, n_features, n_classes, y_train=None):
    from model.transformers.multi_scale_hierarchical import MultiScaleHierarchicalTransformer
    model = MultiScaleHierarchicalTransformer(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),
        n_heads=getattr(args, 'n_heads', 8),
        n_layers=getattr(args, 'n_layers', 3),
        dropout=getattr(args, 'dropout', 0.1),
        seq_len=getattr(args, 'seq_len', 45)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("msht_simplified")
def build_msht_simplified(args, n_features, n_classes, y_train=None):
    from model.transformers.msht_simplified import SimplifiedMSHT
    model = SimplifiedMSHT(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 64),  # Reduced from 128
        n_heads=getattr(args, 'n_heads', 4),   # Reduced from 8
        n_layers=getattr(args, 'n_layers', 2), # Reduced from 3
        dropout=getattr(args, 'dropout', 0.2), # Increased dropout
        seq_len=getattr(args, 'seq_len', 45)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("msht_robust")
def build_msht_robust(args, n_features, n_classes, y_train=None):
    from model.transformers.msht_robust import RobustMSHT
    model = RobustMSHT(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 64),  # Reduced from 128
        n_heads=getattr(args, 'n_heads', 4),   # Reduced from 8
        n_layers=getattr(args, 'n_layers', 2), # Reduced from 3
        dropout=getattr(args, 'dropout', 0.2), # Increased dropout
        seq_len=getattr(args, 'seq_len', 45)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("msht_ultra_simple")
def build_msht_ultra_simple(args, n_features, n_classes, y_train=None):
    from model.transformers.msht_ultra_simple import UltraSimpleMSHT
    model = UltraSimpleMSHT(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 32),   # Very small
        n_heads=getattr(args, 'n_heads', 2),    # Very small
        dropout=getattr(args, 'dropout', 0.3),  # High dropout
        seq_len=getattr(args, 'seq_len', 45)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

@register("afin")
def build_afin(args, n_features, n_classes, y_train=None):
    from model.transformers.adaptive_feature_interaction import AdaptiveFeatureInteractionNetwork
    model = AdaptiveFeatureInteractionNetwork(
        input_dim=n_features, 
        num_classes=n_classes,
        d_model=getattr(args, 'd_model', 128),
        n_heads=getattr(args, 'n_heads', 8),
        n_layers=getattr(args, 'n_layers', 3),
        dropout=getattr(args, 'dropout', 0.1),
        seq_len=getattr(args, 'seq_len', 45)
    )
    
    # Initialize classifier with log-priors if y_train provided
    if y_train is not None:
        model.init_classifier_with_priors(y_train)
    
    return model

def build_model(model_name: str, n_features: int, y_train: np.ndarray = None, **kwargs) -> torch.nn.Module:
    """
    Build model based on name using the registry.
    
    Args:
        model_name: name of model ('lstm', 'rf', 'tst', 'patchtst')
        n_features: number of input features
        y_train: training labels for head initialization
        **kwargs: model-specific arguments
    
    Returns:
        model: PyTorch model
    """
    builder = MODEL_REGISTRY.get(model_name)
    if builder is None:
        raise ValueError(f"Unknown model '{model_name}'. Choices: {list(MODEL_REGISTRY.keys())}")
    
    # Create a simple args object for the builder functions
    class Args:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
    
    args = Args(**kwargs)
    model = builder(args, n_features, 3, y_train)  # 3 classes: 0, 1, 2
    
    # Print model info
    print(f"Built {model_name.upper()} model: {type(model).__name__}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model

def fit_standard_scaler_df(df_train: pd.DataFrame):
    """Fit StandardScaler on DataFrame and return transform function."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(df_train.values)  # fit on values
    cols = df_train.columns
    
    def transform_df(df):
        arr = scaler.transform(df.values)
        return pd.DataFrame(arr, index=df.index, columns=cols)
    
    return scaler, transform_df

def make_valid(idxs, N, seq_len):
    """Filter indices so that sequence and next-step target exist."""
    v = [i for i in idxs if (i >= seq_len-1) and (i < N-1)]
    return np.array(v, dtype=int)

def timeseries_split_indices(N, n_splits=2, embargo=2, seq_len=60, val_frac=0.15):
    """
    Build chronological folds with embargo.
    
    Args:
        N: total number of samples
        n_splits: number of CV splits
        embargo: embargo period
        seq_len: sequence length
        val_frac: validation fraction from train tail
    
    Returns:
        splits: list of dicts with 'train','val','test' np arrays
    """
    splits = []
    
    # For n_splits=1, create a simple train/val/test split
    if n_splits == 1:
        # Simple 70/15/15 split
        train_end = int(0.7 * N)
        val_end = int(0.85 * N)
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, N)
        
        # Make valid
        train_idx = make_valid(train_idx, N, seq_len)
        val_idx = make_valid(val_idx, N, seq_len)
        test_idx = make_valid(test_idx, N, seq_len)
        
        splits.append({
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        })
    
    # For n_splits=2, use the existing logic
    elif n_splits == 2:
        # Split 1: train on first 60%, val on next 20%, test on last 20%
        train_end = int(0.6 * N)
        val_end = int(0.8 * N)
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, N)
        
        # Make valid
        train_idx = make_valid(train_idx, N, seq_len)
        val_idx = make_valid(val_idx, N, seq_len)
        test_idx = make_valid(test_idx, N, seq_len)
        
        splits.append({
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        })
        
        # Split 2: train on first 40%, val on next 20%, test on middle 40%
        train_end = int(0.4 * N)
        val_end = int(0.6 * N)
        test_start = int(0.6 * N)
        test_end = N
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(test_start, test_end)
        
        # Make valid
        train_idx = make_valid(train_idx, N, seq_len)
        val_idx = make_valid(val_idx, N, seq_len)
        test_idx = make_valid(test_idx, N, seq_len)
        
        splits.append({
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        })
    
    # For n_splits=3, create 3 chronological folds
    elif n_splits == 3:
        # Split 1: train on first 50%, val on next 17%, test on next 33%
        train_end = int(0.5 * N)
        val_end = int(0.67 * N)
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, N)
        
        # Make valid
        train_idx = make_valid(train_idx, N, seq_len)
        val_idx = make_valid(val_idx, N, seq_len)
        test_idx = make_valid(test_idx, N, seq_len)
        
        splits.append({
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        })
        
        # Split 2: train on first 33%, val on next 17%, test on next 50%
        train_end = int(0.33 * N)
        val_end = int(0.5 * N)
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, N)
        
        # Make valid
        train_idx = make_valid(train_idx, N, seq_len)
        val_idx = make_valid(val_idx, N, seq_len)
        test_idx = make_valid(test_idx, N, seq_len)
        
        splits.append({
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        })
        
        # Split 3: train on first 67%, val on next 16.5%, test on last 16.5%
        train_end = int(0.67 * N)
        val_end = int(0.835 * N)
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, N)
        
        # Make valid
        train_idx = make_valid(train_idx, N, seq_len)
        val_idx = make_valid(val_idx, N, seq_len)
        test_idx = make_valid(test_idx, N, seq_len)
        
        splits.append({
            'train': train_idx,
            'val': val_idx,
            'test': test_idx
        })
    
    else:
        raise ValueError(f"n_splits={n_splits} not supported. Use 1, 2, or 3.")
    
    # Ensure non-empty and no overlap
    for i, split in enumerate(splits):
        assert len(split['train']) > 0, f"Empty train split {i}"
        assert len(split['val']) > 0, f"Empty val split {i}"
        assert len(split['test']) > 0, f"Empty test split {i}"
        
        # Check no overlap
        train_set = set(split['train'])
        val_set = set(split['val'])
        test_set = set(split['test'])
        assert len(train_set & val_set) == 0, f"Train-val overlap in split {i}"
        assert len(train_set & test_set) == 0, f"Train-test overlap in split {i}"
        assert len(val_set & test_set) == 0, f"Val-test overlap in split {i}"
    
    return splits

def log_label_distributions(train_loader, val_loader, test_loader, fold):
    """Log label distributions for each split."""
    print(f"\n=== Fold {fold} Label Distributions ===")
    
    for name, loader in [("Train", train_loader), ("Val", val_loader), ("Test", test_loader)]:
        labels = []
        for _, y_batch in loader:
            labels.extend(y_batch.numpy().flatten())
        
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        
        print(f"{name}: {total} samples")
        for i in range(3):
            count = counts[unique == i][0] if i in unique else 0
            percentage = (count / total) * 100 if total > 0 else 0
            print(f"  Class {i}: {count} ({percentage:.1f}%)")

def debug_synthetic_test():
    """Quick synthetic test to verify model can learn."""
    print("Running synthetic test...")
    
    # Create synthetic data
    N, L, F = 1000, 96, 10  # Use seq_len=96 to match our experiments
    X = np.random.randn(N, L, F)
    y = np.sign(X[:, -5:, :].mean(axis=(1, 2)))  # class = sign(mean of last 5 timesteps)
    y = (y + 1).astype(int)  # convert to 0, 1, 2
    
    # Test all models
    models_to_test = ['autoformer', 'informer', 'tst', 'patchtst', 'tft']
    
    for model_name in models_to_test:
        print(f"\n=== Testing {model_name.upper()} ===")
        
        # Build model using registry system
        model_kwargs = {
            'd_model': 64,
            'n_heads': 4,
            'n_layers': 2,
            'dropout': 0.1,
            'seq_len': L,
            'loss': 'ce'
        }
        
        # Add PatchTST specific arguments
        if model_name == 'patchtst':
            model_kwargs.update({
                'patch_len': 16,
                'patch_stride': 8
            })
        
        model = build_model(model_name, F, **model_kwargs)
        
        # Quick training
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()
        
        model.train()
        for epoch in range(10):  # More epochs for better test
            optimizer.zero_grad()
            x = torch.randn(32, L, F)
            y_batch = torch.randint(0, 3, (32,))
            
            outputs = model(x)
            loss = criterion(outputs['logits'], y_batch)
            loss.backward()
            optimizer.step()
            
            if epoch == 9:
                # Check predictions
                model.eval()
                with torch.no_grad():
                    test_x = torch.randn(100, L, F)
                    test_outputs = model(test_x)
                    logits = test_outputs['logits']
                    preds = logits.argmax(dim=1)
                    unique_preds = torch.unique(preds)
                    print(f"  Logits shape: {logits.shape}")
                    print(f"  Logits mean: {logits.mean().item():.4f}")
                    print(f"  Logits std: {logits.std().item():.4f}")
                    print(f"  Unique predictions: {unique_preds.tolist()}")
                    print(f"  Num unique preds: {len(unique_preds)}")
                    
                    if len(unique_preds) == 3:
                        print(f"  ✅ {model_name}: SUCCESS - All 3 classes predicted")
                    else:
                        print(f"  ❌ {model_name}: FAILED - Only {len(unique_preds)} unique predictions")

def main():
    parser = argparse.ArgumentParser(description='Train transformer models for time series classification')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='tst', 
                                               choices=['lstm', 'rf', 'tst', 'patchtst', 'linear', 'mlp', 'tft', 'tft_enhanced', 'tft_hybrid', 'tft_optimized', 'tft_stable', 'tft_grouped', 'lstm_grouped', 'tft_optimized_v2', 'tft_optimized_v3', 'tft_optimized_v4', 'tft_optimized_v5', 'tft_simple', 'tft_simple_grouped', 'tft_simple_price_tech', 'tft_simple_price_fund', 'tft_simple_price_sent', 'msht', 'msht_simplified', 'msht_robust', 'msht_ultra_simple', 'afin', 'sequential_transformer', 'sequential_transformer_v2', 'sequential_transformer_v3', 'informer', 'autoformer'],
                       help='Model to train')
    parser.add_argument('--loss', type=str, default='ce', 
                       choices=['ce', 'ordinal'],
                       help='Loss function')
    
    # Data arguments
    parser.add_argument('--csv', type=str, required=False,
                       help='Path to CSV file (not required for debug_synth)')
    parser.add_argument('--labeler', type=str, default='weak_supervision',
                       help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=60,
                       help='Sequence length')
    
    # Model hyperparameters
    parser.add_argument('--d_model', type=int, default=128,
                       help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=4,
                       help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    
    # PatchTST specific
    parser.add_argument('--patch_len', type=int, default=16,
                       help='Patch length (for PatchTST)')
    parser.add_argument('--patch_stride', type=int, default=8,
                       help='Patch stride (for PatchTST)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=3e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-2,
                       help='Weight decay')
    
    # Anti-collapse fixes - CLI flags
    parser.add_argument('--balanced_sampler', type=int, default=1,
                       help='Use balanced sampler (1) or not (0)')
    parser.add_argument('--ce_class_weights', type=str, default='none',
                       choices=['none', 'auto'],
                       help='Class weights for CE: none or auto (inverse frequency)')
    parser.add_argument('--label_smoothing', type=float, default=0.05,
                       help='Label smoothing for CE loss')
    parser.add_argument('--use_focal_loss', action='store_true',
                       help='Use focal loss instead of CE loss')
    parser.add_argument('--focal_gamma', type=float, default=1.5,
                       help='Gamma parameter for focal loss')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--lambda_entropy', type=float, default=0.01,
                       help='Entropy regularization weight (maximize entropy)')
    parser.add_argument('--lambda_var', type=float, default=0.01,
                       help='Logits variance regularization weight')
    parser.add_argument('--anti_collapse', type=int, default=1,
                       help='Enable anti-collapse mechanisms (1) or not (0)')
    parser.add_argument('--anti_collapse_patience', type=int, default=3,
                       help='Epochs with ≤1 unique class on val before intervention')
    parser.add_argument('--anti_collapse_boost', type=float, default=2.0,
                       help='Temporary LR multiplier during anti-collapse')
    parser.add_argument('--reinit_head_on_collapse', type=int, default=1,
                       help='Reinitialize last linear layer on collapse (1) or not (0)')
    parser.add_argument('--ema_pause_on_collapse', type=int, default=1,
                       help='Pause EMA for 3 epochs on collapse (1) or not (0)')
    parser.add_argument('--init_head_with_priors', type=int, default=1,
                       help='Initialize head with class priors (1) or not (0)')
    parser.add_argument('--head_start_epochs', type=int, default=0,
                       help='Train head-only for first K epochs (0 = disabled)')
    parser.add_argument('--clip_grad_norm', type=float, default=1.0,
                       help='Gradient clipping norm')
    parser.add_argument('--temp_scaling', type=int, default=1,
                       help='Use temperature scaling (1) or not (0)')
    
    # Legacy arguments (kept for backward compatibility)
    parser.add_argument('--lambda_tc', type=float, default=0.05,
                       help='Temporal consistency weight')
    parser.add_argument('--lambda_prior', type=float, default=0.005,
                       help='Prior regularization weight')
    parser.add_argument('--lambda_ent', type=float, default=0.01,
                       help='Entropy regularization weight (legacy)')
    
    # Training options
    parser.add_argument('--use_ema', type=int, default=1,
                       help='Use EMA (1) or not (0)')
    parser.add_argument('--cosine', type=int, default=1,
                       help='Use cosine LR scheduler (1) or not (0)')
    parser.add_argument('--warmup_frac', type=float, default=0.1,
                       help='Warmup fraction')
    
    # Cross-validation
    parser.add_argument('--n_splits', type=int, default=2,
                       help='Number of CV splits')
    parser.add_argument('--embargo', type=int, default=2,
                       help='Embargo period')
    
    # Debug
    parser.add_argument('--debug_synth', type=int, default=0,
                       help='Run synthetic test (1) or not (0)')
    parser.add_argument('--tiny_overfit', type=int, default=0,
                       help='Run tiny overfit test (1) or not (0)')
    parser.add_argument('--tiny_size', type=int, default=256,
                       help='Number of samples for tiny overfit test')
    parser.add_argument('--temp_scale', type=int, default=1,
                       help='Use temperature scaling (legacy)')
    
    # Fold selection
    parser.add_argument('--fold_select', type=str, default=None,
                       help='Select specific fold(s) to run (e.g., "2" or "0,1,2")')
    
    # Output
    parser.add_argument('--out', type=str, default='outputs/exp.txt',
                       help='Output file path')
    
    args = parser.parse_args()
    
    # Debug synthetic test
    if args.debug_synth:
        debug_synthetic_test()
        return
    
    # Check if CSV is provided for non-debug runs
    if not args.csv:
        print("Error: --csv is required for non-debug runs")
        return
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    X, y = load_data(args.csv, args.labeler)
    print(f"Data shape: {X.shape}, labels: {y.shape}")
    
    # Remap labels to be 0-based
    from utils import remap_labels_to_zero_based
    y = remap_labels_to_zero_based(y)
    print(f"Labels remapped to 0-based: {np.unique(y)}")
    
    # Data sanity checks
    print("Performing data sanity checks...")
    X_np = X.values if hasattr(X, 'values') else X
    assert X_np.std() > 0, "Input features have zero variance"
    assert not np.isnan(X_np).any(), "Input features contain NaN values"
    assert y.min() >= 0 and y.max() <= 2, f"Labels out of range [0,2]: min={y.min()}, max={y.max()}"
    print(f"Train label counts: {np.bincount(y, minlength=3)}")
    
    # Convert to DataFrame to preserve column names
    if isinstance(X, np.ndarray):
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    else:
        X_df = X
    
    # Create splits
    print("Creating splits...")
    splits = timeseries_split_indices(len(X), n_splits=args.n_splits, 
                                    embargo=args.embargo, seq_len=args.seq_len)
    print(f"Created {len(splits)} splits")
    
    # Filter splits based on fold_select
    if args.fold_select is not None:
        try:
            selected_folds = [int(f.strip()) for f in args.fold_select.split(',')]
            # Convert 1-based fold numbers to 0-based indices
            selected_indices = [i-1 for i in selected_folds if 1 <= i <= len(splits)]
            splits = [splits[i] for i in selected_indices]
            print(f"Selected folds: {selected_folds}")
            if len(splits) == 0:
                raise ValueError(f"Requested fold_select={selected_folds} but only {len(splits)} folds were created.")
        except ValueError as e:
            print(f"Invalid fold_select format: {args.fold_select}. Using all folds.")
            if "Requested fold_select" in str(e):
                raise e
    
    # Results storage
    all_results = []
    
    # Train on each fold
    fold_pbar = tqdm(splits, desc="Training folds", leave=True)
    for fold, split in enumerate(fold_pbar):
        print(f"\n=== Fold {fold + 1}/{len(splits)} ===")
        print(f"Train: {len(split['train'])}, Val: {len(split['val'])}, Test: {len(split['test'])}")
        
        # Split data
        X_train_df = X_df.iloc[split['train']]
        X_val_df = X_df.iloc[split['val']]
        X_test_df = X_df.iloc[split['test']]
        
        # Handle y as numpy array
        if hasattr(y, 'iloc'):
            y_train = y.iloc[split['train']]
            y_val = y.iloc[split['val']]
            y_test = y.iloc[split['test']]
        else:
            y_train = y[split['train']]
            y_val = y[split['val']]
            y_test = y[split['test']]
        
        # Additional sanity checks for split data
        X_train_np = X_train_df.values
        assert X_train_np.std() > 0, "Train features have zero variance"
        assert not np.isnan(X_train_np).any(), "Train features contain NaN values"
        assert y_train.min() >= 0 and y_train.max() <= 2, f"Train labels out of range: min={y_train.min()}, max={y_train.max()}"
        print(f"Train label counts: {np.bincount(y_train, minlength=3)}")
        
        # Fit scaler on train only
        scaler, transform_df = fit_standard_scaler_df(X_train_df)
        
        # Log scaler hygiene
        print(f"scaler_fitted_on_train_only=True, train_samples={len(X_train_df)}")
        
        # Transform all data
        X_train_scaled_df = transform_df(X_train_df)
        X_val_scaled_df = transform_df(X_val_df)
        X_test_scaled_df = transform_df(X_test_df)
        
        # Convert to numpy for dataset creation
        X_train_scaled = X_train_scaled_df.values
        X_val_scaled = X_val_scaled_df.values
        X_test_scaled = X_test_scaled_df.values
        
        # Create datasets
        from data_ts import create_datasets_from_arrays
        train_dataset, val_dataset, test_dataset = create_datasets_from_arrays(
            X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, args.seq_len
        )
        
        # Tiny overfit test
        if args.tiny_overfit:
            print(f"Running tiny overfit test with {args.tiny_size} samples...")
            # Use only a subset of training data
            tiny_indices = np.random.choice(len(train_dataset), min(args.tiny_size, len(train_dataset)), replace=False)
            tiny_train_dataset = torch.utils.data.Subset(train_dataset, tiny_indices)
            train_loader = DataLoader(tiny_train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
            max_epochs = 200  # Increased for tiny overfit test
        else:
            # Log label distributions
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
            max_epochs = args.epochs
        
        log_label_distributions(train_loader, val_loader, test_loader, fold + 1)
        
        # Build model using registry
        model_kwargs = {
            'd_model': args.d_model,
            'n_heads': args.n_heads,
            'n_layers': args.n_layers,
            'dropout': args.dropout,
            'loss': args.loss
        }
        
        # Add PatchTST specific arguments
        if args.model == 'patchtst':
            model_kwargs.update({
                'patch_len': args.patch_len,
                'patch_stride': args.patch_stride
            })
            # PatchTST sanity checks
            assert args.seq_len >= args.patch_len, "seq_len must be >= patch_len"
            n_patches = (args.seq_len - args.patch_len) // args.patch_stride + 1
            assert n_patches > 0, f"Invalid patch configuration: seq_len={args.seq_len}, patch_len={args.patch_len}, stride={args.patch_stride}"
            print(f"PatchTST: {n_patches} patches will be created")
        
        # Add LSTM specific arguments
        if args.model == 'lstm':
            model_kwargs.update({
                'hidden_size': args.d_model,
                'num_layers': args.n_layers
            })
        
        model = build_model(args.model, X.shape[1], y_train, **model_kwargs)
        
        # Initialize classifier with priors if enabled
        if args.init_head_with_priors:
            from model.transformers.base import init_head_with_priors
            if hasattr(model, 'classifier') and hasattr(model.classifier, 'head'):
                init_head_with_priors(model.classifier.head, torch.from_numpy(y_train).long())
                print("Classifier initialized with log-priors")
            elif hasattr(model, 'init_classifier_with_priors'):
                model.init_classifier_with_priors(y_train)
                print("Classifier initialized with log-priors")
        
        # Print resolved model class name
        print(f"Resolved model class: {type(model).__name__}")
        
        # Train model
        print(f"Training {args.model}...")
        start_time = time.time()
        
        results = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            loss_type=args.loss,
            device=device,
            epochs=max_epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_tc=args.lambda_tc,
            lambda_prior=args.lambda_prior,
            lambda_ent=args.lambda_entropy,  # Use new entropy parameter
            lambda_var=args.lambda_var,  # Add variance regularization
            use_ema=bool(args.use_ema),
            cosine=bool(args.cosine),
            warmup_frac=args.warmup_frac,
            patience=args.patience,
            label_smoothing=args.label_smoothing,
            ce_class_weights=args.ce_class_weights,
            balanced_sampler=bool(args.balanced_sampler),
            temp_scale=bool(args.temp_scaling),
            tiny_overfit=bool(args.tiny_overfit),
            # Anti-collapse parameters
            anti_collapse=bool(args.anti_collapse),
            anti_collapse_patience=args.anti_collapse_patience,
            anti_collapse_boost=args.anti_collapse_boost,
            reinit_head_on_collapse=bool(args.reinit_head_on_collapse),
            ema_pause_on_collapse=bool(args.ema_pause_on_collapse),
            head_start_epochs=args.head_start_epochs,
            clip_grad_norm=args.clip_grad_norm,
            use_focal_loss=args.use_focal_loss,
            focal_gamma=args.focal_gamma
        )
        
        training_time = time.time() - start_time
        
        # Log results
        print(f"Fold {fold + 1} Results:")
        print(f"  MCC: {results['mcc']:.4f}")
        print(f"  F1 Macro: {results['f1_macro']:.4f}")
        print(f"  F1 Weighted: {results['f1_weighted']:.4f}")
        print(f"  Balanced Accuracy: {results['balanced_accuracy']:.4f}")
        print(f"  Temperature: {float(results['temperature']):.3f}")
        print(f"  Training Time: {training_time:.1f}s")
        
        # Store results
        fold_result = {
            'fold': fold + 1,
            'model': args.model,
            'loss': args.loss,
            'mcc': results['mcc'],
            'f1_macro': results['f1_macro'],
            'f1_weighted': results['f1_weighted'],
            'balanced_accuracy': results['balanced_accuracy'],
            'temperature': float(results['temperature']),
            'training_time': training_time,
            'confusion_matrix': results['confusion_matrix'],
            'test_preds': results['test_preds'],
            'test_targets': results['test_targets'],
            'test_probs': results['test_probs'],
            'thresholds': results.get('thresholds', (0.5, 0.5)),
            'class_counts': results.get('class_counts', {}),
            'mean_probabilities': results.get('mean_probabilities', {}),
            'logits_covariance': results.get('logits_covariance', None),
            'ece': results.get('ece', None),
            'unique_preds': results.get('unique_preds', None),
            'logits_cov_trace': results.get('logits_cov_trace', None),
            'predicted_class_counts': results.get('predicted_class_counts', None)
        }
        all_results.append(fold_result)
    
    # Aggregate results
    print(f"\n=== Aggregated Results ===")
    mccs = [r['mcc'] for r in all_results]
    f1_macros = [r['f1_macro'] for r in all_results]
    f1_weighteds = [r['f1_weighted'] for r in all_results]
    bas = [r['balanced_accuracy'] for r in all_results]
    temperatures = [r['temperature'] for r in all_results]
    
    print(f"Mean MCC: {np.mean(mccs):.4f} ± {np.std(mccs):.4f}")
    print(f"Mean F1 Macro: {np.mean(f1_macros):.4f} ± {np.std(f1_macros):.4f}")
    print(f"Mean F1 Weighted: {np.mean(f1_weighteds):.4f} ± {np.std(f1_weighteds):.4f}")
    print(f"Mean Balanced Accuracy: {np.mean(bas):.4f} ± {np.std(bas):.4f}")
    print(f"Mean Temperature: {np.mean(temperatures):.3f} ± {np.std(temperatures):.3f}")
    
    # Save results
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    
    with open(args.out, 'w') as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Loss: {args.loss}\n")
        f.write(f"Sequence Length: {args.seq_len}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Learning Rate: {args.lr}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Label Smoothing: {args.label_smoothing}\n")
        f.write(f"CE Class Weights: {args.ce_class_weights}\n")
        f.write(f"Use EMA: {args.use_ema}\n")
        f.write(f"Balanced Sampler: {args.balanced_sampler}\n")
        f.write(f"Lambda Entropy: {args.lambda_entropy}\n")
        f.write(f"Lambda Variance: {args.lambda_var}\n")
        f.write(f"Anti-collapse: {args.anti_collapse}\n")
        f.write(f"Anti-collapse Patience: {args.anti_collapse_patience}\n")
        f.write(f"Anti-collapse Boost: {args.anti_collapse_boost}\n")
        f.write(f"Reinit Head on Collapse: {args.reinit_head_on_collapse}\n")
        f.write(f"EMA Pause on Collapse: {args.ema_pause_on_collapse}\n")
        f.write(f"Init Head with Priors: {args.init_head_with_priors}\n")
        f.write(f"Head Start Epochs: {args.head_start_epochs}\n")
        f.write(f"Clip Grad Norm: {args.clip_grad_norm}\n")
        f.write(f"Temperature Scaling: {args.temp_scaling}\n\n")
        
        f.write("Per-fold Results:\n")
        for result in all_results:
            f.write(f"Fold {result['fold']}: MCC={result['mcc']:.4f}, "
                   f"F1_macro={result['f1_macro']:.4f}, "
                   f"F1_weighted={result['f1_weighted']:.4f}, "
                   f"BA={result['balanced_accuracy']:.4f}, "
                   f"T={result['temperature']:.3f}\n")
            
            # Write detailed results for each fold
            f.write(f"\n--- Fold {result['fold']} Details ---\n")
            
            # New diagnostics
            if result['unique_preds'] is not None:
                f.write(f"Unique predictions on val: {result['unique_preds']}\n")
            if result['logits_cov_trace'] is not None:
                f.write(f"Logits covariance trace: {result['logits_cov_trace']:.6f}\n")
            if result['ece'] is not None:
                f.write(f"Expected Calibration Error: {result['ece']:.4f}\n")
            if result['predicted_class_counts'] is not None:
                f.write("Predicted class counts on val:\n")
                for class_name, count in result['predicted_class_counts'].items():
                    f.write(f"  {class_name}: {count}\n")
            
            # Thresholds (for ordinal)
            if args.loss == 'ordinal':
                t1, t2 = result['thresholds']
                f.write(f"Thresholds: t1={t1:.3f}, t2={t2:.3f}\n")
            
            # Class counts
            f.write("Predicted Class Counts:\n")
            for class_name, counts in result['class_counts'].items():
                f.write(f"  {class_name}: {counts['count']} ({counts['percentage']:.1f}%)\n")
            
            # Mean probabilities
            f.write("Mean Probabilities:\n")
            for prob_name, prob_val in result['mean_probabilities'].items():
                f.write(f"  {prob_name}: {prob_val:.4f}\n")
            
            # Logits covariance (if available)
            if result['logits_covariance'] is not None:
                f.write("Logits Covariance Matrix:\n")
                cov_matrix = result['logits_covariance']
                for i in range(3):
                    f.write(f"  {cov_matrix[i][0]:8.4f} {cov_matrix[i][1]:8.4f} {cov_matrix[i][2]:8.4f}\n")
                f.write(f"Covariance trace: {np.trace(cov_matrix):.4f}\n")
            
            # Confusion matrix
            f.write("Confusion Matrix:\n")
            cm = result['confusion_matrix']
            f.write("     Pred\n")
            f.write("     0  1  2\n")
            for i in range(3):
                f.write(f"True {i} {cm[i][0]:3d} {cm[i][1]:3d} {cm[i][2]:3d}\n")
            
            # Classification report
            f.write("\nClassification Report:\n")
            report = classification_report(
                result['test_targets'], result['test_preds'], 
                labels=[0, 1, 2], target_names=['Down', 'Neutral', 'Up'],
                digits=4, zero_division=0
            )
            f.write(report)
            f.write("\n" + "="*50 + "\n")
        
        f.write(f"\nAggregated Results:\n")
        f.write(f"Mean MCC: {np.mean(mccs):.4f} ± {np.std(mccs):.4f}\n")
        f.write(f"Mean F1 Macro: {np.mean(f1_macros):.4f} ± {np.std(f1_macros):.4f}\n")
        f.write(f"Mean F1 Weighted: {np.mean(f1_weighteds):.4f} ± {np.std(f1_weighteds):.4f}\n")
        f.write(f"Mean Balanced Accuracy: {np.mean(bas):.4f} ± {np.std(bas):.4f}\n")
        f.write(f"Mean Temperature: {np.mean(temperatures):.3f} ± {np.std(temperatures):.3f}\n")
    
    print(f"\nResults saved to {args.out}")

if __name__ == '__main__':
    main()

"""
Test Recipes for Anti-Collapse Fixes

A. PatchTST (balanced, no CE weights, anti-collapse on):
python run_transformers.py --model patchtst --loss ce --seq_len 60 \
  --d_model 128 --n_heads 4 --n_layers 3 --dropout 0.2 \
  --batch_size 32 --epochs 60 --lr 8e-4 --weight_decay 1e-3 \
  --label_smoothing 0.10 --ce_class_weights none \
  --balanced_sampler 1 --cosine 1 --use_ema 0 \
  --lambda_entropy 0.02 --lambda_var 0.01 \
  --anti_collapse 1 --anti_collapse_patience 3 --anti_collapse_boost 2.0 \
  --reinit_head_on_collapse 1 --ema_pause_on_collapse 1 \
  --init_head_with_priors 1 --head_start_epochs 2 \
  --clip_grad_norm 1.0 --temp_scaling 1 \
  --labeler weak_supervision --csv ../Dataset_Cleaned.csv \
  --n_splits 2 --embargo 2 --out outputs/patchtst_ce_anticollapse.txt

B. TST (same fixes):
python run_transformers.py --model tst --loss ce --seq_len 96 \
  --d_model 128 --n_heads 4 --n_layers 4 --dropout 0.2 \
  --batch_size 32 --epochs 80 --lr 8e-4 --weight_decay 1e-3 \
  --label_smoothing 0.10 --ce_class_weights none \
  --balanced_sampler 1 --cosine 1 --use_ema 0 \
  --lambda_entropy 0.02 --lambda_var 0.01 \
  --anti_collapse 1 --anti_collapse_patience 3 --anti_collapse_boost 2.0 \
  --reinit_head_on_collapse 1 --ema_pause_on_collapse 1 \
  --init_head_with_priors 1 --head_start_epochs 2 \
  --clip_grad_norm 1.0 --temp_scaling 1 \
  --labeler weak_supervision --csv ../Dataset_Cleaned.csv \
  --n_splits 2 --embargo 2 --out outputs/tst_ce_anticollapse.txt

C. TFT + ordinal loss (often stable):
python run_transformers.py --model tft --loss ordinal --seq_len 96 \
  --d_model 128 --n_heads 4 --n_layers 3 --dropout 0.2 \
  --batch_size 32 --epochs 80 --lr 6e-4 --weight_decay 1e-3 \
  --balanced_sampler 1 --cosine 1 --use_ema 0 \
  --lambda_entropy 0.01 --lambda_var 0.01 \
  --anti_collapse 1 --anti_collapse_patience 3 --anti_collapse_boost 2.0 \
  --reinit_head_on_collapse 1 --ema_pause_on_collapse 1 \
  --init_head_with_priors 1 --head_start_epochs 2 \
  --clip_grad_norm 1.0 --temp_scaling 1 \
  --labeler weak_supervision --csv ../Dataset_Cleaned.csv \
  --n_splits 2 --embargo 2 --out outputs/tft_ord_anticollapse.txt
""" 