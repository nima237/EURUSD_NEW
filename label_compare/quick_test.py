#!/usr/bin/env python3
"""
Quick Model Validation Script

Tests models on a small subset of data to catch issues before full training.
This saves significant time by identifying problematic models early.

Usage:
    python quick_test.py --model msht --labeler weak_supervision
    python quick_test.py --model tft_simple --labeler multi_res_ema
    python quick_test.py --test_all_models
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import time
import json
from typing import Dict, List, Tuple, Optional

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import load_df, build_features, train_test_split_time
# Import label functions - they all use build_labels function
import labels.weak_supervision
import labels.multi_res_ema
import labels.kalman_trend
import labels.triple_barrier
import labels.ema_slope
import labels.rolling_slope
import labels.daily_range_breakout
import labels.price_acceleration_detector
import labels.intraday_range_classifier
import labels.price_momentum_classifier
import labels.price_gap_continuation
import labels.attention_historical_patterns
import labels.ordinal_two_thresholds
import labels.regime_ema_slope
import labels.ema_slope_hysteresis

from trainers import train_model
from run_transformers import build_model

# Label mapping
LABEL_FUNCTIONS = {
    'weak_supervision': labels.weak_supervision.build_labels,
    'multi_res_ema': labels.multi_res_ema.build_labels,
    'kalman_trend': labels.kalman_trend.build_labels,
    'triple_barrier': labels.triple_barrier.build_labels,
    'ema_slope': labels.ema_slope.build_labels,
    'rolling_slope': labels.rolling_slope.build_labels,
    'daily_range_breakout': labels.daily_range_breakout.build_labels,
    'price_acceleration_detector': labels.price_acceleration_detector.build_labels,
    'intraday_range_classifier': labels.intraday_range_classifier.build_labels,
    'price_momentum_classifier': labels.price_momentum_classifier.build_labels,
    'price_gap_continuation': labels.price_gap_continuation.build_labels,
    'attention_historical_patterns': labels.attention_historical_patterns.build_labels,
    'ordinal_two_thresholds': labels.ordinal_two_thresholds.build_labels,
    'regime_ema_slope': labels.regime_ema_slope.build_labels,
    'ema_slope_hysteresis': labels.ema_slope_hysteresis.build_labels,
}

def load_small_dataset(csv_path: str, max_samples: int = 2000) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load a small subset of the dataset for quick testing."""
    print(f"Loading small dataset (max {max_samples} samples)...")
    
    # Try different possible paths
    possible_paths = [
        csv_path,
        "../dataset_with_all_labels.csv", 
        "dataset_with_all_labels.csv",
        "../Dataset_Cleaned.csv",
        "Dataset_Cleaned.csv"
    ]
    
    df = None
    for path in possible_paths:
        if os.path.exists(path):
            print(f"Loading from: {path}")
            df = pd.read_csv(path)
            break
    
    if df is None:
        raise FileNotFoundError("Could not find dataset file")
    
    # Set up date index
    df['DATE'] = pd.to_datetime(df['DATE'])
    df.set_index('DATE', inplace=True)
    
    # Take only the first max_samples rows for quick testing
    if len(df) > max_samples:
        df = df.head(max_samples)
        print(f"Using first {max_samples} samples for quick testing")
    
    print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    return df

def generate_labels(df: pd.DataFrame, labeler: str) -> np.ndarray:
    """Generate labels using the specified labeler."""
    print(f"Generating labels using {labeler}...")
    
    if labeler not in LABEL_FUNCTIONS:
        raise ValueError(f"Unknown labeler: {labeler}. Available: {list(LABEL_FUNCTIONS.keys())}")
    
    label_func = LABEL_FUNCTIONS[labeler]
    y_series = label_func(df)
    y = y_series.values
    
    # Print label distribution
    unique, counts = np.unique(y[~np.isnan(y)], return_counts=True)
    print("Label distribution:")
    for label, count in zip(unique, counts):
        print(f"  Class {int(label)}: {count} ({100*count/len(y[~np.isnan(y)]):.1f}%)")
    
    # Remove rows with NaN labels
    valid_mask = ~np.isnan(y)
    df_clean = df[valid_mask].copy()
    y_clean = y[valid_mask].astype(int)
    
    print(f"After removing NaN labels: {len(df_clean)} samples")
    
    return df_clean, y_clean

def build_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = 45) -> Tuple[np.ndarray, np.ndarray]:
    """Build sequences for time series classification."""
    print(f"Building sequences with length {seq_len}...")
    
    n_samples = len(X) - seq_len + 1
    X_seq = np.zeros((n_samples, seq_len, X.shape[1]))
    y_seq = np.zeros(n_samples, dtype=int)
    
    for i in range(n_samples):
        X_seq[i] = X[i:i+seq_len]
        y_seq[i] = y[i+seq_len-1]  # Target is the label at the end of sequence
    
    print(f"Sequence shapes: X={X_seq.shape}, y={y_seq.shape}")
    return X_seq, y_seq

def create_data_loaders(X_train: np.ndarray, y_train: np.ndarray, 
                       X_test: np.ndarray, y_test: np.ndarray, 
                       batch_size: int = 16, val_split: float = 0.2):
    """Create PyTorch data loaders."""
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create validation split from training data
    n_train = len(X_train)
    n_val = max(1, int(val_split * n_train))  # At least 1 sample
    
    # Split training into train and validation
    X_train_split = X_train[:-n_val] if n_val > 0 else X_train
    y_train_split = y_train[:-n_val] if n_val > 0 else y_train
    X_val = X_train[-n_val:] if n_val > 0 else X_train[:1]  # At least 1 sample
    y_val = y_train[-n_val:] if n_val > 0 else y_train[:1]
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_split)
    y_train_tensor = torch.LongTensor(y_train_split)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.LongTensor(y_val)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, val_loader, test_loader

def quick_test_model(model_name: str, labeler: str, csv_path: str = "../Dataset_Cleaned.csv", 
                    max_samples: int = 2000, seq_len: int = 45, batch_size: int = 16, 
                    epochs: int = 5, lr: float = 0.001) -> Dict:
    """Quick test a model on a small subset of data."""
    print("="*60)
    print(f"QUICK TEST: {model_name} with {labeler}")
    print("="*60)
    
    start_time = time.time()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        # Load small dataset
        df = load_small_dataset(csv_path, max_samples)
        
        # Generate labels
        df_clean, y_clean = generate_labels(df, labeler)
        
        # Build features
        print("Building features...")
        X = build_features(df_clean, drop_cols=["LABEL"] if "LABEL" in df_clean.columns else [])
        print(f"Feature matrix shape: {X.shape}")
        
        # Build sequences
        X_seq, y_seq = build_sequences(X.values, y_clean, seq_len=seq_len)
        
        # Simple train/test split (last 20% for testing)
        n_samples = len(X_seq)
        split_idx = int(0.8 * n_samples)
        
        X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
        y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
        
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            X_train, y_train, X_test, y_test, 
            batch_size=batch_size, val_split=0.2
        )
        
        # Create model
        input_dim = X_seq.shape[-1]  # Number of features
        num_classes = 3
        
        print(f"Creating {model_name} model with input_dim={input_dim}, num_classes={num_classes}")
        
        # Create args object for model building
        class Args:
            def __init__(self):
                self.d_model = 64  # Smaller for quick testing
                self.n_heads = 4
                self.n_layers = 2
                self.dropout = 0.2
                self.seq_len = seq_len
        
        # Create model using the correct signature
        model = build_model(
            model_name=model_name,
            n_features=input_dim,
            y_train=y_train,
            d_model=64,  # Smaller for quick testing
            n_heads=4,
            n_layers=2,
            dropout=0.2,
            seq_len=seq_len
        )
        model = model.to(device)
        
        print(f"Model created: {model}")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Train model
        print(f"Training for {epochs} epochs...")
        results = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            loss_type='ce',
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=1e-2,
            lambda_tc=0.05,
            lambda_prior=0.005,
            lambda_ent=0.01,
            lambda_var=0.01,
            use_ema=True,
            balanced_sampler=True,
            anti_collapse=True,
            anti_collapse_patience=2,
            anti_collapse_boost=2.0,
            reinit_head_on_collapse=True,
            ema_pause_on_collapse=True,
            head_start_epochs=0,
            clip_grad_norm=1.0,
            temp_scale=True
        )
        
        # Extract key metrics
        test_preds = results.get('test_preds', [])
        test_labels = results.get('test_targets', [])  # Changed from test_labels to test_targets
        
        if len(test_preds) == 0 or len(test_labels) == 0:
            print("❌ No test predictions or labels found")
            return {
                'model': model_name,
                'labeler': labeler,
                'success': False,
                'error': 'No test predictions or labels found',
                'elapsed_time': time.time() - start_time
            }
        
        unique_preds = np.unique(test_preds)
        
        # Check for model collapse
        collapsed = len(unique_preds) == 1
        if collapsed:
            print(f"⚠️  MODEL COLLAPSE DETECTED: Only predicting class {unique_preds[0]}")
        
        # Calculate basic metrics
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        accuracy = accuracy_score(test_labels, test_preds)
        balanced_acc = balanced_accuracy_score(test_labels, test_preds)
        f1_macro = f1_score(test_labels, test_preds, average='macro')
        
        # Check if model learned anything
        learned_something = accuracy > 0.4 and not collapsed  # Better than random guessing
        
        elapsed_time = time.time() - start_time
        
        result = {
            'model': model_name,
            'labeler': labeler,
            'success': True,
            'collapsed': collapsed,
            'learned_something': learned_something,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'f1_macro': f1_macro,
            'unique_predictions': len(unique_preds),
            'prediction_classes': unique_preds.tolist(),
            'elapsed_time': elapsed_time,
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'total_parameters': sum(p.numel() for p in model.parameters())
        }
        
        print(f"✅ Quick test completed in {elapsed_time:.1f}s")
        print(f"   Accuracy: {accuracy:.3f}")
        print(f"   Balanced Accuracy: {balanced_acc:.3f}")
        print(f"   F1 Macro: {f1_macro:.3f}")
        print(f"   Unique predictions: {len(unique_preds)}")
        print(f"   Model collapse: {'Yes' if collapsed else 'No'}")
        print(f"   Learned something: {'Yes' if learned_something else 'No'}")
        
        return result
        
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"❌ Quick test failed after {elapsed_time:.1f}s: {str(e)}")
        
        return {
            'model': model_name,
            'labeler': labeler,
            'success': False,
            'error': str(e),
            'elapsed_time': elapsed_time
        }

def test_all_models(csv_path: str = "../Dataset_Cleaned.csv", 
                   labelers: List[str] = None,
                   max_samples: int = 2000) -> Dict:
    """Test all available models quickly."""
    if labelers is None:
        labelers = ['weak_supervision', 'multi_res_ema', 'kalman_trend']
    
    # Available models
    models = [
        'tft_simple',
        'tft_optimized',
        'tft_optimized_v2',
        'tft_optimized_v3',
        'tft_optimized_v4',
        'tft_optimized_v5',
        'tft_enhanced',
        'tft_hybrid',
        'tft_grouped',
        'tft_simple_grouped',
        'tft_simple_price_tech',
        'tft_simple_price_fund',
        'tft_simple_price_sent',
        'sequential_transformer',
        'sequential_transformer_v2',
        'sequential_transformer_v3',
        'informer',
        'autoformer',
        'patchtst',
        'msht'
    ]
    
    print(f"Testing {len(models)} models with {len(labelers)} labelers...")
    print(f"Models: {models}")
    print(f"Labelers: {labelers}")
    print()
    
    results = []
    
    for model in models:
        for labeler in labelers:
            try:
                result = quick_test_model(model, labeler, csv_path, max_samples)
                results.append(result)
                
                # Save intermediate results
                with open('quick_test_results.json', 'w') as f:
                    json.dump(results, f, indent=2)
                    
            except Exception as e:
                print(f"❌ Failed to test {model} with {labeler}: {str(e)}")
                results.append({
                    'model': model,
                    'labeler': labeler,
                    'success': False,
                    'error': str(e)
                })
    
    return results

def print_summary(results: List[Dict]):
    """Print a summary of quick test results."""
    print("\n" + "="*80)
    print("QUICK TEST SUMMARY")
    print("="*80)
    
    successful = [r for r in results if r.get('success', False)]
    failed = [r for r in results if not r.get('success', False)]
    
    print(f"Total tests: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print()
    
    if successful:
        print("✅ SUCCESSFUL MODELS:")
        for result in successful:
            status = "🔥" if result.get('learned_something', False) else "⚠️"
            collapse = " (COLLAPSED)" if result.get('collapsed', False) else ""
            print(f"  {status} {result['model']} + {result['labeler']}{collapse}")
            print(f"     Acc: {result.get('accuracy', 0):.3f}, F1: {result.get('f1_macro', 0):.3f}, Time: {result.get('elapsed_time', 0):.1f}s")
        print()
    
    if failed:
        print("❌ FAILED MODELS:")
        for result in failed:
            print(f"  {result['model']} + {result['labeler']}: {result.get('error', 'Unknown error')}")
        print()
    
    # Recommendations
    good_models = [r for r in successful if r.get('learned_something', False) and not r.get('collapsed', False)]
    if good_models:
        print("🚀 RECOMMENDED FOR FULL TRAINING:")
        for result in sorted(good_models, key=lambda x: x.get('f1_macro', 0), reverse=True)[:5]:
            print(f"  {result['model']} + {result['labeler']} (F1: {result.get('f1_macro', 0):.3f})")
    
    # Save detailed results
    with open('quick_test_detailed_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nDetailed results saved to: quick_test_detailed_results.json")

def main():
    parser = argparse.ArgumentParser(description='Quick model validation')
    parser.add_argument('--model', type=str, help='Model to test')
    parser.add_argument('--labeler', type=str, help='Labeler to use')
    parser.add_argument('--test_all_models', action='store_true', help='Test all models')
    parser.add_argument('--csv', type=str, default='../Dataset_Cleaned.csv', help='CSV file path')
    parser.add_argument('--max_samples', type=int, default=2000, help='Maximum samples for quick testing')
    parser.add_argument('--seq_len', type=int, default=45, help='Sequence length')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    
    args = parser.parse_args()
    
    if args.test_all_models:
        results = test_all_models(args.csv, max_samples=args.max_samples)
        print_summary(results)
    elif args.model and args.labeler:
        result = quick_test_model(
            args.model, args.labeler, args.csv, 
            args.max_samples, args.seq_len, args.batch_size, args.epochs, args.lr
        )
        print_summary([result])
    else:
        print("Please specify either --model and --labeler or --test_all_models")
        print("\nExample usage:")
        print("  python quick_test.py --model tft_simple --labeler weak_supervision")
        print("  python quick_test.py --test_all_models")

if __name__ == "__main__":
    main() 