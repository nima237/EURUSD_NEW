#!/usr/bin/env python3
"""
Test script for improved TFT model with weak supervision labeling.
This script tests the enhanced TFT implementation with proper architecture.
"""

import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef
from sklearn.metrics import f1_score, balanced_accuracy_score

# Add the parent directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from label_compare.model.transformers.tft import TFTModel
from label_compare.trainers import train_model
from label_compare.utils import load_df
from label_compare.model.lstm import make_sequences
from label_compare.labels.weak_supervision import build_labels as weak_supervision_labels

def load_data_with_weak_supervision(csv_path="../dataset_with_all_labels.csv"):
    """Load data and generate weak supervision labels."""
    print("Loading dataset...")
    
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
    
    print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    # Check if weak supervision labels already exist
    if 'label_weak_supervision' in df.columns:
        print("Using existing weak supervision labels")
        y = df['label_weak_supervision'].values
    else:
        print("Generating weak supervision labels...")
        # Generate weak supervision labels
        y_series = weak_supervision_labels(df)
        y = y_series.values
        print(f"Generated {len(y)} weak supervision labels")
    
    # Print label distribution
    unique, counts = np.unique(y[~np.isnan(y)], return_counts=True)
    print("Weak supervision label distribution:")
    for label, count in zip(unique, counts):
        print(f"  Class {int(label)}: {count} ({100*count/len(y[~np.isnan(y)]):.1f}%)")
    
    # Remove rows with NaN labels
    valid_mask = ~np.isnan(y)
    df_clean = df[valid_mask].copy()
    y_clean = y[valid_mask].astype(int)
    
    print(f"After removing NaN labels: {len(df_clean)} samples")
    
    return df_clean, y_clean

def prepare_features(df, feature_cols=None):
    """Prepare feature matrix from dataframe."""
    if feature_cols is None:
        # Use all numeric columns except label columns
        feature_cols = [col for col in df.columns 
                       if col not in ['DATE'] and not col.startswith('label_') 
                       and df[col].dtype in ['int64', 'float64']]
    
    print(f"Using {len(feature_cols)} features: {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}")
    
    X = df[feature_cols].values.astype(np.float32)
    
    # Handle any remaining NaN values
    nan_mask = np.isnan(X)
    if nan_mask.any():
        print(f"Found {nan_mask.sum()} NaN values in features, filling with column means")
        col_means = np.nanmean(X, axis=0)
        for j in range(X.shape[1]):
            X[nan_mask[:, j], j] = col_means[j]
    
    return X, feature_cols

def build_sequences(X, y, seq_len=60):
    """Build sequences from time series data."""
    return make_sequences(X, y, seq_len=seq_len)

def create_data_loaders(X_train, y_train, X_test, y_test, batch_size=32, val_split=0.2):
    """Create PyTorch data loaders."""
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create validation split from training data
    n_train = len(X_train)
    n_val = int(val_split * n_train)
    
    # Split training into train and validation
    X_train_split = X_train[:-n_val] if n_val > 0 else X_train
    y_train_split = y_train[:-n_val] if n_val > 0 else y_train
    X_val = X_train[-n_val:] if n_val > 0 else X_train[:100]  # Fallback
    y_val = y_train[-n_val:] if n_val > 0 else y_train[:100]
    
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

def test_improved_tft(seq_len=96, batch_size=32, epochs=100, lr=0.001):
    """Test the improved TFT model."""
    print("="*80)
    print("TESTING IMPROVED TFT MODEL WITH WEAK SUPERVISION")
    print("="*80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    df, y = load_data_with_weak_supervision()
    X, feature_cols = prepare_features(df)
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Label vector shape: {y.shape}")
    
    # Build sequences
    print(f"Building sequences with length {seq_len}...")
    X_seq, y_seq = build_sequences(X, y, seq_len=seq_len)
    print(f"Sequence shapes: X={X_seq.shape}, y={y_seq.shape}")
    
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
    
    print("Data loaders created successfully")
    
    # Create improved TFT model
    input_dim = X_seq.shape[-1]  # Number of features
    num_classes = 3
    
    print(f"Creating TFT model with input_dim={input_dim}, num_classes={num_classes}")
    
    model = TFTModel(
        input_dim=input_dim,
        num_classes=num_classes,
        d_model=128,
        n_heads=8,  # Increased for better attention
        n_layers=4,  # Deeper model
        dropout=0.15,  # Slightly higher dropout
        seq_len=seq_len,
        static_dim=0  # No static features for now
    )
    
    # Initialize with priors
    print("Initializing classifier with training priors...")
    model.init_classifier_with_priors(y_train)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train the model with improved settings
    print("Starting training...")
    start_time = time.time()
    
    results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        loss_type='ce',
        device=device,
        epochs=epochs,
        lr=lr,
        weight_decay=1e-3,  # Reduced weight decay
        lambda_tc=0.0,  # Disable temporal consistency for now
        lambda_prior=0.0,  # Disable prior regularization
        lambda_ent=0.02,  # Small entropy regularization
        lambda_var=0.01,  # Small variance regularization
        use_ema=True,
        cosine=True,
        warmup_frac=0.1,
        patience=15,  # Increased patience
        label_smoothing=0.05,  # Reduced label smoothing
        ce_class_weights='auto',
        balanced_sampler=True,
        temp_scale=True,
        anti_collapse=True,
        anti_collapse_patience=3,
        anti_collapse_boost=2.0,
        reinit_head_on_collapse=True,
        ema_pause_on_collapse=True,
        head_start_epochs=5,
        clip_grad_norm=1.0
    )
    
    training_time = time.time() - start_time
    
    # Print results
    print("\n" + "="*80)
    print("TRAINING COMPLETED")
    print("="*80)
    print(f"Training time: {training_time:.1f} seconds")
    print(f"Final Results:")
    print(f"  MCC: {results['mcc']:.4f}")
    print(f"  F1 Macro: {results['f1_macro']:.4f}")
    print(f"  F1 Weighted: {results['f1_weighted']:.4f}")
    print(f"  Balanced Accuracy: {results['balanced_accuracy']:.4f}")
    print(f"  Temperature: {results['temperature']:.3f}")
    
    # Additional analysis
    if 'val_probs' in results and 'val_labels' in results:
        val_probs = results['val_probs']
        val_labels = results['val_labels']
        val_preds = np.argmax(val_probs, axis=1)
        
        print(f"\nValidation Set Analysis:")
        print(f"  Unique predictions: {len(np.unique(val_preds))}")
        print(f"  Class distribution in predictions:")
        unique_preds, counts_preds = np.unique(val_preds, return_counts=True)
        for cls, count in zip(unique_preds, counts_preds):
            print(f"    Class {cls}: {count} ({100*count/len(val_preds):.1f}%)")
        
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(val_labels, val_preds)
        print(cm)
        
        print(f"\nClassification Report:")
        print(classification_report(val_labels, val_preds, 
                                  target_names=['Down', 'Neutral', 'Up']))
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Test improved TFT model')
    parser.add_argument('--seq_len', type=int, default=96, help='Sequence length')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    try:
        results = test_improved_tft(
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr
        )
        
        print("\n" + "="*80)
        print("TEST COMPLETED SUCCESSFULLY")
        print("="*80)
        
        # Compare with previous results
        print("\nComparison with Previous Results:")
        print("Previous TFT (vanilla transformer):")
        print("  MCC: 0.0542, F1 Macro: 0.2601, F1 Weighted: 0.2639, BA: 0.3586")
        print(f"Improved TFT (proper architecture):")
        print(f"  MCC: {results['mcc']:.4f}, F1 Macro: {results['f1_macro']:.4f}, F1 Weighted: {results['f1_weighted']:.4f}, BA: {results['balanced_accuracy']:.4f}")
        
        # Calculate improvements
        old_mcc, old_f1 = 0.0542, 0.2601
        mcc_improvement = (results['mcc'] - old_mcc) / max(old_mcc, 1e-6) * 100
        f1_improvement = (results['f1_macro'] - old_f1) / old_f1 * 100
        
        print(f"\nImprovements:")
        print(f"  MCC: {mcc_improvement:+.1f}%")
        print(f"  F1 Macro: {f1_improvement:+.1f}%")
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())