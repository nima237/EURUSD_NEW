#!/usr/bin/env python3
"""
Single MSHT Model with Seed 789 - Best individual model from ensemble
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import matthews_corrcoef, f1_score, balanced_accuracy_score
import argparse
from tqdm import tqdm
import time
import pandas as pd

# Add the label_compare directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ts import load_data
from model.transformers.msht_ultra_simple import UltraSimpleMSHT
from trainers import train_model

def build_sequences(df, seq_len, labeler):
    """Build sequences from dataframe"""
    # Get features and labels
    feature_cols = [col for col in df.columns if col != 'label']
    X = df[feature_cols].values
    y = df['label'].values
    
    # Create sequences
    sequences = []
    labels = []
    
    for i in range(len(X) - seq_len + 1):
        sequences.append(X[i:i+seq_len])
        labels.append(y[i+seq_len-1])  # Predict the last label in sequence
    
    sequences = np.array(sequences)
    labels = np.array(labels)
    
    # Simple scaler (standardize features)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    # Reshape for scaling
    n_samples, seq_len, n_features = sequences.shape
    sequences_reshaped = sequences.reshape(-1, n_features)
    sequences_scaled = scaler.fit_transform(sequences_reshaped)
    sequences = sequences_scaled.reshape(n_samples, seq_len, n_features)
    
    return sequences, labels, scaler

def create_data_loaders(train_X, train_y, val_X, val_y, test_X, test_y, batch_size):
    """Create PyTorch data loaders"""
    from torch.utils.data import TensorDataset, DataLoader
    
    # Convert to tensors
    train_X = torch.FloatTensor(train_X)
    train_y = torch.LongTensor(train_y)
    val_X = torch.FloatTensor(val_X)
    val_y = torch.LongTensor(val_y)
    test_X = torch.FloatTensor(test_X)
    test_y = torch.LongTensor(test_y)
    
    # Create datasets
    train_dataset = TensorDataset(train_X, train_y)
    val_dataset = TensorDataset(val_X, val_y)
    test_dataset = TensorDataset(test_X, test_y)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

def set_seed(seed):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def train_single_model(train_loader, val_loader, test_loader, args, seed):
    """Train a single Ultra-Simple MSHT model with given seed"""
    print(f"\n=== Training MSHT Model with Seed {seed} ===")
    
    # Set seed for this model
    set_seed(seed)
    
    # Build model
    model = UltraSimpleMSHT(
        input_dim=args.input_dim,
        num_classes=args.n_classes,
        d_model=args.d_model,
        n_heads=args.n_heads,
        dropout=args.dropout,
        seq_len=args.seq_len,
    )
    
    # Initialize with priors if available
    if hasattr(model, 'init_classifier_with_priors'):
        # Get training labels for priors
        train_labels = []
        for _, batch_y in train_loader:
            train_labels.append(batch_y.numpy())
        train_labels = np.concatenate(train_labels)
        model.init_classifier_with_priors(train_labels)
    
    # Train model
    results = train_model(
        model, train_loader, val_loader, test_loader,
        loss_type='ce',
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        use_focal_loss=False,
        focal_gamma=1.5,
        label_smoothing=args.label_smoothing,
        ce_class_weights=args.ce_class_weights,
        weight_decay=args.weight_decay,
        lambda_ent=args.lambda_ent,
        lambda_var=args.lambda_var,
        use_ema=args.use_ema,
        balanced_sampler=args.balanced_sampler,
        anti_collapse=args.anti_collapse,
        anti_collapse_patience=args.anti_collapse_patience,
        anti_collapse_boost=args.anti_collapse_boost,
        reinit_head_on_collapse=args.reinit_head_on_collapse,
        ema_pause_on_collapse=args.ema_pause_on_collapse,
        clip_grad_norm=args.clip_grad_norm
    )
    
    return model, results

def get_predictions(model, data_loader, device):
    """Get predictions from model"""
    model.eval()
    predictions = []
    probabilities = []
    true_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            
            # Get model output
            if hasattr(model, 'forward'):
                output = model(batch_x)
                if isinstance(output, dict):
                    logits = output.get('logits', output.get('prediction', output))
                else:
                    logits = output
            else:
                logits = model(batch_x)
            
            # Convert to probabilities
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            predictions.append(preds.cpu().numpy())
            probabilities.append(probs.cpu().numpy())
            true_labels.append(batch_y.numpy())
    
    # Concatenate all batches
    predictions = np.concatenate(predictions)
    probabilities = np.concatenate(probabilities)
    true_labels = np.concatenate(true_labels)
    
    return predictions, probabilities, true_labels

def main():
    parser = argparse.ArgumentParser(description='Single MSHT Model with Seed 45')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--out', type=str, default='outputs/37_msht_seed45.txt', help='Output file')
    
    args = parser.parse_args()
    
    print("=== SINGLE MSHT MODEL WITH SEED 45 ===")
    print(f"Output file: {args.out}")
    
    # Load and prepare data
    print("Loading data...")
    X, y = load_data(args.csv, args.labeler)
    # Convert to DataFrame for compatibility
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    df['label'] = y
    sequences, labels, scaler = build_sequences(df, seq_len=45, labeler=args.labeler)
    
    print(f"Data shape: {sequences.shape}, Labels shape: {labels.shape}")
    
    # Split data (same as in ensemble)
    from sklearn.model_selection import train_test_split
    train_X, temp_X, train_y, temp_y = train_test_split(sequences, labels, test_size=0.3, random_state=42)
    val_X, test_X, val_y, test_y = train_test_split(temp_X, temp_y, test_size=0.5, random_state=42)
    
    print(f"Train: {len(train_X)}, Val: {len(val_X)}, Test: {len(test_X)}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_X, train_y, val_X, val_y, test_X, test_y, batch_size=32
    )
    
    # Model parameters (exact configuration from best ensemble results)
    class Args:
        def __init__(self):
            self.input_dim = 88
            self.n_classes = 3
            self.d_model = 32
            self.n_heads = 2
            self.dropout = 0.3
            self.seq_len = 45
            self.lr = 0.001
            self.epochs = 20
            self.patience = 10
            self.label_smoothing = 0.05
            self.ce_class_weights = None
            self.weight_decay = 0.0001
            self.lambda_ent = 0.02
            self.lambda_var = 0.01
            self.use_ema = True
            self.balanced_sampler = True
            self.anti_collapse = True
            self.anti_collapse_patience = 3
            self.anti_collapse_boost = 2.0
            self.reinit_head_on_collapse = True
            self.ema_pause_on_collapse = True
            self.clip_grad_norm = 1.0
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model_args = Args()
    
    # Train model with seed 789 (best individual model)
    seed = 789
    model, results = train_single_model(
        train_loader, val_loader, test_loader, model_args, seed
    )
    
    # Get predictions
    print("Generating predictions...")
    predictions, probabilities, true_labels = get_predictions(
        model, test_loader, model_args.device
    )
    
    # Calculate metrics
    mcc = matthews_corrcoef(true_labels, predictions)
    f1_macro = f1_score(true_labels, predictions, average='macro')
    ba = balanced_accuracy_score(true_labels, predictions)
    accuracy = np.mean(true_labels == predictions)
    
    # Save results
    with open(args.out, 'w') as f:
        f.write("Single MSHT Model with Seed 789 Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Configuration:\n")
        f.write(f"  Seed: {seed}\n")
        f.write(f"  Model Type: Ultra-Simple MSHT\n")
        f.write(f"  Labeler: {args.labeler}\n")
        f.write(f"  Seq Length: {model_args.seq_len}\n")
        f.write(f"  D Model: {model_args.d_model}\n")
        f.write(f"  N Heads: {model_args.n_heads}\n")
        f.write(f"  Dropout: {model_args.dropout}\n")
        f.write(f"  Label Smoothing: {model_args.label_smoothing}\n")
        f.write(f"  Batch Size: 32\n")
        f.write(f"  Learning Rate: {model_args.lr}\n")
        f.write(f"  Epochs: {model_args.epochs}\n")
        f.write(f"  Weight Decay: {model_args.weight_decay}\n")
        f.write(f"  Lambda Entropy: {model_args.lambda_ent}\n")
        f.write(f"  Lambda Variance: {model_args.lambda_var}\n")
        f.write(f"  Use EMA: {model_args.use_ema}\n")
        f.write(f"  Balanced Sampler: {model_args.balanced_sampler}\n")
        f.write(f"  Anti-collapse: {model_args.anti_collapse}\n")
        f.write(f"  Anti-collapse Patience: {model_args.anti_collapse_patience}\n")
        f.write(f"  Anti-collapse Boost: {model_args.anti_collapse_boost}\n")
        f.write(f"  Reinit Head on Collapse: {model_args.reinit_head_on_collapse}\n")
        f.write(f"  EMA Pause on Collapse: {model_args.ema_pause_on_collapse}\n")
        f.write(f"  Clip Grad Norm: {model_args.clip_grad_norm}\n\n")
        
        f.write("Model Performance:\n")
        f.write(f"  MCC: {mcc:.4f}\n")
        f.write(f"  F1 Macro: {f1_macro:.4f}\n")
        f.write(f"  Balanced Accuracy: {ba:.4f}\n")
        f.write(f"  Accuracy: {accuracy:.4f}\n\n")
        
        f.write("Class-wise Performance:\n")
        for i, label in enumerate(['Bearish', 'Neutral', 'Bullish']):
            mask = true_labels == i
            if np.sum(mask) > 0:
                class_acc = np.mean(predictions[mask] == true_labels[mask])
                f.write(f"  {label}: {class_acc:.4f} ({np.sum(mask)} samples)\n")
        
        f.write("\nPrediction Distribution:\n")
        unique, counts = np.unique(predictions, return_counts=True)
        for label, count in zip(unique, counts):
            label_name = ['Bearish', 'Neutral', 'Bullish'][label]
            f.write(f"  {label_name}: {count} ({count/len(predictions)*100:.1f}%)\n")
        
        f.write("\nTrue Label Distribution:\n")
        unique, counts = np.unique(true_labels, return_counts=True)
        for label, count in zip(unique, counts):
            label_name = ['Bearish', 'Neutral', 'Bullish'][label]
            f.write(f"  {label_name}: {count} ({count/len(true_labels)*100:.1f}%)\n")
    
    print(f"\nResults saved to: {args.out}")
    print(f"Performance: MCC={mcc:.4f}, F1={f1_macro:.4f}, BA={ba:.4f}, Acc={accuracy:.4f}")

if __name__ == "__main__":
    main()
