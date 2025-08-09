#!/usr/bin/env python3
"""
TFT Parallel Ensemble - Train multiple TFT models on different data splits simultaneously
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
from sklearn.model_selection import KFold

# Add the label_compare directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ts import load_data
from model.transformers.tft import TFTModel
from trainers import train_model

def build_sequences(X, y, seq_len):
    """Build sequences from features and labels"""
    # Get features and labels
    features = X.values
    labels = y.values
    
    # Build sequences
    X_seq, y_seq = [], []
    for i in range(len(features) - seq_len + 1):
        X_seq.append(features[i:i+seq_len])
        y_seq.append(labels[i+seq_len-1])
    
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.int64)

def train_parallel_model(train_data, val_data, test_data, args, fold_idx):
    """Train a single TFT model for parallel ensemble"""
    print(f"\n=== Training Parallel TFT Model {fold_idx + 1} ===")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        list(zip(train_data[0], train_data[1])), 
        batch_size=args.batch_size, 
        shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        list(zip(val_data[0], val_data[1])), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        list(zip(test_data[0], test_data[1])), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    
    # Build model
    model = TFTModel(
        input_dim=train_data[0].shape[2],
        num_classes=3,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        seq_len=args.seq_len
    )
    
    # Train model
    start_time = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        loss_type='ce',
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        lambda_ent=0.01,
        lambda_var=0.01
    )
    train_time = time.time() - start_time
    
    print(f"Model {fold_idx + 1} training time: {train_time:.2f}s")
    print(f"Model {fold_idx + 1} validation MCC: {results.get('val_mcc', 0):.4f}")
    
    return model, results, train_time

def main():
    parser = argparse.ArgumentParser(description='TFT Parallel Ensemble')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=45, help='Sequence length')
    parser.add_argument('--d_model', type=int, default=64, help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=2, help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--n_splits', type=int, default=5, help='Number of parallel splits')
    parser.add_argument('--out', type=str, default='outputs/tft_parallel_results.txt', help='Output file')
    
    args = parser.parse_args()
    
    print("=== TFT PARALLEL ENSEMBLE ===")
    print(f"Number of parallel splits: {args.n_splits}")
    
    # Load and prepare data
    print("\nLoading data...")
    X, y = load_data(args.csv, args.labeler)
    X, y = build_sequences(X, y, args.seq_len)
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Create parallel splits (different random seeds for diversity)
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    
    models = []
    all_results = []
    total_train_time = 0
    
    # Train models in parallel (simulated - actually sequential for simplicity)
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Use test set as validation for this parallel approach
        X_test, y_test = X_val, y_val
        
        # Train model
        model, results, train_time = train_parallel_model(
            (X_train, y_train), (X_val, y_val), (X_test, y_test), args, fold_idx
        )
        
        models.append(model)
        all_results.append(results)
        total_train_time += train_time
    
    print(f"\nTotal training time: {total_train_time:.2f}s")
    
    # Get ensemble predictions
    print("\n=== Getting Parallel Ensemble Predictions ===")
    
    # Use the last validation set as test set for evaluation
    test_loader = torch.utils.data.DataLoader(
        list(zip(X_val, y_val)), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    
    all_predictions = []
    all_probabilities = []
    individual_mccs = []
    
    for i, model in enumerate(models):
        model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                outputs = model(batch_x)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        
        # Calculate individual model performance
        mcc = matthews_corrcoef(y_val, predictions)
        individual_mccs.append(mcc)
        
        all_predictions.append(predictions)
        all_probabilities.append(probabilities)
        
        print(f"Model {i+1} MCC: {mcc:.4f}")
    
    # Ensemble predictions
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Majority vote
    majority_predictions = np.array([np.bincount(preds, minlength=3).argmax() 
                                   for preds in all_predictions.T])
    majority_mcc = matthews_corrcoef(y_val, majority_predictions)
    
    # Average probabilities
    avg_probabilities = np.mean(all_probabilities, axis=0)
    avg_predictions = np.argmax(avg_probabilities, axis=1)
    avg_mcc = matthews_corrcoef(y_val, avg_predictions)
    
    # Results summary
    print("\n=== TFT PARALLEL ENSEMBLE RESULTS SUMMARY ===")
    print(f"Individual Models:")
    print(f"  Mean MCC: {np.mean(individual_mccs):.4f} ± {np.std(individual_mccs):.4f}")
    print(f"  Best Individual: {np.max(individual_mccs):.4f}")
    print(f"Parallel Ensemble Methods:")
    print(f"  Majority Vote: MCC={majority_mcc:.4f}")
    print(f"  Average Probs: MCC={avg_mcc:.4f}")
    print(f"Best Overall: MCC={max(majority_mcc, avg_mcc):.4f}")
    
    # Save results
    with open(args.out, 'w') as f:
        f.write("TFT Parallel Ensemble Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of parallel splits: {args.n_splits}\n")
        f.write(f"Total training time: {total_train_time:.2f}s\n\n")
        f.write("Individual Models:\n")
        for i, mcc in enumerate(individual_mccs):
            f.write(f"  Model {i+1}: MCC={mcc:.4f}\n")
        f.write(f"  Mean MCC: {np.mean(individual_mccs):.4f} ± {np.std(individual_mccs):.4f}\n")
        f.write(f"  Best Individual: {np.max(individual_mccs):.4f}\n\n")
        f.write("Parallel Ensemble Methods:\n")
        f.write(f"  Majority Vote: MCC={majority_mcc:.4f}\n")
        f.write(f"  Average Probs: MCC={avg_mcc:.4f}\n")
        f.write(f"Best Overall: MCC={max(majority_mcc, avg_mcc):.4f}\n")
    
    print(f"Results saved to: {args.out}")

if __name__ == "__main__":
    main() 