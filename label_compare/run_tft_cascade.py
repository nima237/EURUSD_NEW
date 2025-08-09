#!/usr/bin/env python3
"""
TFT Cascade Ensemble - Train TFT models in a cascade where each model uses predictions from previous models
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

def create_cascade_features(X, previous_predictions, previous_probabilities):
    """Create enhanced features by concatenating original features with previous model outputs"""
    if previous_predictions is None:
        return X
    
    # Reshape predictions and probabilities to match sequence length
    cascade_features = []
    
    for i in range(len(X)):
        # Original features
        original_seq = X[i]  # Shape: (seq_len, feature_dim)
        
        # Previous model outputs (use the last timestep's prediction)
        if i < len(previous_predictions):
            pred = previous_predictions[i]
            probs = previous_probabilities[i]
        else:
            # For sequences beyond available predictions, use zeros
            pred = 0
            probs = np.array([1.0, 0.0, 0.0])
        
        # Create cascade features: one-hot encoded prediction + probabilities
        pred_onehot = np.zeros(3)
        pred_onehot[pred] = 1.0
        
        # Broadcast to match sequence length
        pred_onehot_broadcast = np.tile(pred_onehot, (original_seq.shape[0], 1))  # Shape: (seq_len, 3)
        probs_broadcast = np.tile(probs, (original_seq.shape[0], 1))  # Shape: (seq_len, 3)
        
        # Concatenate: [original_features, one_hot_prediction, probabilities]
        # original_seq: (seq_len, feature_dim)
        # pred_onehot_broadcast: (seq_len, 3)
        # probs_broadcast: (seq_len, 3)
        cascade_feature = np.concatenate([original_seq, pred_onehot_broadcast, probs_broadcast], axis=1)
        cascade_features.append(cascade_feature)
    
    return np.array(cascade_features, dtype=np.float32)

def train_cascade_model(train_data, val_data, test_data, args, stage_idx, previous_predictions=None, previous_probabilities=None):
    """Train a single TFT model in the cascade"""
    print(f"\n=== Training Cascade TFT Model {stage_idx + 1} ===")
    
    # Create cascade features
    X_train_cascade = create_cascade_features(train_data[0], previous_predictions, previous_probabilities)
    X_val_cascade = create_cascade_features(val_data[0], previous_predictions, previous_probabilities)
    X_test_cascade = create_cascade_features(test_data[0], previous_predictions, previous_probabilities)
    
    print(f"Original feature dim: {train_data[0].shape[2]}")
    print(f"Cascade feature dim: {X_train_cascade.shape[2]}")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        list(zip(X_train_cascade, train_data[1])), 
        batch_size=args.batch_size, 
        shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        list(zip(X_val_cascade, val_data[1])), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        list(zip(X_test_cascade, test_data[1])), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    
    # Build model with cascade features
    model = TFTModel(
        input_dim=X_train_cascade.shape[2],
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
    
    print(f"Stage {stage_idx + 1} training time: {train_time:.2f}s")
    print(f"Stage {stage_idx + 1} validation MCC: {results.get('val_mcc', 0):.4f}")
    
    return model, results, train_time, X_test_cascade

def main():
    parser = argparse.ArgumentParser(description='TFT Cascade Ensemble')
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
    parser.add_argument('--n_stages', type=int, default=3, help='Number of cascade stages')
    parser.add_argument('--out', type=str, default='outputs/tft_cascade_results.txt', help='Output file')
    
    args = parser.parse_args()
    
    print("=== TFT CASCADE ENSEMBLE ===")
    print(f"Number of cascade stages: {args.n_stages}")
    
    # Load and prepare data
    print("\nLoading data...")
    X, y = load_data(args.csv, args.labeler)
    X, y = build_sequences(X, y, args.seq_len)
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Split data (80% train, 10% val, 10% test)
    split_idx = int(0.8 * len(X))
    val_split_idx = int(0.9 * len(X))
    
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:val_split_idx], y[split_idx:val_split_idx]
    X_test, y_test = X[val_split_idx:], y[val_split_idx:]
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    models = []
    all_results = []
    total_train_time = 0
    
    # Cascade training
    previous_predictions = None
    previous_probabilities = None
    
    for stage_idx in range(args.n_stages):
        print(f"\n{'='*20} CASCADE STAGE {stage_idx + 1} {'='*20}")
        
        # Train model in cascade
        model, results, train_time, X_test_cascade = train_cascade_model(
            (X_train, y_train), (X_val, y_val), (X_test, y_test), 
            args, stage_idx, previous_predictions, previous_probabilities
        )
        
        models.append(model)
        all_results.append(results)
        total_train_time += train_time
        
        # Get predictions for next stage
        model.eval()
        predictions = []
        probabilities = []
        
        test_loader = torch.utils.data.DataLoader(
            list(zip(X_test_cascade, y_test)), 
            batch_size=args.batch_size, 
            shuffle=False
        )
        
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
        
        previous_predictions = np.array(predictions)
        previous_probabilities = np.array(probabilities)
        
        # Calculate stage performance
        mcc = matthews_corrcoef(y_test, previous_predictions)
        print(f"Stage {stage_idx + 1} Test MCC: {mcc:.4f}")
    
    print(f"\nTotal training time: {total_train_time:.2f}s")
    
    # Final ensemble evaluation
    print("\n=== Getting Cascade Ensemble Predictions ===")
    
    # Get predictions from all stages
    all_stage_predictions = []
    all_stage_probabilities = []
    stage_mccs = []
    
    # Reset for final evaluation
    previous_predictions = None
    previous_probabilities = None
    
    for stage_idx in range(args.n_stages):
        # Create cascade features
        X_test_cascade = create_cascade_features(X_test, previous_predictions, previous_probabilities)
        
        # Get predictions
        model = models[stage_idx]
        model.eval()
        
        test_loader = torch.utils.data.DataLoader(
            list(zip(X_test_cascade, y_test)), 
            batch_size=args.batch_size, 
            shuffle=False
        )
        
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
        
        # Calculate stage performance
        mcc = matthews_corrcoef(y_test, predictions)
        stage_mccs.append(mcc)
        
        all_stage_predictions.append(predictions)
        all_stage_probabilities.append(probabilities)
        
        # Update for next stage
        previous_predictions = predictions
        previous_probabilities = probabilities
        
        print(f"Stage {stage_idx + 1} MCC: {mcc:.4f}")
    
    # Cascade ensemble predictions
    all_stage_predictions = np.array(all_stage_predictions)
    all_stage_probabilities = np.array(all_stage_probabilities)
    
    # Final stage prediction (last model in cascade)
    final_predictions = all_stage_predictions[-1]
    final_mcc = matthews_corrcoef(y_test, final_predictions)
    
    # Average all stages
    avg_predictions = np.mean(all_stage_predictions, axis=0)
    avg_predictions = np.round(avg_predictions).astype(int)
    avg_mcc = matthews_corrcoef(y_test, avg_predictions)
    
    # Weighted average (later stages get more weight)
    weights = np.array([i+1 for i in range(args.n_stages)])
    weights = weights / weights.sum()
    weighted_predictions = np.average(all_stage_predictions, axis=0, weights=weights)
    weighted_predictions = np.round(weighted_predictions).astype(int)
    weighted_mcc = matthews_corrcoef(y_test, weighted_predictions)
    
    # Results summary
    print("\n=== TFT CASCADE ENSEMBLE RESULTS SUMMARY ===")
    print(f"Individual Stages:")
    for i, mcc in enumerate(stage_mccs):
        print(f"  Stage {i+1}: MCC={mcc:.4f}")
    print(f"  Mean MCC: {np.mean(stage_mccs):.4f} ± {np.std(stage_mccs):.4f}")
    print(f"  Best Stage: {np.max(stage_mccs):.4f}")
    print(f"Cascade Ensemble Methods:")
    print(f"  Final Stage: MCC={final_mcc:.4f}")
    print(f"  Average Stages: MCC={avg_mcc:.4f}")
    print(f"  Weighted Average: MCC={weighted_mcc:.4f}")
    print(f"Best Overall: MCC={max(final_mcc, avg_mcc, weighted_mcc):.4f}")
    
    # Save results
    with open(args.out, 'w') as f:
        f.write("TFT Cascade Ensemble Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of cascade stages: {args.n_stages}\n")
        f.write(f"Total training time: {total_train_time:.2f}s\n\n")
        f.write("Individual Stages:\n")
        for i, mcc in enumerate(stage_mccs):
            f.write(f"  Stage {i+1}: MCC={mcc:.4f}\n")
        f.write(f"  Mean MCC: {np.mean(stage_mccs):.4f} ± {np.std(stage_mccs):.4f}\n")
        f.write(f"  Best Stage: {np.max(stage_mccs):.4f}\n\n")
        f.write("Cascade Ensemble Methods:\n")
        f.write(f"  Final Stage: MCC={final_mcc:.4f}\n")
        f.write(f"  Average Stages: MCC={avg_mcc:.4f}\n")
        f.write(f"  Weighted Average: MCC={weighted_mcc:.4f}\n")
        f.write(f"Best Overall: MCC={max(final_mcc, avg_mcc, weighted_mcc):.4f}\n")
    
    print(f"Results saved to: {args.out}")

if __name__ == "__main__":
    main() 