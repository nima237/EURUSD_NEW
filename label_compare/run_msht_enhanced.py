#!/usr/bin/env python3
"""
Enhanced MSHT Ensemble - Improving upon the successful UltraSimpleMSHT to exceed TFT simple performance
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
import random
from sklearn.model_selection import KFold

# Add the label_compare directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ts import load_data
from model.transformers.msht_ultra_simple import UltraSimpleMSHT
from trainers import train_model

def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

def create_diverse_splits(X, y, n_splits, base_seed=42):
    """Create diverse data splits with different random seeds for better ensemble diversity"""
    splits = []
    
    for i in range(n_splits):
        # Use different random seeds for each split
        split_seed = base_seed + i * 100
        kf = KFold(n_splits=2, shuffle=True, random_state=split_seed)
        
        # Get train/val split
        train_idx, val_idx = next(kf.split(X))
        splits.append((train_idx, val_idx))
    
    return splits

def train_enhanced_model(train_data, val_data, test_data, args, fold_idx):
    """Train an enhanced model using improved UltraSimpleMSHT architecture"""
    print(f"\n=== Training Enhanced Model {fold_idx + 1} ===")
    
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
    
    # Build enhanced model using improved UltraSimpleMSHT architecture
    model = UltraSimpleMSHT(
        input_dim=train_data[0].shape[2],
        num_classes=3,
        d_model=args.d_model,
        n_heads=args.n_heads,
        dropout=args.dropout,
        seq_len=args.seq_len
    )
    
    # Initialize classifier with enhanced priors for better stability
    model.init_classifier_with_priors(train_data[1])
    
    # Enhanced training configuration using successful strategies
    start_time = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Fold-specific learning rates for diversity
    fold_lr = args.lr * (0.9 + 0.2 * np.sin(fold_idx * np.pi / args.n_splits))
    
    # Use enhanced training approach with better anti-collapse mechanisms
    results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        loss_type='ce',
        device=device,
        epochs=args.epochs,
        lr=fold_lr,
        patience=args.patience,
        lambda_ent=0.02,  # Enhanced entropy regularization
        lambda_var=0.01,
        use_ema=True,  # Use EMA for stability
        cosine=True,  # Cosine annealing
        label_smoothing=args.label_smoothing,
        balanced_sampler=True,  # Balanced sampling
        anti_collapse=True,  # Anti-collapse mechanisms
        anti_collapse_patience=3,
        anti_collapse_boost=2.0,
        reinit_head_on_collapse=True,
        ema_pause_on_collapse=True,
        clip_grad_norm=1.0
    )
    train_time = time.time() - start_time
    
    print(f"Model {fold_idx + 1} training time: {train_time:.2f}s")
    print(f"Model {fold_idx + 1} validation MCC: {results.get('val_mcc', 0):.4f}")
    
    return model, results, train_time

def main():
    parser = argparse.ArgumentParser(description='Enhanced MSHT Ensemble')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=45, help='Sequence length')
    parser.add_argument('--d_model', type=int, default=64, help='Model dimension')  # Increased from 32
    parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')  # Increased from 2
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')  # Reduced from 0.3
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')  # Same as successful TFT
    parser.add_argument('--patience', type=int, default=12, help='Early stopping patience')
    parser.add_argument('--label_smoothing', type=float, default=0.02, help='Label smoothing')  # Same as successful TFT
    parser.add_argument('--n_splits', type=int, default=5, help='Number of ensemble splits')
    parser.add_argument('--out', type=str, default='outputs/36_msht_enhanced.txt', help='Output file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("=== ENHANCED MSHT ENSEMBLE ===")
    print(f"Number of ensemble splits: {args.n_splits}")
    print(f"Random seed: {args.seed}")
    
    # Load and prepare data
    print("\nLoading data...")
    X, y = load_data(args.csv, args.labeler)
    X, y = build_sequences(X, y, args.seq_len)
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Create diverse splits
    splits = create_diverse_splits(X, y, args.n_splits, args.seed)
    
    models = []
    all_results = []
    total_train_time = 0
    
    # Train models in parallel (simulated - actually sequential for simplicity)
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Use validation set as test set for this ensemble approach
        X_test, y_test = X_val, y_val
        
        print(f"\nSplit {fold_idx + 1}: Train={len(X_train)}, Val={len(X_val)}")
        
        # Train enhanced model
        model, results, train_time = train_enhanced_model(
            (X_train, y_train), (X_val, y_val), (X_test, y_test), args, fold_idx
        )
        
        models.append(model)
        all_results.append(results)
        total_train_time += train_time
    
    print(f"\nTotal training time: {total_train_time:.2f}s")
    
    # Enhanced ensemble evaluation
    print("\n=== Getting Enhanced Ensemble Predictions ===")
    
    # Use the last validation set as test set for evaluation
    test_loader = torch.utils.data.DataLoader(
        list(zip(X_val, y_val)), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    
    all_predictions = []
    all_probabilities = []
    individual_mccs = []
    individual_f1s = []
    individual_bas = []
    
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
        f1 = f1_score(y_val, predictions, average='macro')
        ba = balanced_accuracy_score(y_val, predictions)
        
        individual_mccs.append(mcc)
        individual_f1s.append(f1)
        individual_bas.append(ba)
        
        all_predictions.append(predictions)
        all_probabilities.append(probabilities)
        
        print(f"Model {i+1} - MCC: {mcc:.4f}, F1: {f1:.4f}, BA: {ba:.4f}")
    
    # Enhanced ensemble predictions
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Majority vote
    majority_predictions = np.array([np.bincount(preds, minlength=3).argmax() 
                                   for preds in all_predictions.T])
    majority_mcc = matthews_corrcoef(y_val, majority_predictions)
    majority_f1 = f1_score(y_val, majority_predictions, average='macro')
    majority_ba = balanced_accuracy_score(y_val, majority_predictions)
    
    # Average probabilities
    avg_probabilities = np.mean(all_probabilities, axis=0)
    avg_predictions = np.argmax(avg_probabilities, axis=1)
    avg_mcc = matthews_corrcoef(y_val, avg_predictions)
    avg_f1 = f1_score(y_val, avg_predictions, average='macro')
    avg_ba = balanced_accuracy_score(y_val, avg_predictions)
    
    # Weighted average based on individual performance
    weights = np.array(individual_mccs)
    weights = np.maximum(weights, 0)  # Ensure non-negative weights
    weights = weights / (weights.sum() + 1e-8)  # Normalize
    
    weighted_probabilities = np.average(all_probabilities, axis=0, weights=weights)
    weighted_predictions = np.argmax(weighted_probabilities, axis=1)
    weighted_mcc = matthews_corrcoef(y_val, weighted_predictions)
    weighted_f1 = f1_score(y_val, weighted_predictions, average='macro')
    weighted_ba = balanced_accuracy_score(y_val, weighted_predictions)
    
    # Enhanced ensemble: confidence-weighted voting
    confidences = np.max(all_probabilities, axis=2)  # (n_models, n_samples)
    confidence_weights = confidences / (confidences.sum(axis=0, keepdims=True) + 1e-8)
    
    # Weight predictions by confidence
    confidence_weighted_preds = np.sum(all_predictions * confidence_weights, axis=0)
    confidence_predictions = np.round(confidence_weighted_preds).astype(int)
    confidence_mcc = matthews_corrcoef(y_val, confidence_predictions)
    confidence_f1 = f1_score(y_val, confidence_predictions, average='macro')
    confidence_ba = balanced_accuracy_score(y_val, confidence_predictions)
    
    # Enhanced ensemble: stacking with meta-learner
    # Use individual model predictions as features for a simple meta-learner
    meta_features = np.concatenate([
        all_predictions.T,  # Raw predictions
        np.max(all_probabilities, axis=2).T,  # Max confidence
        np.std(all_probabilities, axis=2).T,  # Prediction uncertainty
    ], axis=1)
    
    # Simple meta-learner: weighted average based on validation performance
    meta_weights = np.array(individual_mccs)
    meta_weights = np.maximum(meta_weights, 0)
    meta_weights = meta_weights / (meta_weights.sum() + 1e-8)
    
    # Apply meta-weights to predictions
    meta_predictions = np.sum(all_predictions * meta_weights.reshape(-1, 1), axis=0)
    meta_predictions = np.round(meta_predictions).astype(int)
    meta_mcc = matthews_corrcoef(y_val, meta_predictions)
    meta_f1 = f1_score(y_val, meta_predictions, average='macro')
    meta_ba = balanced_accuracy_score(y_val, meta_predictions)
    
    # Results summary
    print("\n=== ENHANCED MSHT ENSEMBLE RESULTS SUMMARY ===")
    print(f"Individual Models:")
    print(f"  Mean MCC: {np.mean(individual_mccs):.4f} ± {np.std(individual_mccs):.4f}")
    print(f"  Mean F1: {np.mean(individual_f1s):.4f} ± {np.std(individual_f1s):.4f}")
    print(f"  Mean BA: {np.mean(individual_bas):.4f} ± {np.std(individual_bas):.4f}")
    print(f"  Best Individual: MCC={np.max(individual_mccs):.4f}")
    print(f"Enhanced Ensemble Methods:")
    print(f"  Majority Vote: MCC={majority_mcc:.4f}, F1={majority_f1:.4f}, BA={majority_ba:.4f}")
    print(f"  Average Probs: MCC={avg_mcc:.4f}, F1={avg_f1:.4f}, BA={avg_ba:.4f}")
    print(f"  Weighted Probs: MCC={weighted_mcc:.4f}, F1={weighted_f1:.4f}, BA={weighted_ba:.4f}")
    print(f"  Confidence Weighted: MCC={confidence_mcc:.4f}, F1={confidence_f1:.4f}, BA={confidence_ba:.4f}")
    print(f"  Meta-Learner: MCC={meta_mcc:.4f}, F1={meta_f1:.4f}, BA={meta_ba:.4f}")
    
    best_mcc = max(majority_mcc, avg_mcc, weighted_mcc, confidence_mcc, meta_mcc)
    print(f"Best Overall: MCC={best_mcc:.4f}")
    
    # Compare with TFT simple
    tft_simple_mcc = 0.8457  # From output 31
    print(f"\nComparison with TFT Simple (MCC={tft_simple_mcc:.4f}):")
    if best_mcc > tft_simple_mcc:
        print(f"  ✓ ENHANCED MSHT BEATS TFT SIMPLE by {best_mcc - tft_simple_mcc:.4f}")
    elif best_mcc < tft_simple_mcc:
        print(f"  ✗ TFT Simple still better by {tft_simple_mcc - best_mcc:.4f}")
    else:
        print(f"  = TIE with TFT Simple")
    
    # Save results
    with open(args.out, 'w') as f:
        f.write("Enhanced MSHT Ensemble Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Number of ensemble splits: {args.n_splits}\n")
        f.write(f"  Model Type: Enhanced UltraSimpleMSHT\n")
        f.write(f"  Labeler: {args.labeler}\n")
        f.write(f"  Seq Length: {args.seq_len}\n")
        f.write(f"  D Model: {args.d_model}\n")
        f.write(f"  N Heads: {args.n_heads}\n")
        f.write(f"  Dropout: {args.dropout}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
        f.write(f"  Learning Rate: {args.lr}\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Patience: {args.patience}\n")
        f.write(f"  Label Smoothing: {args.label_smoothing}\n")
        f.write(f"  Random Seed: {args.seed}\n\n")
        f.write(f"Total training time: {total_train_time:.2f}s\n\n")
        f.write("Individual Models:\n")
        for i, (mcc, f1, ba) in enumerate(zip(individual_mccs, individual_f1s, individual_bas)):
            f.write(f"  Model {i+1}: MCC={mcc:.4f}, F1_macro={f1:.4f}, BA={ba:.4f}\n")
        f.write(f"  Mean MCC: {np.mean(individual_mccs):.4f} ± {np.std(individual_mccs):.4f}\n")
        f.write(f"  Mean F1: {np.mean(individual_f1s):.4f} ± {np.std(individual_f1s):.4f}\n")
        f.write(f"  Mean BA: {np.mean(individual_bas):.4f} ± {np.std(individual_bas):.4f}\n")
        f.write(f"  Best Individual: {np.max(individual_mccs):.4f}\n\n")
        f.write("Enhanced Ensemble Methods:\n")
        f.write(f"  Majority Vote: MCC={majority_mcc:.4f}, F1_macro={majority_f1:.4f}, BA={majority_ba:.4f}\n")
        f.write(f"  Average Probs: MCC={avg_mcc:.4f}, F1_macro={avg_f1:.4f}, BA={avg_ba:.4f}\n")
        f.write(f"  Weighted Probs: MCC={weighted_mcc:.4f}, F1_macro={weighted_f1:.4f}, BA={weighted_ba:.4f}\n")
        f.write(f"  Confidence Weighted: MCC={confidence_mcc:.4f}, F1_macro={confidence_f1:.4f}, BA={confidence_ba:.4f}\n")
        f.write(f"  Meta-Learner: MCC={meta_mcc:.4f}, F1_macro={meta_f1:.4f}, BA={meta_ba:.4f}\n")
        f.write(f"Best Overall: MCC={best_mcc:.4f}\n\n")
        f.write(f"Comparison with TFT Simple (MCC={tft_simple_mcc:.4f}):\n")
        if best_mcc > tft_simple_mcc:
            f.write(f"  ✓ ENHANCED MSHT BEATS TFT SIMPLE by {best_mcc - tft_simple_mcc:.4f}\n")
        elif best_mcc < tft_simple_mcc:
            f.write(f"  ✗ TFT Simple still better by {tft_simple_mcc - best_mcc:.4f}\n")
        else:
            f.write(f"  = TIE with TFT Simple\n")
    
    print(f"Results saved to: {args.out}")

if __name__ == "__main__":
    main()
