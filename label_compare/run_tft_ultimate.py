#!/usr/bin/env python3
"""
Ultimate TFT Ensemble - Combining successful SimpleTFTModel with advanced ensemble strategies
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
from model.transformers.tft_simple import SimpleTFTModel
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

def train_ultimate_model(train_data, val_data, test_data, args, fold_idx):
    """Train an ultimate model using successful SimpleTFTModel architecture"""
    print(f"\n=== Training Ultimate Model {fold_idx + 1} ===")
    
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
    
    # Build ultimate model using successful SimpleTFTModel architecture
    model = SimpleTFTModel(
        input_dim=train_data[0].shape[2],
        num_classes=3,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        seq_len=args.seq_len
    )
    
    # Initialize classifier with priors for better stability (key to success)
    model.init_classifier_with_priors(train_data[1])
    
    # Ultimate training configuration using successful strategies
    start_time = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Fold-specific learning rates for diversity
    fold_lr = args.lr * (0.9 + 0.2 * np.sin(fold_idx * np.pi / args.n_splits))
    
    # Use the same training approach as the successful SimpleTFTModel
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
        label_smoothing=args.label_smoothing,
        ce_class_weights=args.ce_class_weights
    )
    train_time = time.time() - start_time
    
    print(f"Model {fold_idx + 1} training time: {train_time:.2f}s")
    print(f"Model {fold_idx + 1} validation MCC: {results.get('val_mcc', 0):.4f}")
    
    return model, results, train_time

def create_cascade_features(X, previous_predictions, previous_probabilities, stage_idx):
    """Create cascade features from previous model outputs"""
    if previous_predictions is None:
        return X
    
    # Simple cascade features: concatenate predictions and probabilities
    cascade_features = []
    
    for i in range(len(X)):
        # Original features
        original_seq = X[i]  # Shape: (seq_len, feature_dim)
        
        # Previous model outputs
        if i < len(previous_predictions):
            pred = previous_predictions[i]
            probs = previous_probabilities[i]
        else:
            pred = 0
            probs = np.array([1.0, 0.0, 0.0])
        
        # Create cascade features
        # 1. One-hot encoded prediction
        pred_onehot = np.zeros(3)
        pred_onehot[pred] = 1.0
        
        # 2. Probability features
        prob_features = probs
        
        # 3. Stage indicator
        stage_feature = np.array([stage_idx / 10.0])  # Normalized stage
        
        # 4. Confidence feature
        confidence = np.max(probs)
        confidence_feature = np.array([confidence])
        
        # Combine all cascade features
        cascade_feat = np.concatenate([
            pred_onehot,      # 3 features
            prob_features,    # 3 features  
            stage_feature,    # 1 feature
            confidence_feature  # 1 feature
        ])  # Total: 8 features
        
        # Repeat cascade features for each timestep
        cascade_feat_expanded = np.tile(cascade_feat, (original_seq.shape[0], 1))
        
        # Concatenate with original features
        enhanced_seq = np.concatenate([original_seq, cascade_feat_expanded], axis=1)
        cascade_features.append(enhanced_seq)
    
    return np.array(cascade_features, dtype=np.float32)

def main():
    parser = argparse.ArgumentParser(description='Ultimate TFT Ensemble')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=45, help='Sequence length')
    parser.add_argument('--d_model', type=int, default=128, help='Model dimension')  # Same as successful TFT
    parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')  # Same as successful TFT
    parser.add_argument('--n_layers', type=int, default=2, help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')  # Same as successful TFT
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')  # Same as successful TFT
    parser.add_argument('--patience', type=int, default=12, help='Early stopping patience')
    parser.add_argument('--label_smoothing', type=float, default=0.02, help='Label smoothing')  # Same as successful TFT
    parser.add_argument('--ce_class_weights', type=str, default='auto', help='Class weights')
    parser.add_argument('--n_splits', type=int, default=5, help='Number of ensemble splits')
    parser.add_argument('--n_cascade_stages', type=int, default=3, help='Number of cascade stages')
    parser.add_argument('--out', type=str, default='outputs/36_tft_ultimate.txt', help='Output file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("=== ULTIMATE TFT ENSEMBLE ===")
    print(f"Number of ensemble splits: {args.n_splits}")
    print(f"Number of cascade stages: {args.n_cascade_stages}")
    print(f"Random seed: {args.seed}")
    
    # Load and prepare data
    print("\nLoading data...")
    X, y = load_data(args.csv, args.labeler)
    X, y = build_sequences(X, y, args.seq_len)
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Create diverse splits
    splits = create_diverse_splits(X, y, args.n_splits, args.seed)
    
    # === PARALLEL ENSEMBLE ===
    print("\n=== TRAINING PARALLEL ENSEMBLE ===")
    parallel_models = []
    parallel_results = []
    parallel_train_time = 0
    
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Use validation set as test set for this ensemble approach
        X_test, y_test = X_val, y_val
        
        print(f"\nSplit {fold_idx + 1}: Train={len(X_train)}, Val={len(X_val)}")
        
        # Train ultimate model
        model, results, train_time = train_ultimate_model(
            (X_train, y_train), (X_val, y_val), (X_test, y_test), args, fold_idx
        )
        
        parallel_models.append(model)
        parallel_results.append(results)
        parallel_train_time += train_time
    
    # === CASCADE ENSEMBLE ===
    print("\n=== TRAINING CASCADE ENSEMBLE ===")
    cascade_models = []
    cascade_results = []
    cascade_train_time = 0
    
    # Use the first split for cascade
    train_idx, val_idx = splits[0]
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    X_test, y_test = X_val, y_val
    
    # Cascade training
    previous_predictions = None
    previous_probabilities = None
    
    for stage in range(args.n_cascade_stages):
        print(f"\n=== Cascade Stage {stage + 1} ===")
        
        # Create cascade features
        if stage > 0:
            X_train_cascade = create_cascade_features(X_train, previous_predictions, previous_probabilities, stage)
            X_val_cascade = create_cascade_features(X_val, previous_predictions, previous_probabilities, stage)
            X_test_cascade = create_cascade_features(X_test, previous_predictions, previous_probabilities, stage)
        else:
            X_train_cascade, X_val_cascade, X_test_cascade = X_train, X_val, X_test
        
        # Train cascade model
        model, results, train_time = train_ultimate_model(
            (X_train_cascade, y_train), (X_val_cascade, y_val), (X_test_cascade, y_test), args, stage
        )
        
        cascade_models.append(model)
        cascade_results.append(results)
        cascade_train_time += train_time
        
        # Get predictions for next stage
        model.eval()
        predictions = []
        probabilities = []
        
        test_loader = torch.utils.data.DataLoader(
            list(zip(X_test_cascade, y_test)), 
            batch_size=args.batch_size, 
            shuffle=False
        )
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                outputs = model(batch_x.to(device))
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
    
    print(f"\nTotal training time - Parallel: {parallel_train_time:.2f}s, Cascade: {cascade_train_time:.2f}s")
    
    # === EVALUATION ===
    print("\n=== EVALUATING ULTIMATE ENSEMBLES ===")
    
    # Use the last validation set as test set for evaluation
    test_loader = torch.utils.data.DataLoader(
        list(zip(X_val, y_val)), 
        batch_size=args.batch_size, 
        shuffle=False
    )
    
    # Parallel ensemble evaluation
    print("\n--- Parallel Ensemble Evaluation ---")
    parallel_predictions = []
    parallel_probabilities = []
    parallel_individual_mccs = []
    parallel_individual_f1s = []
    parallel_individual_bas = []
    
    for i, model in enumerate(parallel_models):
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
        
        parallel_individual_mccs.append(mcc)
        parallel_individual_f1s.append(f1)
        parallel_individual_bas.append(ba)
        
        parallel_predictions.append(predictions)
        parallel_probabilities.append(probabilities)
        
        print(f"Parallel Model {i+1} - MCC: {mcc:.4f}, F1: {f1:.4f}, BA: {ba:.4f}")
    
    # Cascade ensemble evaluation
    print("\n--- Cascade Ensemble Evaluation ---")
    cascade_predictions = []
    cascade_probabilities = []
    cascade_individual_mccs = []
    cascade_individual_f1s = []
    cascade_individual_bas = []
    
    for i, model in enumerate(cascade_models):
        model.eval()
        predictions = []
        probabilities = []
        
        # Create cascade features for evaluation
        if i > 0:
            X_val_cascade = create_cascade_features(X_val, cascade_predictions[-1], cascade_probabilities[-1], i)
        else:
            X_val_cascade = X_val
        
        test_loader = torch.utils.data.DataLoader(
            list(zip(X_val_cascade, y_val)), 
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
        
        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        
        # Calculate individual model performance
        mcc = matthews_corrcoef(y_val, predictions)
        f1 = f1_score(y_val, predictions, average='macro')
        ba = balanced_accuracy_score(y_val, predictions)
        
        cascade_individual_mccs.append(mcc)
        cascade_individual_f1s.append(f1)
        cascade_individual_bas.append(ba)
        
        cascade_predictions.append(predictions)
        cascade_probabilities.append(probabilities)
        
        print(f"Cascade Stage {i+1} - MCC: {mcc:.4f}, F1: {f1:.4f}, BA: {ba:.4f}")
    
    # === ENSEMBLE METHODS ===
    print("\n--- Ensemble Methods ---")
    
    # Parallel ensemble methods
    parallel_predictions = np.array(parallel_predictions)
    parallel_probabilities = np.array(parallel_probabilities)
    
    # Majority vote
    majority_predictions = np.array([np.bincount(preds, minlength=3).argmax() 
                                   for preds in parallel_predictions.T])
    majority_mcc = matthews_corrcoef(y_val, majority_predictions)
    majority_f1 = f1_score(y_val, majority_predictions, average='macro')
    majority_ba = balanced_accuracy_score(y_val, majority_predictions)
    
    # Average probabilities
    avg_probabilities = np.mean(parallel_probabilities, axis=0)
    avg_predictions = np.argmax(avg_probabilities, axis=1)
    avg_mcc = matthews_corrcoef(y_val, avg_predictions)
    avg_f1 = f1_score(y_val, avg_predictions, average='macro')
    avg_ba = balanced_accuracy_score(y_val, avg_predictions)
    
    # Weighted average based on individual performance
    weights = np.array(parallel_individual_mccs)
    weights = np.maximum(weights, 0)  # Ensure non-negative weights
    weights = weights / (weights.sum() + 1e-8)  # Normalize
    
    weighted_probabilities = np.average(parallel_probabilities, axis=0, weights=weights)
    weighted_predictions = np.argmax(weighted_probabilities, axis=1)
    weighted_mcc = matthews_corrcoef(y_val, weighted_predictions)
    weighted_f1 = f1_score(y_val, weighted_predictions, average='macro')
    weighted_ba = balanced_accuracy_score(y_val, weighted_predictions)
    
    # Cascade ensemble methods
    cascade_predictions = np.array(cascade_predictions)
    cascade_probabilities = np.array(cascade_probabilities)
    
    # Final stage
    final_stage_mcc = cascade_individual_mccs[-1]
    final_stage_f1 = cascade_individual_f1s[-1]
    final_stage_ba = cascade_individual_bas[-1]
    
    # Average all stages
    avg_stage_probabilities = np.mean(cascade_probabilities, axis=0)
    avg_stage_predictions = np.argmax(avg_stage_probabilities, axis=1)
    avg_stage_mcc = matthews_corrcoef(y_val, avg_stage_predictions)
    avg_stage_f1 = f1_score(y_val, avg_stage_predictions, average='macro')
    avg_stage_ba = balanced_accuracy_score(y_val, avg_stage_predictions)
    
    # Results summary
    print("\n=== ULTIMATE TFT ENSEMBLE RESULTS SUMMARY ===")
    print(f"Parallel Ensemble:")
    print(f"  Individual Models - Mean MCC: {np.mean(parallel_individual_mccs):.4f} ± {np.std(parallel_individual_mccs):.4f}")
    print(f"  Majority Vote: MCC={majority_mcc:.4f}, F1={majority_f1:.4f}, BA={majority_ba:.4f}")
    print(f"  Average Probs: MCC={avg_mcc:.4f}, F1={avg_f1:.4f}, BA={avg_ba:.4f}")
    print(f"  Weighted Probs: MCC={weighted_mcc:.4f}, F1={weighted_f1:.4f}, BA={weighted_ba:.4f}")
    
    print(f"\nCascade Ensemble:")
    print(f"  Individual Stages - Mean MCC: {np.mean(cascade_individual_mccs):.4f} ± {np.std(cascade_individual_mccs):.4f}")
    print(f"  Final Stage: MCC={final_stage_mcc:.4f}, F1={final_stage_f1:.4f}, BA={final_stage_ba:.4f}")
    print(f"  Average Stages: MCC={avg_stage_mcc:.4f}, F1={avg_stage_f1:.4f}, BA={avg_stage_ba:.4f}")
    
    best_parallel = max(majority_mcc, avg_mcc, weighted_mcc)
    best_cascade = max(final_stage_mcc, avg_stage_mcc)
    best_overall = max(best_parallel, best_cascade)
    
    print(f"\nBest Parallel: MCC={best_parallel:.4f}")
    print(f"Best Cascade: MCC={best_cascade:.4f}")
    print(f"Best Overall: MCC={best_overall:.4f}")
    
    # Save results
    with open(args.out, 'w') as f:
        f.write("Ultimate TFT Ensemble Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Number of parallel splits: {args.n_splits}\n")
        f.write(f"  Number of cascade stages: {args.n_cascade_stages}\n")
        f.write(f"  Model Type: SimpleTFTModel (Successful Architecture)\n")
        f.write(f"  Labeler: {args.labeler}\n")
        f.write(f"  Seq Length: {args.seq_len}\n")
        f.write(f"  D Model: {args.d_model}\n")
        f.write(f"  N Heads: {args.n_heads}\n")
        f.write(f"  N Layers: {args.n_layers}\n")
        f.write(f"  Dropout: {args.dropout}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
        f.write(f"  Learning Rate: {args.lr}\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Patience: {args.patience}\n")
        f.write(f"  Label Smoothing: {args.label_smoothing}\n")
        f.write(f"  Random Seed: {args.seed}\n\n")
        
        f.write(f"Training Times:\n")
        f.write(f"  Parallel: {parallel_train_time:.2f}s\n")
        f.write(f"  Cascade: {cascade_train_time:.2f}s\n")
        f.write(f"  Total: {parallel_train_time + cascade_train_time:.2f}s\n\n")
        
        f.write("Parallel Ensemble:\n")
        f.write("  Individual Models:\n")
        for i, (mcc, f1, ba) in enumerate(zip(parallel_individual_mccs, parallel_individual_f1s, parallel_individual_bas)):
            f.write(f"    Model {i+1}: MCC={mcc:.4f}, F1_macro={f1:.4f}, BA={ba:.4f}\n")
        f.write(f"  Mean MCC: {np.mean(parallel_individual_mccs):.4f} ± {np.std(parallel_individual_mccs):.4f}\n")
        f.write(f"  Mean F1: {np.mean(parallel_individual_f1s):.4f} ± {np.std(parallel_individual_f1s):.4f}\n")
        f.write(f"  Mean BA: {np.mean(parallel_individual_bas):.4f} ± {np.std(parallel_individual_bas):.4f}\n")
        f.write(f"  Best Individual: {np.max(parallel_individual_mccs):.4f}\n\n")
        
        f.write("Parallel Ensemble Methods:\n")
        f.write(f"  Majority Vote: MCC={majority_mcc:.4f}, F1_macro={majority_f1:.4f}, BA={majority_ba:.4f}\n")
        f.write(f"  Average Probs: MCC={avg_mcc:.4f}, F1_macro={avg_f1:.4f}, BA={avg_ba:.4f}\n")
        f.write(f"  Weighted Probs: MCC={weighted_mcc:.4f}, F1_macro={weighted_f1:.4f}, BA={weighted_ba:.4f}\n\n")
        
        f.write("Cascade Ensemble:\n")
        f.write("  Individual Stages:\n")
        for i, (mcc, f1, ba) in enumerate(zip(cascade_individual_mccs, cascade_individual_f1s, cascade_individual_bas)):
            f.write(f"    Stage {i+1}: MCC={mcc:.4f}, F1_macro={f1:.4f}, BA={ba:.4f}\n")
        f.write(f"  Mean MCC: {np.mean(cascade_individual_mccs):.4f} ± {np.std(cascade_individual_mccs):.4f}\n")
        f.write(f"  Mean F1: {np.mean(cascade_individual_f1s):.4f} ± {np.std(cascade_individual_f1s):.4f}\n")
        f.write(f"  Mean BA: {np.mean(cascade_individual_bas):.4f} ± {np.std(cascade_individual_bas):.4f}\n")
        f.write(f"  Best Stage: {np.max(cascade_individual_mccs):.4f}\n\n")
        
        f.write("Cascade Ensemble Methods:\n")
        f.write(f"  Final Stage: MCC={final_stage_mcc:.4f}, F1_macro={final_stage_f1:.4f}, BA={final_stage_ba:.4f}\n")
        f.write(f"  Average Stages: MCC={avg_stage_mcc:.4f}, F1_macro={avg_stage_f1:.4f}, BA={avg_stage_ba:.4f}\n\n")
        
        f.write(f"Best Results:\n")
        f.write(f"  Best Parallel: MCC={best_parallel:.4f}\n")
        f.write(f"  Best Cascade: MCC={best_cascade:.4f}\n")
        f.write(f"  Best Overall: MCC={best_overall:.4f}\n")
    
    print(f"Results saved to: {args.out}")

if __name__ == "__main__":
    main()
