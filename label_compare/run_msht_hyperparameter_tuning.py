#!/usr/bin/env python3
"""
MSHT Ensemble Hyperparameter Tuning - Comprehensive optimization to exceed TFT simple performance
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
import itertools
import json
from datetime import datetime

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
    features = X.values
    labels = y.values
    
    X_seq, y_seq = [], []
    for i in range(len(features) - seq_len + 1):
        X_seq.append(features[i:i+seq_len])
        y_seq.append(labels[i+seq_len-1])
    
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.int64)

def create_train_val_split(X, y, val_frac=0.2, seed=42):
    """Create a single train/validation split for hyperparameter tuning"""
    np.random.seed(seed)
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    val_size = int(val_frac * n_samples)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    return train_indices, val_indices

def train_single_model(X_train, y_train, X_val, y_val, params, model_idx):
    """Train a single MSHT model with given parameters"""
    print(f"\n=== Training Model {model_idx} with params: {params} ===")
    
    # Create data loaders
    train_dataset = list(zip(X_train, y_train))
    val_dataset = list(zip(X_val, y_val))
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=params['batch_size'], shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=params['batch_size'], shuffle=False
    )
    
    # Build model
    model = UltraSimpleMSHT(
        input_dim=X_train.shape[2],
        num_classes=3,
        d_model=params['d_model'],
        n_heads=params['n_heads'],
        dropout=params['dropout'],
        seq_len=params['seq_len']
    )
    
    # Initialize classifier with priors
    model.init_classifier_with_priors(y_train)
    
    # Train model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    results = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=val_loader,  # Use val as test for tuning
        loss_type='ce',
        device=device,
        epochs=params['epochs'],
        lr=params['lr'],
        patience=params['patience'],
        lambda_ent=params['lambda_ent'],
        lambda_var=params['lambda_var'],
        use_ema=params['use_ema'],
        cosine=params['cosine'],
        label_smoothing=params['label_smoothing'],
        balanced_sampler=params['balanced_sampler'],
        anti_collapse=params['anti_collapse'],
        anti_collapse_patience=params['anti_collapse_patience'],
        anti_collapse_boost=params['anti_collapse_boost'],
        reinit_head_on_collapse=params['reinit_head_on_collapse'],
        ema_pause_on_collapse=params['ema_pause_on_collapse'],
        clip_grad_norm=params['clip_grad_norm']
    )
    
    return model, results

def evaluate_ensemble(models, X_val, y_val, params):
    """Evaluate ensemble of models"""
    print(f"\n=== Evaluating Ensemble ===")
    
    val_dataset = list(zip(X_val, y_val))
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=params['batch_size'], shuffle=False
    )
    
    all_predictions = []
    all_probabilities = []
    
    for i, model in enumerate(models):
        model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        all_predictions.append(np.array(predictions))
        all_probabilities.append(np.array(probabilities))
    
    # Ensemble predictions
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Average probabilities
    avg_probabilities = np.mean(all_probabilities, axis=0)
    avg_predictions = np.argmax(avg_probabilities, axis=1)
    
    # Calculate metrics
    mcc = matthews_corrcoef(y_val, avg_predictions)
    f1 = f1_score(y_val, avg_predictions, average='macro')
    ba = balanced_accuracy_score(y_val, avg_predictions)
    
    return {
        'mcc': mcc,
        'f1_macro': f1,
        'balanced_accuracy': ba,
        'predictions': avg_predictions,
        'probabilities': avg_probabilities
    }

def generate_hyperparameter_combinations():
    """Generate hyperparameter combinations for tuning"""
    
    # Define hyperparameter search space
    param_grid = {
        # Model architecture
        'd_model': [16, 32, 48, 64],  # Test different model sizes
        'n_heads': [1, 2, 4, 8],      # Test different attention heads
        'dropout': [0.1, 0.2, 0.3, 0.4],  # Test different dropout rates
        'seq_len': [30, 45, 60],      # Test different sequence lengths
        
        # Training parameters
        'lr': [0.0005, 0.001, 0.002, 0.003],  # Test different learning rates
        'epochs': [15, 20, 25, 30],   # Test different training epochs
        'batch_size': [16, 32, 64],   # Test different batch sizes
        'patience': [8, 10, 12, 15],  # Test different patience values
        
        # Regularization
        'lambda_ent': [0.01, 0.02, 0.03, 0.05],  # Test different entropy regularization
        'lambda_var': [0.005, 0.01, 0.02, 0.03],  # Test different variance regularization
        'label_smoothing': [0.02, 0.05, 0.08, 0.1],  # Test different label smoothing
        
        # Anti-collapse parameters
        'anti_collapse_patience': [2, 3, 4, 5],  # Test different anti-collapse patience
        'anti_collapse_boost': [1.5, 2.0, 2.5, 3.0],  # Test different LR boost factors
        
        # Other parameters
        'use_ema': [True, False],     # Test with/without EMA
        'cosine': [True, False],      # Test with/without cosine annealing
        'balanced_sampler': [True, False],  # Test with/without balanced sampling
        'anti_collapse': [True, False],  # Test with/without anti-collapse
        'reinit_head_on_collapse': [True, False],  # Test head reinitialization
        'ema_pause_on_collapse': [True, False],  # Test EMA pausing
        'clip_grad_norm': [0.5, 1.0, 1.5, 2.0],  # Test different gradient clipping
    }
    
    # Generate combinations (limit to reasonable number)
    combinations = []
    
    # Focus on most promising combinations first
    priority_combinations = [
        # Current best configuration
        {
            'd_model': 32, 'n_heads': 2, 'dropout': 0.3, 'seq_len': 45,
            'lr': 0.001, 'epochs': 20, 'batch_size': 32, 'patience': 10,
            'lambda_ent': 0.02, 'lambda_var': 0.01, 'label_smoothing': 0.05,
            'anti_collapse_patience': 3, 'anti_collapse_boost': 2.0,
            'use_ema': True, 'cosine': True, 'balanced_sampler': True,
            'anti_collapse': True, 'reinit_head_on_collapse': True,
            'ema_pause_on_collapse': True, 'clip_grad_norm': 1.0
        },
        # Variations around current best
        {
            'd_model': 48, 'n_heads': 4, 'dropout': 0.25, 'seq_len': 45,
            'lr': 0.0015, 'epochs': 25, 'batch_size': 32, 'patience': 12,
            'lambda_ent': 0.03, 'lambda_var': 0.015, 'label_smoothing': 0.08,
            'anti_collapse_patience': 4, 'anti_collapse_boost': 2.5,
            'use_ema': True, 'cosine': True, 'balanced_sampler': True,
            'anti_collapse': True, 'reinit_head_on_collapse': True,
            'ema_pause_on_collapse': True, 'clip_grad_norm': 1.0
        },
        {
            'd_model': 64, 'n_heads': 8, 'dropout': 0.2, 'seq_len': 60,
            'lr': 0.002, 'epochs': 30, 'batch_size': 64, 'patience': 15,
            'lambda_ent': 0.05, 'lambda_var': 0.02, 'label_smoothing': 0.1,
            'anti_collapse_patience': 5, 'anti_collapse_boost': 3.0,
            'use_ema': True, 'cosine': True, 'balanced_sampler': True,
            'anti_collapse': True, 'reinit_head_on_collapse': True,
            'ema_pause_on_collapse': True, 'clip_grad_norm': 1.5
        },
        # Conservative approach
        {
            'd_model': 24, 'n_heads': 2, 'dropout': 0.35, 'seq_len': 30,
            'lr': 0.0008, 'epochs': 18, 'batch_size': 16, 'patience': 8,
            'lambda_ent': 0.015, 'lambda_var': 0.008, 'label_smoothing': 0.03,
            'anti_collapse_patience': 2, 'anti_collapse_boost': 1.5,
            'use_ema': True, 'cosine': True, 'balanced_sampler': True,
            'anti_collapse': True, 'reinit_head_on_collapse': True,
            'ema_pause_on_collapse': True, 'clip_grad_norm': 0.5
        },
        # Aggressive approach
        {
            'd_model': 96, 'n_heads': 12, 'dropout': 0.15, 'seq_len': 75,
            'lr': 0.003, 'epochs': 35, 'batch_size': 128, 'patience': 20,
            'lambda_ent': 0.08, 'lambda_var': 0.04, 'label_smoothing': 0.15,
            'anti_collapse_patience': 6, 'anti_collapse_boost': 4.0,
            'use_ema': True, 'cosine': True, 'balanced_sampler': True,
            'anti_collapse': True, 'reinit_head_on_collapse': True,
            'ema_pause_on_collapse': True, 'clip_grad_norm': 2.0
        }
    ]
    
    combinations.extend(priority_combinations)
    
    # Add some random combinations for exploration
    for _ in range(10):
        random_combo = {}
        for param, values in param_grid.items():
            random_combo[param] = random.choice(values)
        combinations.append(random_combo)
    
    return combinations

def main():
    parser = argparse.ArgumentParser(description='MSHT Ensemble Hyperparameter Tuning')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--n_models', type=int, default=3, help='Number of models per ensemble')
    parser.add_argument('--n_combinations', type=int, default=15, help='Number of hyperparameter combinations to test')
    parser.add_argument('--out', type=str, default='outputs/36_msht_hyperparameter_tuning.txt', help='Output file')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("=== MSHT ENSEMBLE HYPERPARAMETER TUNING ===")
    print(f"Number of models per ensemble: {args.n_models}")
    print(f"Number of combinations to test: {args.n_combinations}")
    print(f"Random seed: {args.seed}")
    
    # Load and prepare data
    print("\nLoading data...")
    X, y = load_data(args.csv, args.labeler)
    X, y = build_sequences(X, y, seq_len=45)  # Use default seq_len for initial processing
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Create train/val split for hyperparameter tuning
    train_idx, val_idx = create_train_val_split(X, y, val_frac=0.2, seed=args.seed)
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Generate hyperparameter combinations
    all_combinations = generate_hyperparameter_combinations()
    combinations_to_test = all_combinations[:args.n_combinations]
    
    print(f"\nTesting {len(combinations_to_test)} hyperparameter combinations...")
    
    # Results storage
    all_results = []
    best_mcc = -1
    best_params = None
    best_ensemble_results = None
    
    # Test each combination
    for combo_idx, params in enumerate(combinations_to_test):
        print(f"\n{'='*60}")
        print(f"Testing Combination {combo_idx + 1}/{len(combinations_to_test)}")
        print(f"Parameters: {params}")
        
        try:
            # Update sequence length if needed
            if params['seq_len'] != 45:
                # Rebuild sequences with new length
                X_full, y_full = load_data(args.csv, args.labeler)
                X_full, y_full = build_sequences(X_full, y_full, params['seq_len'])
                train_idx, val_idx = create_train_val_split(X_full, y_full, val_frac=0.2, seed=args.seed)
                X_train, X_val = X_full[train_idx], X_full[val_idx]
                y_train, y_val = y_full[train_idx], y_full[val_idx]
            
            # Train ensemble
            models = []
            start_time = time.time()
            
            for model_idx in range(args.n_models):
                # Use different seeds for each model in ensemble
                model_seed = args.seed + combo_idx * 100 + model_idx * 10
                set_seed(model_seed)
                
                model, _ = train_single_model(X_train, y_train, X_val, y_val, params, model_idx + 1)
                models.append(model)
            
            # Evaluate ensemble
            ensemble_results = evaluate_ensemble(models, X_val, y_val, params)
            
            training_time = time.time() - start_time
            
            # Store results
            result = {
                'combo_idx': combo_idx + 1,
                'params': params.copy(),
                'mcc': ensemble_results['mcc'],
                'f1_macro': ensemble_results['f1_macro'],
                'balanced_accuracy': ensemble_results['balanced_accuracy'],
                'training_time': training_time
            }
            
            all_results.append(result)
            
            print(f"Results: MCC={ensemble_results['mcc']:.4f}, "
                  f"F1={ensemble_results['f1_macro']:.4f}, "
                  f"BA={ensemble_results['balanced_accuracy']:.4f}, "
                  f"Time={training_time:.1f}s")
            
            # Update best if better
            if ensemble_results['mcc'] > best_mcc:
                best_mcc = ensemble_results['mcc']
                best_params = params.copy()
                best_ensemble_results = ensemble_results
                print(f"*** NEW BEST: MCC={best_mcc:.4f} ***")
            
        except Exception as e:
            print(f"Error with combination {combo_idx + 1}: {e}")
            continue
    
    # Sort results by MCC
    all_results.sort(key=lambda x: x['mcc'], reverse=True)
    
    # Save results
    with open(args.out, 'w') as f:
        f.write("MSHT Ensemble Hyperparameter Tuning Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Number of models per ensemble: {args.n_models}\n")
        f.write(f"  Number of combinations tested: {len(combinations_to_test)}\n")
        f.write(f"  Random seed: {args.seed}\n")
        f.write(f"  Labeler: {args.labeler}\n\n")
        
        f.write(f"Best Configuration:\n")
        f.write(f"  MCC: {best_mcc:.4f}\n")
        f.write(f"  F1 Macro: {best_ensemble_results['f1_macro']:.4f}\n")
        f.write(f"  Balanced Accuracy: {best_ensemble_results['balanced_accuracy']:.4f}\n")
        f.write(f"  Parameters:\n")
        for param, value in best_params.items():
            f.write(f"    {param}: {value}\n")
        f.write("\n")
        
        f.write("All Results (sorted by MCC):\n")
        for i, result in enumerate(all_results):
            f.write(f"\n{i+1}. Combination {result['combo_idx']}: MCC={result['mcc']:.4f}\n")
            f.write(f"   F1 Macro: {result['f1_macro']:.4f}\n")
            f.write(f"   Balanced Accuracy: {result['balanced_accuracy']:.4f}\n")
            f.write(f"   Training Time: {result['training_time']:.1f}s\n")
            f.write(f"   Parameters:\n")
            for param, value in result['params'].items():
                f.write(f"     {param}: {value}\n")
        
        # Compare with TFT simple
        tft_simple_mcc = 0.8457
        f.write(f"\nComparison with TFT Simple (MCC={tft_simple_mcc:.4f}):\n")
        if best_mcc > tft_simple_mcc:
            f.write(f"  ✓ MSHT BEATS TFT SIMPLE by {best_mcc - tft_simple_mcc:.4f}\n")
        elif best_mcc < tft_simple_mcc:
            f.write(f"  ✗ TFT Simple still better by {tft_simple_mcc - best_mcc:.4f}\n")
        else:
            f.write(f"  = TIE with TFT Simple\n")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"HYPERPARAMETER TUNING COMPLETE")
    print(f"Best MCC: {best_mcc:.4f}")
    print(f"Best F1 Macro: {best_ensemble_results['f1_macro']:.4f}")
    print(f"Best Balanced Accuracy: {best_ensemble_results['balanced_accuracy']:.4f}")
    print(f"Best Parameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    
    # Compare with TFT simple
    tft_simple_mcc = 0.8457
    print(f"\nComparison with TFT Simple (MCC={tft_simple_mcc:.4f}):")
    if best_mcc > tft_simple_mcc:
        print(f"  ✓ MSHT BEATS TFT SIMPLE by {best_mcc - tft_simple_mcc:.4f}")
    elif best_mcc < tft_simple_mcc:
        print(f"  ✗ TFT Simple still better by {tft_simple_mcc - best_mcc:.4f}")
    else:
        print(f"  = TIE with TFT Simple")
    
    print(f"\nResults saved to: {args.out}")

if __name__ == "__main__":
    main()
