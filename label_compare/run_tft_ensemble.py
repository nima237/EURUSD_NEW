#!/usr/bin/env python3
"""
Simple TFT Ensemble - Train multiple Simple TFT models and ensemble their predictions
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
from model.transformers.tft_simple import SimpleTFTModel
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
    import torch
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

def train_single_model(train_loader, val_loader, test_loader, args, seed, model_idx):
    """Train a single Simple TFT model with given seed"""
    print(f"\n=== Training Model {model_idx+1}/{args.n_models} (seed={seed}) ===")
    
    # Set seed for this model
    set_seed(seed)
    
    # Build model
    model = SimpleTFTModel(
        input_dim=args.input_dim,
        num_classes=args.n_classes,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        seq_len=args.seq_len,
        dropout=args.dropout,
    )
    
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
        ce_class_weights=args.ce_class_weights
    )
    
    # Extract model and time from results
    trained_model = model  # The model is trained in-place
    # train_model doesn't return training_time, so we'll use a default
    train_time = 0  # We could add timing if needed
    
    return trained_model, train_time

def ensemble_predict(models, test_loader, device):
    """Get ensemble predictions from multiple models"""
    all_predictions = []
    all_probabilities = []
    
    for model in models:
        model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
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
        
        # Concatenate all batches
        model_preds = np.concatenate(predictions)
        model_probs = np.concatenate(probabilities)
        
        all_predictions.append(model_preds)
        all_probabilities.append(model_probs)
    
    # Convert to arrays
    all_predictions = np.array(all_predictions)  # Shape: (n_models, n_samples)
    all_probabilities = np.array(all_probabilities)  # Shape: (n_models, n_samples, n_classes)
    
    # Ensemble methods
    # 1. Majority voting
    majority_preds = []
    for i in range(all_predictions.shape[1]):
        votes = all_predictions[:, i]
        majority_pred = np.bincount(votes).argmax()
        majority_preds.append(majority_pred)
    majority_preds = np.array(majority_preds)
    
    # 2. Average probabilities
    avg_probs = np.mean(all_probabilities, axis=0)  # Shape: (n_samples, n_classes)
    avg_preds = np.argmax(avg_probs, axis=1)
    
    return {
        'majority_vote': majority_preds,
        'average_probs': avg_preds,
        'individual_preds': all_predictions,
        'individual_probs': all_probabilities,
        'ensemble_probs': avg_probs
    }

def main():
    parser = argparse.ArgumentParser(description='Simple TFT Ensemble')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=45, help='Sequence length')
    parser.add_argument('--d_model', type=int, default=128, help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=2, help='Number of transformer layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=12, help='Early stopping patience')
    parser.add_argument('--label_smoothing', type=float, default=0.02, help='Label smoothing')
    parser.add_argument('--ce_class_weights', type=str, default='auto', help='Class weights')
    parser.add_argument('--n_models', type=int, default=5, help='Number of models in ensemble')
    parser.add_argument('--out', type=str, required=True, help='Output file path')
    
    args = parser.parse_args()
    
    # Set device
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {args.device}")
    
    # Load data
    print("Loading data...")
    X, y = load_data(args.csv, labeler=args.labeler)
    print(f"Final dataset: {len(X)} samples, {X.shape[1]} features")
    
    # Combine X and y into a single dataframe for build_sequences
    df = X.copy()
    df['label'] = y
    
    # Build sequences
    sequences, labels, scaler = build_sequences(df, seq_len=args.seq_len, labeler=args.labeler)
    
    # Create single fold (train/val/test split)
    n_samples = len(sequences)
    n_train = int(0.7 * n_samples)
    n_val = int(0.15 * n_samples)
    
    train_sequences = sequences[:n_train]
    train_labels = labels[:n_train]
    val_sequences = sequences[n_train:n_train+n_val]
    val_labels = labels[n_train:n_train+n_val]
    test_sequences = sequences[n_train+n_val:]
    test_labels = labels[n_train+n_val:]
    
    print(f"Train: {len(train_sequences)}, Val: {len(val_sequences)}, Test: {len(test_sequences)}")
    
    # Set model parameters
    args.input_dim = sequences.shape[-1]
    args.n_classes = len(np.unique(labels))
    
    # Create data loaders (we'll reuse these for all models)
    train_loader, val_loader, test_loader = create_data_loaders(
        train_sequences, train_labels, val_sequences, val_labels, 
        test_sequences, test_labels, args.batch_size
    )
    
    # Train ensemble models
    models = []
    train_times = []
    seeds = [42, 123, 456, 789, 999]  # Different seeds for diversity
    
    print(f"\n=== Training Ensemble of {args.n_models} Simple TFT Models ===")
    
    for i in range(args.n_models):
        seed = seeds[i] if i < len(seeds) else 42 + i
        model, train_time = train_single_model(
            train_loader, val_loader, test_loader, args, seed, i
        )
        models.append(model)
        train_times.append(train_time)
    
    # Get ensemble predictions
    print("\n=== Getting Ensemble Predictions ===")
    ensemble_results = ensemble_predict(models, test_loader, args.device)
    
    # Get true labels
    true_labels = []
    for _, batch_y in test_loader:
        true_labels.append(batch_y.numpy())
    true_labels = np.concatenate(true_labels)
    
    # Evaluate ensemble methods
    majority_mcc = matthews_corrcoef(true_labels, ensemble_results['majority_vote'])
    majority_f1_macro = f1_score(true_labels, ensemble_results['majority_vote'], average='macro')
    majority_ba = balanced_accuracy_score(true_labels, ensemble_results['majority_vote'])
    
    avg_mcc = matthews_corrcoef(true_labels, ensemble_results['average_probs'])
    avg_f1_macro = f1_score(true_labels, ensemble_results['average_probs'], average='macro')
    avg_ba = balanced_accuracy_score(true_labels, ensemble_results['average_probs'])
    
    # Evaluate individual models
    individual_mccs = []
    individual_f1s = []
    individual_bas = []
    
    for i in range(args.n_models):
        individual_preds = ensemble_results['individual_preds'][i]
        mcc = matthews_corrcoef(true_labels, individual_preds)
        f1_macro = f1_score(true_labels, individual_preds, average='macro')
        ba = balanced_accuracy_score(true_labels, individual_preds)
        
        individual_mccs.append(mcc)
        individual_f1s.append(f1_macro)
        individual_bas.append(ba)
    
    # Save results
    with open(args.out, 'w') as f:
        f.write(f"Simple TFT Ensemble Results\n")
        f.write(f"========================\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Models: {args.n_models}\n")
        f.write(f"  Labeler: {args.labeler}\n")
        f.write(f"  Seq Length: {args.seq_len}\n")
        f.write(f"  D Model: {args.d_model}\n")
        f.write(f"  N Heads: {args.n_heads}\n")
        f.write(f"  N Layers: {args.n_layers}\n")
        f.write(f"  Dropout: {args.dropout}\n")
        f.write(f"  Label Smoothing: {args.label_smoothing}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
        f.write(f"  Learning Rate: {args.lr}\n")
        f.write(f"  Epochs: {args.epochs}\n\n")
        
        f.write(f"Individual Model Results:\n")
        for i in range(args.n_models):
            f.write(f"  Model {i+1}: MCC={individual_mccs[i]:.4f}, F1_macro={individual_f1s[i]:.4f}, BA={individual_bas[i]:.4f}\n")
        
        f.write(f"\nIndividual Model Statistics:\n")
        f.write(f"  Mean MCC: {np.mean(individual_mccs):.4f} ± {np.std(individual_mccs):.4f}\n")
        f.write(f"  Mean F1 Macro: {np.mean(individual_f1s):.4f} ± {np.std(individual_f1s):.4f}\n")
        f.write(f"  Mean BA: {np.mean(individual_bas):.4f} ± {np.std(individual_bas):.4f}\n\n")
        
        f.write(f"Ensemble Results:\n")
        f.write(f"  Majority Vote: MCC={majority_mcc:.4f}, F1_macro={majority_f1_macro:.4f}, BA={majority_ba:.4f}\n")
        f.write(f"  Average Probs: MCC={avg_mcc:.4f}, F1_macro={avg_f1_macro:.4f}, BA={avg_ba:.4f}\n\n")
        
        f.write(f"Training Times:\n")
        f.write(f"  Individual: {train_times}\n")
        f.write(f"  Total Time: {sum(train_times):.1f}s\n")
        f.write(f"  Average Time: {np.mean(train_times):.1f}s ± {np.std(train_times):.1f}s\n")
    
    # Print summary
    print(f"\n=== ENSEMBLE RESULTS SUMMARY ===")
    print(f"Individual Models:")
    print(f"  Mean MCC: {np.mean(individual_mccs):.4f} ± {np.std(individual_mccs):.4f}")
    print(f"  Best Individual: {max(individual_mccs):.4f}")
    print(f"\nEnsemble Methods:")
    print(f"  Majority Vote: MCC={majority_mcc:.4f}")
    print(f"  Average Probs: MCC={avg_mcc:.4f}")
    print(f"\nBest Overall: MCC={max(majority_mcc, avg_mcc, max(individual_mccs)):.4f}")
    print(f"Results saved to: {args.out}")

if __name__ == "__main__":
    main()