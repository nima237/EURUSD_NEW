#!/usr/bin/env python3
"""
Analyze Single MSHT Model - Extract and analyze one model from the successful ensemble
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, matthews_corrcoef, f1_score, balanced_accuracy_score
import pandas as pd
import argparse
import random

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

def build_sequences(df, seq_len, labeler):
    """Build sequences from dataframe (same as in run_msht_ensemble.py)"""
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
    """Create PyTorch data loaders (same as in run_msht_ensemble.py)"""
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

def train_single_msht_model(train_loader, val_loader, test_loader, args, seed, model_idx):
    """Train a single MSHT model (same as in run_msht_ensemble.py)"""
    print(f"\n=== Training MSHT Model {model_idx+1} (seed={seed}) for Analysis ===")
    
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

def get_model_predictions(model, data_loader, device):
    """Get predictions from a single model"""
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

def plot_confusion_matrix(y_true, y_pred, save_path, model_idx):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    
    # Create labels
    labels = ['Bearish (0)', 'Neutral (1)', 'Bullish (2)']
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title(f'MSHT Model {model_idx+1} Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to: {save_path}")

def plot_class_distribution(y_true, y_pred, save_path, model_idx):
    """Plot class distribution comparison"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # True labels distribution
    true_counts = np.bincount(y_true)
    labels = ['Bearish', 'Neutral', 'Bullish']
    colors = ['red', 'gray', 'green']
    
    ax1.bar(labels, true_counts, color=colors, alpha=0.7)
    ax1.set_title('True Label Distribution')
    ax1.set_ylabel('Count')
    ax1.set_ylim(0, max(true_counts) * 1.1)
    
    # Add count labels on bars
    for i, count in enumerate(true_counts):
        ax1.text(i, count + 0.01 * max(true_counts), str(count), 
                ha='center', va='bottom', fontweight='bold')
    
    # Predicted labels distribution
    pred_counts = np.bincount(y_pred)
    ax2.bar(labels, pred_counts, color=colors, alpha=0.7)
    ax2.set_title(f'Model {model_idx+1} Predicted Distribution')
    ax2.set_ylabel('Count')
    ax2.set_ylim(0, max(pred_counts) * 1.1)
    
    # Add count labels on bars
    for i, count in enumerate(pred_counts):
        ax2.text(i, count + 0.01 * max(pred_counts), str(count), 
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Class distribution plot saved to: {save_path}")

def plot_confidence_analysis(probabilities, y_true, save_path, model_idx):
    """Plot confidence analysis"""
    plt.figure(figsize=(12, 5))
    
    # Calculate confidence (max probability) for each prediction
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    correct = (predictions == y_true)
    
    # Plot confidence distribution
    plt.subplot(1, 2, 1)
    plt.hist(confidences[correct], bins=20, alpha=0.7, label='Correct', color='green')
    plt.hist(confidences[~correct], bins=20, alpha=0.7, label='Incorrect', color='red')
    plt.title(f'Model {model_idx+1} Confidence Distribution')
    plt.xlabel('Confidence')
    plt.ylabel('Count')
    plt.legend()
    
    # Plot accuracy vs confidence
    plt.subplot(1, 2, 2)
    confidence_bins = np.linspace(0.3, 1.0, 8)
    accuracies = []
    bin_centers = []
    
    for i in range(len(confidence_bins)-1):
        mask = (confidences >= confidence_bins[i]) & (confidences < confidence_bins[i+1])
        if np.sum(mask) > 0:
            accuracy = np.mean(correct[mask])
            accuracies.append(accuracy)
            bin_centers.append((confidence_bins[i] + confidence_bins[i+1]) / 2)
    
    plt.plot(bin_centers, accuracies, 'o-', color='blue')
    plt.title(f'Model {model_idx+1} Accuracy vs Confidence')
    plt.xlabel('Confidence')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confidence analysis saved to: {save_path}")

def plot_training_curves(results, save_path, model_idx):
    """Plot training curves"""
    if not results or 'train_losses' not in results:
        print("No training curves data available")
        return
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training loss
    if 'train_losses' in results:
        ax1.plot(results['train_losses'], label='Training Loss')
        ax1.set_title(f'Model {model_idx+1} Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
    
    # Validation loss
    if 'val_losses' in results:
        ax2.plot(results['val_losses'], label='Validation Loss', color='orange')
        ax2.set_title(f'Model {model_idx+1} Validation Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
    
    # Validation MCC
    if 'val_mccs' in results:
        ax3.plot(results['val_mccs'], label='Validation MCC', color='green')
        ax3.set_title(f'Model {model_idx+1} Validation MCC')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('MCC')
        ax3.legend()
    
    # Learning rate
    if 'learning_rates' in results:
        ax4.plot(results['learning_rates'], label='Learning Rate', color='red')
        ax4.set_title(f'Model {model_idx+1} Learning Rate Schedule')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to: {save_path}")

def generate_single_model_report(y_true, y_pred, probabilities, results, output_dir, model_idx):
    """Generate comprehensive report for a single model"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate metrics
    mcc = matthews_corrcoef(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    ba = balanced_accuracy_score(y_true, y_pred)
    accuracy = np.mean(y_true == y_pred)
    
    # 1. Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, 
                         os.path.join(output_dir, f'model_{model_idx+1}_confusion_matrix.png'), model_idx)
    
    # 2. Class Distribution
    plot_class_distribution(y_true, y_pred, 
                           os.path.join(output_dir, f'model_{model_idx+1}_class_distribution.png'), model_idx)
    
    # 3. Confidence Analysis
    plot_confidence_analysis(probabilities, y_true, 
                            os.path.join(output_dir, f'model_{model_idx+1}_confidence_analysis.png'), model_idx)
    
    # 4. Training Curves
    plot_training_curves(results, 
                        os.path.join(output_dir, f'model_{model_idx+1}_training_curves.png'), model_idx)
    
    # 5. Generate text report
    report_path = os.path.join(output_dir, f'model_{model_idx+1}_analysis_report.txt')
    with open(report_path, 'w') as f:
        f.write(f"MSHT Model {model_idx+1} Analysis Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Model Performance Summary:\n")
        f.write(f"  Total Samples: {len(y_true)}\n")
        f.write(f"  Correct Predictions: {np.sum(y_true == y_pred)}\n")
        f.write(f"  Accuracy: {accuracy:.4f}\n")
        f.write(f"  MCC: {mcc:.4f}\n")
        f.write(f"  F1 Macro: {f1_macro:.4f}\n")
        f.write(f"  Balanced Accuracy: {ba:.4f}\n\n")
        
        f.write("Class-wise Performance:\n")
        for i, label in enumerate(['Bearish', 'Neutral', 'Bullish']):
            mask = y_true == i
            if np.sum(mask) > 0:
                class_acc = np.mean(y_pred[mask] == y_true[mask])
                f.write(f"  {label}: {class_acc:.4f} ({np.sum(mask)} samples)\n")
        
        f.write("\nPrediction Distribution:\n")
        unique, counts = np.unique(y_pred, return_counts=True)
        for label, count in zip(unique, counts):
            label_name = ['Bearish', 'Neutral', 'Bullish'][label]
            f.write(f"  {label_name}: {count} ({count/len(y_pred)*100:.1f}%)\n")
        
        f.write("\nConfidence Analysis:\n")
        confidences = np.max(probabilities, axis=1)
        f.write(f"  Mean Confidence: {np.mean(confidences):.4f}\n")
        f.write(f"  High Confidence (>0.8): {np.sum(confidences > 0.8)} samples\n")
        f.write(f"  Low Confidence (<0.5): {np.sum(confidences < 0.5)} samples\n")
    
    print(f"Model {model_idx+1} analysis report saved to: {report_path}")
    return mcc, f1_macro, ba, accuracy

def main():
    parser = argparse.ArgumentParser(description='Analyze Single MSHT Model from Ensemble')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--model_idx', type=int, default=0, help='Model index label for outputs (no longer tied to seed)')
    parser.add_argument('--train_seed', type=int, default=789, help='Training seed to reproduce the specific model')
    parser.add_argument('--out_dir', type=str, default='outputs/single_model_analysis', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print(f"=== ANALYZING MSHT MODEL {args.model_idx+1} FROM ENSEMBLE ===")
    
    # Load and prepare data
    print("Loading data...")
    X, y = load_data(args.csv, args.labeler)
    # Follow the same pipeline as run_msht_ensemble.py
    df = X.copy()
    df['label'] = y
    sequences, labels, scaler = build_sequences(df, seq_len=45, labeler=args.labeler)
    
    print(f"Data shape: {sequences.shape}, Labels shape: {labels.shape}")
    
    # Chronological split: 70/15/15 to match main model
    n_samples = len(sequences)
    n_train = int(0.7 * n_samples)
    n_val = int(0.15 * n_samples)
    train_X = sequences[:n_train]
    train_y = labels[:n_train]
    val_X = sequences[n_train:n_train+n_val]
    val_y = labels[n_train:n_train+n_val]
    test_X = sequences[n_train+n_val:]
    test_y = labels[n_train+n_val:]
    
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
    
    # Train the specific model
    model, results = train_single_msht_model(
        train_loader, val_loader, test_loader, model_args,
        seed=args.train_seed, model_idx=args.model_idx
    )
    
    # Get predictions
    print("Generating predictions...")
    predictions, probabilities, true_labels = get_model_predictions(
        model, test_loader, model_args.device
    )
    
    # Generate analysis report
    mcc, f1_macro, ba, accuracy = generate_single_model_report(
        true_labels, predictions, probabilities, results, args.out_dir, args.model_idx
    )
    
    print(f"\nModel {args.model_idx+1} Analysis Complete!")
    print(f"Performance: MCC={mcc:.4f}, F1={f1_macro:.4f}, BA={ba:.4f}, Acc={accuracy:.4f}")
    print(f"Results saved to: {args.out_dir}")

if __name__ == "__main__":
    main()
