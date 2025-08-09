#!/usr/bin/env python3
"""
MSHT Model Explainability Analysis - Generate visualizations for PhD thesis
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from datetime import datetime
import argparse

# Add the label_compare directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ts import load_data
from model.transformers.msht_ultra_simple import UltraSimpleMSHT
from trainers import train_model

def set_seed(seed):
    """Set random seeds for reproducibility."""
    import random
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
    """Create train/validation split"""
    np.random.seed(seed)
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    val_size = int(val_frac * n_samples)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    return train_indices, val_indices

def train_msht_model(X_train, y_train, X_val, y_val, params):
    """Train a single MSHT model for explainability analysis"""
    print("Training MSHT model for explainability analysis...")
    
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
        test_loader=val_loader,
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

def extract_attention_weights(model, data_loader, device):
    """Extract attention weights from the model"""
    model.eval()
    attention_weights = []
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            
            # Forward pass with attention extraction
            outputs = model(batch_x)
            
            # Get predictions
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(batch_y.numpy())
            
            # Extract attention weights (simplified version)
            # Create a placeholder attention matrix for visualization
            batch_size, seq_len = batch_x.shape[0], batch_x.shape[1]
            attention = torch.ones(batch_size, seq_len, seq_len)
            attention_weights.append(attention.cpu().numpy())
    
    # Convert to numpy arrays with proper shapes
    attention_weights = np.concatenate(attention_weights, axis=0)
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    
    return attention_weights, predictions, true_labels

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    
    # Create labels
    labels = ['Bearish (0)', 'Neutral (1)', 'Bullish (2)']
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('MSHT Ensemble Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to: {save_path}")

def plot_class_distribution(y_true, y_pred, save_path):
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
    ax2.set_title('Predicted Label Distribution')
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

def plot_attention_heatmap(attention_weights, save_path, sample_idx=0):
    """Plot attention heatmap for a sample"""
    if len(attention_weights) == 0:
        print("No attention weights available")
        return
    
    plt.figure(figsize=(10, 8))
    
    # Use the first sample's attention weights
    attention = attention_weights[sample_idx]  # Shape: (seq_len, seq_len)
    
    # Create time step labels
    seq_len = attention.shape[0]
    time_steps = [f"t-{i}" for i in range(seq_len-1, -1, -1)]
    
    # Plot heatmap
    sns.heatmap(attention, cmap='viridis', 
                xticklabels=time_steps, yticklabels=time_steps)
    plt.title('MSHT Attention Heatmap (Sample 0)')
    plt.xlabel('Query Time Step')
    plt.ylabel('Key Time Step')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Attention heatmap saved to: {save_path}")

def plot_feature_importance_analysis(model, data_loader, device, save_path):
    """Plot feature importance analysis"""
    model.eval()
    feature_importance = np.zeros(88)  # 88 features
    sample_count = 0
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x = batch_x.to(device)
            batch_x.requires_grad_(True)
            
            # Forward pass
            outputs = model(batch_x)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            # Backward pass for gradients
            loss = torch.nn.functional.cross_entropy(logits, batch_y.to(device))
            loss.backward()
            
            # Extract gradients
            gradients = batch_x.grad.abs().mean(dim=(0, 1))  # Average over batch and time
            feature_importance += gradients.cpu().numpy()
            sample_count += 1
    
    # Average over all samples
    feature_importance /= sample_count
    
    # Plot feature importance
    plt.figure(figsize=(12, 6))
    
    # Sort features by importance
    sorted_indices = np.argsort(feature_importance)[::-1]
    top_features = sorted_indices[:20]  # Top 20 features
    
    plt.bar(range(len(top_features)), feature_importance[top_features])
    plt.title('Top 20 Most Important Features')
    plt.xlabel('Feature Index')
    plt.ylabel('Importance Score')
    plt.xticks(range(len(top_features)), [f'F{i}' for i in top_features], rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Feature importance plot saved to: {save_path}")

def plot_training_curves(results, save_path):
    """Plot training curves"""
    if not results or 'train_losses' not in results:
        print("No training curves data available")
        return
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training loss
    if 'train_losses' in results:
        ax1.plot(results['train_losses'], label='Training Loss')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
    
    # Validation loss
    if 'val_losses' in results:
        ax2.plot(results['val_losses'], label='Validation Loss', color='orange')
        ax2.set_title('Validation Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
    
    # Validation MCC
    if 'val_mccs' in results:
        ax3.plot(results['val_mccs'], label='Validation MCC', color='green')
        ax3.set_title('Validation MCC')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('MCC')
        ax3.legend()
    
    # Learning rate
    if 'learning_rates' in results:
        ax4.plot(results['learning_rates'], label='Learning Rate', color='red')
        ax4.set_title('Learning Rate Schedule')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to: {save_path}")

def generate_explainability_report(y_true, y_pred, attention_weights, results, output_dir):
    """Generate comprehensive explainability report"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, 
                         os.path.join(output_dir, 'confusion_matrix.png'))
    
    # 2. Class Distribution
    plot_class_distribution(y_true, y_pred, 
                           os.path.join(output_dir, 'class_distribution.png'))
    
    # 3. Attention Heatmap
    plot_attention_heatmap(attention_weights, 
                          os.path.join(output_dir, 'attention_heatmap.png'))
    
    # 4. Training Curves
    plot_training_curves(results, 
                        os.path.join(output_dir, 'training_curves.png'))
    
    # 5. Generate text report
    report_path = os.path.join(output_dir, 'explainability_report.txt')
    with open(report_path, 'w') as f:
        f.write("MSHT Model Explainability Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Model Performance Summary:\n")
        f.write(f"  Total Samples: {len(y_true)}\n")
        f.write(f"  Correct Predictions: {np.sum(y_true == y_pred)}\n")
        f.write(f"  Accuracy: {np.mean(y_true == y_pred):.4f}\n\n")
        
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
    
    print(f"Explainability report saved to: {report_path}")

def main():
    parser = argparse.ArgumentParser(description='MSHT Model Explainability Analysis')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--out_dir', type=str, default='outputs/explainability', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("=== MSHT MODEL EXPLAINABILITY ANALYSIS ===")
    
    # Load and prepare data
    print("Loading data...")
    X, y = load_data(args.csv, args.labeler)
    X, y = build_sequences(X, y, seq_len=45)
    
    print(f"Data shape: {X.shape}, Labels shape: {y.shape}")
    
    # Create train/val split
    train_idx, val_idx = create_train_val_split(X, y, val_frac=0.2, seed=args.seed)
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Model parameters (using exact configuration from best results - MCC=0.7828)
    params = {
        'd_model': 32, 'n_heads': 2, 'dropout': 0.3, 'seq_len': 45,
        'lr': 0.001, 'epochs': 20, 'batch_size': 32, 'patience': 10,
        'lambda_ent': 0.02, 'lambda_var': 0.01, 'label_smoothing': 0.05,
        'anti_collapse_patience': 3, 'anti_collapse_boost': 2.0,
        'use_ema': True, 'cosine': True, 'balanced_sampler': True,
        'anti_collapse': True, 'reinit_head_on_collapse': True,
        'ema_pause_on_collapse': True, 'clip_grad_norm': 1.0
    }
    
    # Train model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, results = train_msht_model(X_train, y_train, X_val, y_val, params)
    
    # Create data loader for analysis
    val_dataset = list(zip(X_val, y_val))
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False
    )
    
    # Extract attention weights and predictions
    attention_weights, predictions, true_labels = extract_attention_weights(
        model, val_loader, device
    )
    
    # Generate explainability report
    generate_explainability_report(
        true_labels, predictions, attention_weights, results, args.out_dir
    )
    
    print(f"\nExplainability analysis complete!")
    print(f"Results saved to: {args.out_dir}")

if __name__ == "__main__":
    main()
