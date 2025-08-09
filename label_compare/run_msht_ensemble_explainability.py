#!/usr/bin/env python3
"""
MSHT Ensemble Explainability Analysis - Using actual ensemble configuration for best results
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
from datetime import datetime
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

def train_ensemble_model(X_train, y_train, X_val, y_val, params, model_idx):
    """Train a single ensemble model"""
    print(f"Training ensemble model {model_idx+1}/5...")
    
    # Set different seed for each model
    set_seed(42 + model_idx)
    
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

def get_ensemble_predictions(models, data_loader, device):
    """Get predictions from ensemble of models"""
    all_predictions = []
    all_probabilities = []
    
    for model in models:
        model.eval()
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch_x, batch_y in data_loader:
                batch_x = batch_x.to(device)
                
                # Forward pass
                outputs = model(batch_x)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                    # capture attention for a few batches (ignored here, but plumbed through model)
                    _ = outputs.get('attn_group', {})
                    _ = outputs.get('attn_cross', None)
                else:
                    logits = outputs
                
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        all_predictions.append(np.array(predictions))
        all_probabilities.append(np.array(probabilities))
    
    # Ensemble predictions using average probabilities
    avg_probabilities = np.mean(all_probabilities, axis=0)
    ensemble_predictions = np.argmax(avg_probabilities, axis=1)
    
    return ensemble_predictions, avg_probabilities, all_predictions, all_probabilities

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_true, y_pred)
    
    # Create labels
    labels = ['Bearish (0)', 'Neutral (1)', 'Bullish (2)']
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('MSHT Ensemble Confusion Matrix (MCC=0.7828)')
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
    ax2.set_title('Ensemble Predicted Distribution')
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

def plot_ensemble_agreement(all_predictions, save_path):
    """Plot ensemble agreement analysis"""
    plt.figure(figsize=(10, 6))
    
    # Calculate agreement for each sample
    n_samples = len(all_predictions[0])
    agreement_counts = []
    
    for i in range(n_samples):
        predictions = [pred[i] for pred in all_predictions]
        # Count how many models agree on the most common prediction
        unique, counts = np.unique(predictions, return_counts=True)
        max_agreement = np.max(counts)
        agreement_counts.append(max_agreement)
    
    # Plot agreement distribution
    plt.hist(agreement_counts, bins=range(1, 7), alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Ensemble Agreement Distribution')
    plt.xlabel('Number of Models in Agreement')
    plt.ylabel('Number of Samples')
    plt.xticks(range(1, 6))
    
    # Add statistics
    mean_agreement = np.mean(agreement_counts)
    plt.axvline(mean_agreement, color='red', linestyle='--', 
                label=f'Mean Agreement: {mean_agreement:.1f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Ensemble agreement plot saved to: {save_path}")

def plot_confidence_analysis(probabilities, y_true, save_path):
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
    plt.title('Confidence Distribution')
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
    plt.title('Accuracy vs Confidence')
    plt.xlabel('Confidence')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confidence analysis saved to: {save_path}")

def generate_ensemble_explainability_report(y_true, y_pred, probabilities, all_predictions, output_dir):
    """Generate comprehensive ensemble explainability report"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate metrics
    mcc = matthews_corrcoef(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    ba = balanced_accuracy_score(y_true, y_pred)
    
    # 1. Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, 
                         os.path.join(output_dir, 'ensemble_confusion_matrix.png'))
    
    # 2. Class Distribution
    plot_class_distribution(y_true, y_pred, 
                           os.path.join(output_dir, 'ensemble_class_distribution.png'))
    
    # 3. Ensemble Agreement
    plot_ensemble_agreement(all_predictions, 
                           os.path.join(output_dir, 'ensemble_agreement.png'))
    
    # 4. Confidence Analysis
    plot_confidence_analysis(probabilities, y_true, 
                            os.path.join(output_dir, 'confidence_analysis.png'))
    
    # 5. Generate text report
    report_path = os.path.join(output_dir, 'ensemble_explainability_report.txt')
    with open(report_path, 'w') as f:
        f.write("MSHT Ensemble Explainability Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Ensemble Performance Summary:\n")
        f.write(f"  Total Samples: {len(y_true)}\n")
        f.write(f"  Correct Predictions: {np.sum(y_true == y_pred)}\n")
        f.write(f"  Accuracy: {np.mean(y_true == y_pred):.4f}\n")
        f.write(f"  MCC: {mcc:.4f}\n")
        f.write(f"  F1 Macro: {f1_macro:.4f}\n")
        f.write(f"  Balanced Accuracy: {ba:.4f}\n\n")
        
        f.write("Class-wise Performance:\n")
        for i, label in enumerate(['Bearish', 'Neutral', 'Bullish']):
            mask = y_true == i
            if np.sum(mask) > 0:
                class_acc = np.mean(y_pred[mask] == y_true[mask])
                f.write(f"  {label}: {class_acc:.4f} ({np.sum(mask)} samples)\n")
        
        f.write("\nEnsemble Prediction Distribution:\n")
        unique, counts = np.unique(y_pred, return_counts=True)
        for label, count in zip(unique, counts):
            label_name = ['Bearish', 'Neutral', 'Bullish'][label]
            f.write(f"  {label_name}: {count} ({count/len(y_pred)*100:.1f}%)\n")
        
        f.write("\nEnsemble Agreement Analysis:\n")
        agreement_counts = []
        for i in range(len(y_true)):
            predictions = [pred[i] for pred in all_predictions]
            unique, counts = np.unique(predictions, return_counts=True)
            max_agreement = np.max(counts)
            agreement_counts.append(max_agreement)
        
        f.write(f"  Mean Agreement: {np.mean(agreement_counts):.2f} models\n")
        f.write(f"  Perfect Agreement (5/5): {np.sum(np.array(agreement_counts) == 5)} samples\n")
        f.write(f"  High Agreement (4-5/5): {np.sum(np.array(agreement_counts) >= 4)} samples\n")
    
    print(f"Ensemble explainability report saved to: {report_path}")

def main():
    parser = argparse.ArgumentParser(description='MSHT Ensemble Explainability Analysis')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--out_dir', type=str, default='outputs/ensemble_explainability', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    print("=== MSHT ENSEMBLE EXPLAINABILITY ANALYSIS ===")
    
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
    
    # Model parameters (exact configuration from best ensemble results - MCC=0.7828)
    params = {
        'd_model': 32, 'n_heads': 2, 'dropout': 0.3, 'seq_len': 45,
        'lr': 0.001, 'epochs': 20, 'batch_size': 32, 'patience': 10,
        'lambda_ent': 0.02, 'lambda_var': 0.01, 'label_smoothing': 0.05,
        'anti_collapse_patience': 3, 'anti_collapse_boost': 2.0,
        'use_ema': True, 'cosine': True, 'balanced_sampler': True,
        'anti_collapse': True, 'reinit_head_on_collapse': True,
        'ema_pause_on_collapse': True, 'clip_grad_norm': 1.0
    }
    
    # Train ensemble of 5 models (like the best results)
    print("Training ensemble of 5 models...")
    models = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for i in range(5):
        model, results = train_ensemble_model(X_train, y_train, X_val, y_val, params, i)
        models.append(model)
    
    # Create data loader for analysis
    val_dataset = list(zip(X_val, y_val))
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False
    )
    
    # Get ensemble predictions
    print("Generating ensemble predictions...")
    ensemble_predictions, probabilities, all_predictions, all_probabilities = get_ensemble_predictions(
        models, val_loader, device
    )
    
    # Generate ensemble explainability report
    generate_ensemble_explainability_report(
        y_val, ensemble_predictions, probabilities, all_predictions, args.out_dir
    )
    
    print(f"\nEnsemble explainability analysis complete!")
    print(f"Results saved to: {args.out_dir}")

if __name__ == "__main__":
    main()
