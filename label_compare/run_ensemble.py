#!/usr/bin/env python3
"""
Train and evaluate TFT-LSTM Ensemble Model
"""

import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import matthews_corrcoef, f1_score, balanced_accuracy_score, classification_report, confusion_matrix

from data_ts import load_data
from model.ensemble_tft_lstm import EnsembleTFTLSTM, AdaptiveEnsemble

def create_sequences(X, y, seq_len=60):
    """Create sequences for model input."""
    X_seq = []
    y_seq = []
    
    for i in range(seq_len, len(X)):
        X_seq.append(X[i-seq_len:i].values)
        y_seq.append(y.iloc[i])
    
    return np.array(X_seq), np.array(y_seq)

def train_ensemble(model, train_loader, val_loader, device, epochs=30, lr=1e-3):
    """Train the ensemble model."""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_mcc = -1.0
    best_model_state = None
    patience = 8
    patience_counter = 0
    
    print(f"Training Ensemble for {epochs} epochs...")
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_preds = []
        train_targets = []
        
        for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(x_batch)
            
            # Main classification loss
            main_loss = criterion(outputs['logits'], y_batch)
            
            # Additional losses
            diversity_loss = outputs.get('diversity_loss', 0)
            balance_loss = outputs.get('balance_loss', 0)
            
            # Combined loss
            total_loss = main_loss + 0.1 * diversity_loss + 0.01 * balance_loss
            
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += total_loss.item()
            train_preds.extend(torch.argmax(outputs['logits'], dim=1).cpu().numpy())
            train_targets.extend(y_batch.cpu().numpy())
            
            # Update adaptive performance if using AdaptiveEnsemble
            if isinstance(model, AdaptiveEnsemble) and batch_idx % 10 == 0:
                with torch.no_grad():
                    lstm_acc = (torch.argmax(outputs['lstm_logits'], dim=1) == y_batch).float().mean().item()
                    tft_acc = (torch.argmax(outputs['tft_logits'], dim=1) == y_batch).float().mean().item()
                    model.update_performance(lstm_acc, tft_acc)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        val_contributions = []
        
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                
                outputs = model(x_batch)
                
                main_loss = criterion(outputs['logits'], y_batch)
                diversity_loss = outputs.get('diversity_loss', 0)
                balance_loss = outputs.get('balance_loss', 0)
                
                total_loss = main_loss + 0.1 * diversity_loss + 0.01 * balance_loss
                val_loss += total_loss.item()
                
                val_preds.extend(torch.argmax(outputs['logits'], dim=1).cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())
                
                # Track model contributions
                contributions = model.get_model_contributions(x_batch)
                val_contributions.append(contributions)
        
        # Calculate metrics
        train_mcc = matthews_corrcoef(train_targets, train_preds)
        val_mcc = matthews_corrcoef(val_targets, val_preds)
        val_f1_macro = f1_score(val_targets, val_preds, average='macro')
        val_ba = balanced_accuracy_score(val_targets, val_preds)
        
        # Average contributions
        avg_contributions = {}
        if val_contributions:
            for key in val_contributions[0].keys():
                avg_contributions[key] = np.mean([c[key] for c in val_contributions])
        
        # Update learning rate
        scheduler.step()
        
        # Print progress
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss/len(val_loader):.4f} | "
              f"Train MCC: {train_mcc:.4f} | "
              f"Val MCC: {val_mcc:.4f} | "
              f"Val F1: {val_f1_macro:.4f} | "
              f"Agreement: {avg_contributions.get('agreement', 0):.3f}")
        
        # Early stopping
        if val_mcc > best_val_mcc:
            best_val_mcc = val_mcc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_mcc

def evaluate_ensemble(model, test_loader, device):
    """Evaluate the ensemble model."""
    
    model.eval()
    test_preds = []
    test_targets = []
    test_probs = []
    all_contributions = []
    
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            
            outputs = model(x_batch)
            logits = outputs['logits']
            
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(y_batch.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
            
            # Track model contributions
            contributions = model.get_model_contributions(x_batch)
            all_contributions.append(contributions)
    
    # Calculate metrics
    test_mcc = matthews_corrcoef(test_targets, test_preds)
    test_f1_macro = f1_score(test_targets, test_preds, average='macro')
    test_f1_weighted = f1_score(test_targets, test_preds, average='weighted')
    test_ba = balanced_accuracy_score(test_targets, test_preds)
    test_accuracy = np.mean(np.array(test_targets) == np.array(test_preds))
    
    # Average contributions
    avg_contributions = {}
    if all_contributions:
        for key in all_contributions[0].keys():
            avg_contributions[key] = np.mean([c[key] for c in all_contributions])
    
    return {
        'mcc': test_mcc,
        'f1_macro': test_f1_macro,
        'f1_weighted': test_f1_weighted,
        'balanced_accuracy': test_ba,
        'accuracy': test_accuracy,
        'predictions': test_preds,
        'targets': test_targets,
        'probabilities': test_probs,
        'contributions': avg_contributions
    }

def main():
    parser = argparse.ArgumentParser(description='Train TFT-LSTM Ensemble')
    parser.add_argument('--csv', type=str, default='../Dataset_Cleaned.csv', help='Path to dataset CSV')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=60, help='Sequence length')
    parser.add_argument('--lstm_hidden', type=int, default=128, help='LSTM hidden size')
    parser.add_argument('--lstm_layers', type=int, default=2, help='LSTM layers')
    parser.add_argument('--tft_d_model', type=int, default=128, help='TFT d_model')
    parser.add_argument('--tft_heads', type=int, default=8, help='TFT attention heads')
    parser.add_argument('--tft_layers', type=int, default=3, help='TFT layers')
    parser.add_argument('--ensemble_method', type=str, default='weighted', 
                       choices=['weighted', 'fusion', 'stacking', 'average'],
                       help='Ensemble combination method')
    parser.add_argument('--adaptive', action='store_true', help='Use adaptive ensemble')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--out', type=str, default='outputs/09_ensemble_tft_lstm_test.txt', help='Output file')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print(f"Loading data from {args.csv}...")
    X, y = load_data(args.csv, args.labeler)
    print(f"Dataset shape: {X.shape}, Labels: {y.shape}")
    print(f"Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), 
        index=X.index, 
        columns=X.columns
    )
    
    # Create sequences
    print(f"Creating sequences with length {args.seq_len}...")
    X_seq, y_seq = create_sequences(X_scaled, y, args.seq_len)
    print(f"Sequence shape: {X_seq.shape}, Sequence labels: {y_seq.shape}")
    
    # Train/Val/Test split (chronological)
    n_samples = len(X_seq)
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)
    
    X_train = X_seq[:train_size]
    y_train = y_seq[:train_size]
    X_val = X_seq[train_size:train_size+val_size]
    y_val = y_seq[train_size:train_size+val_size]
    X_test = X_seq[train_size+val_size:]
    y_test = y_seq[train_size+val_size:]
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create ensemble model
    print(f"Creating {args.ensemble_method} ensemble model...")
    if args.adaptive:
        model = AdaptiveEnsemble(
            input_dim=X.shape[1],
            num_classes=len(np.unique(y)),
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            tft_d_model=args.tft_d_model,
            tft_n_heads=args.tft_heads,
            tft_n_layers=args.tft_layers,
            ensemble_method=args.ensemble_method
        )
    else:
        model = EnsembleTFTLSTM(
            input_dim=X.shape[1],
            num_classes=len(np.unique(y)),
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            tft_d_model=args.tft_d_model,
            tft_n_heads=args.tft_heads,
            tft_n_layers=args.tft_layers,
            ensemble_method=args.ensemble_method
        )
    
    # Initialize with class priors
    model.init_classifier_with_priors(y_train)
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    start_time = time.time()
    model, best_val_mcc = train_ensemble(
        model, train_loader, val_loader, device, 
        epochs=args.epochs, lr=args.lr
    )
    training_time = time.time() - start_time
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = evaluate_ensemble(model, test_loader, device)
    
    # Print results
    print("\n" + "="*60)
    print("ENSEMBLE TFT-LSTM RESULTS")
    print("="*60)
    print(f"Test MCC: {test_results['mcc']:.4f}")
    print(f"Test F1 Macro: {test_results['f1_macro']:.4f}")
    print(f"Test F1 Weighted: {test_results['f1_weighted']:.4f}")
    print(f"Test Balanced Accuracy: {test_results['balanced_accuracy']:.4f}")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Training Time: {training_time:.1f}s")
    
    # Model contributions
    contributions = test_results['contributions']
    print(f"\nModel Analysis:")
    print(f"LSTM-TFT Agreement: {contributions.get('agreement', 0):.3f}")
    print(f"LSTM Confidence: {contributions.get('lstm_confidence', 0):.3f}")
    print(f"TFT Confidence: {contributions.get('tft_confidence', 0):.3f}")
    print(f"LSTM Entropy: {contributions.get('lstm_entropy', 0):.3f}")
    print(f"TFT Entropy: {contributions.get('tft_entropy', 0):.3f}")
    
    # Confusion Matrix
    cm = confusion_matrix(test_results['targets'], test_results['predictions'])
    print(f"\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print(f"\nClassification Report:")
    print(classification_report(
        test_results['targets'], 
        test_results['predictions'],
        target_names=['Down', 'Neutral', 'Up']
    ))
    
    # Save results
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write("ENSEMBLE TFT-LSTM MODEL RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Ensemble Method: {args.ensemble_method}\n")
        f.write(f"Adaptive: {args.adaptive}\n")
        f.write(f"Labeler: {args.labeler}\n")
        f.write(f"Sequence Length: {args.seq_len}\n")
        f.write(f"LSTM Hidden: {args.lstm_hidden}, Layers: {args.lstm_layers}\n")
        f.write(f"TFT d_model: {args.tft_d_model}, Heads: {args.tft_heads}, Layers: {args.tft_layers}\n")
        f.write(f"Epochs: {args.epochs}, Learning Rate: {args.lr}\n")
        f.write(f"Batch Size: {args.batch_size}\n\n")
        
        f.write("PERFORMANCE METRICS:\n")
        f.write(f"Test MCC: {test_results['mcc']:.4f}\n")
        f.write(f"Test F1 Macro: {test_results['f1_macro']:.4f}\n")
        f.write(f"Test F1 Weighted: {test_results['f1_weighted']:.4f}\n")
        f.write(f"Test Balanced Accuracy: {test_results['balanced_accuracy']:.4f}\n")
        f.write(f"Test Accuracy: {test_results['accuracy']:.4f}\n")
        f.write(f"Training Time: {training_time:.1f}s\n\n")
        
        f.write("MODEL ANALYSIS:\n")
        f.write(f"LSTM-TFT Agreement: {contributions.get('agreement', 0):.3f}\n")
        f.write(f"LSTM Confidence: {contributions.get('lstm_confidence', 0):.3f}\n")
        f.write(f"TFT Confidence: {contributions.get('tft_confidence', 0):.3f}\n")
        f.write(f"LSTM Entropy: {contributions.get('lstm_entropy', 0):.3f}\n")
        f.write(f"TFT Entropy: {contributions.get('tft_entropy', 0):.3f}\n\n")
        
        f.write("CONFUSION MATRIX:\n")
        f.write(f"{cm}\n\n")
        
        f.write("CLASSIFICATION REPORT:\n")
        f.write(classification_report(
            test_results['targets'], 
            test_results['predictions'],
            target_names=['Down', 'Neutral', 'Up']
        ))
    
    print(f"\nResults saved to {args.out}")

if __name__ == "__main__":
    main()