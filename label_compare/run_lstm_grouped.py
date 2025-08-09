#!/usr/bin/env python3
"""
Run Grouped LSTM Model with Feature Categorization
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
from model.lstm_grouped import GroupedLSTMModel
# from utils_metrics import compute_mcc, compute_balanced_accuracy

def create_sequences(X, y, seq_len=60):
    """Create sequences for LSTM input."""
    X_seq = []
    y_seq = []
    
    for i in range(seq_len, len(X)):
        X_seq.append(X[i-seq_len:i].values)
        y_seq.append(y.iloc[i])
    
    return np.array(X_seq), np.array(y_seq)

def train_grouped_lstm(model, train_loader, val_loader, device, epochs=20, lr=1e-3):
    """Train the Grouped LSTM model."""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_mcc = -1.0
    best_model_state = None
    
    print(f"Training Grouped LSTM for {epochs} epochs...")
    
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
            
            # Extract logits from model output
            if isinstance(outputs, dict):
                logits = outputs['logits']
                balance_loss = outputs.get('balance_loss', 0)
            else:
                logits = outputs
                balance_loss = 0
            
            loss = criterion(logits, y_batch) + 0.01 * balance_loss
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            train_targets.extend(y_batch.cpu().numpy())
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                
                outputs = model(x_batch)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                    balance_loss = outputs.get('balance_loss', 0)
                else:
                    logits = outputs
                    balance_loss = 0
                
                loss = criterion(logits, y_batch) + 0.01 * balance_loss
                val_loss += loss.item()
                
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())
        
        # Calculate metrics
        train_mcc = matthews_corrcoef(train_targets, train_preds)
        val_mcc = matthews_corrcoef(val_targets, val_preds)
        val_f1_macro = f1_score(val_targets, val_preds, average='macro')
        val_ba = balanced_accuracy_score(val_targets, val_preds)
        
        # Update learning rate
        scheduler.step()
        
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss/len(val_loader):.4f} | "
              f"Train MCC: {train_mcc:.4f} | "
              f"Val MCC: {val_mcc:.4f} | "
              f"Val F1: {val_f1_macro:.4f} | "
              f"Val BA: {val_ba:.4f}")
        
        # Save best model
        if val_mcc > best_val_mcc:
            best_val_mcc = val_mcc
            best_model_state = model.state_dict().copy()
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_mcc

def evaluate_model(model, test_loader, device):
    """Evaluate the model on test set."""
    
    model.eval()
    test_preds = []
    test_targets = []
    test_probs = []
    
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            
            outputs = model(x_batch)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(y_batch.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
    
    # Calculate metrics
    test_mcc = matthews_corrcoef(test_targets, test_preds)
    test_f1_macro = f1_score(test_targets, test_preds, average='macro')
    test_f1_weighted = f1_score(test_targets, test_preds, average='weighted')
    test_ba = balanced_accuracy_score(test_targets, test_preds)
    test_accuracy = np.mean(np.array(test_targets) == np.array(test_preds))
    
    return {
        'mcc': test_mcc,
        'f1_macro': test_f1_macro,
        'f1_weighted': test_f1_weighted,
        'balanced_accuracy': test_ba,
        'accuracy': test_accuracy,
        'predictions': test_preds,
        'targets': test_targets,
        'probabilities': test_probs
    }

def main():
    parser = argparse.ArgumentParser(description='Train Grouped LSTM Model')
    parser.add_argument('--csv', type=str, default='../Dataset_Cleaned.csv', help='Path to dataset CSV')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=60, help='Sequence length')
    parser.add_argument('--hidden_size', type=int, default=128, help='Hidden size')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--out', type=str, default='outputs/08_lstm_grouped_weak_supervision_test.txt', help='Output file')
    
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
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train), 
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val), 
        torch.LongTensor(y_val)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test), 
        torch.LongTensor(y_test)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print("Creating Grouped LSTM model...")
    model = GroupedLSTMModel(
        input_dim=X.shape[1],
        num_classes=len(np.unique(y)),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout
    )
    
    # Initialize with class priors
    model.init_classifier_with_priors(y_train)
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    start_time = time.time()
    model, best_val_mcc = train_grouped_lstm(
        model, train_loader, val_loader, device, 
        epochs=args.epochs, lr=args.lr
    )
    training_time = time.time() - start_time
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = evaluate_model(model, test_loader, device)
    
    # Print results
    print("\n" + "="*60)
    print("GROUPED LSTM RESULTS")
    print("="*60)
    print(f"Test MCC: {test_results['mcc']:.4f}")
    print(f"Test F1 Macro: {test_results['f1_macro']:.4f}")
    print(f"Test F1 Weighted: {test_results['f1_weighted']:.4f}")
    print(f"Test Balanced Accuracy: {test_results['balanced_accuracy']:.4f}")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Training Time: {training_time:.1f}s")
    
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
        f.write("GROUPED LSTM MODEL RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: lstm_grouped\n")
        f.write(f"Labeler: {args.labeler}\n")
        f.write(f"Sequence Length: {args.seq_len}\n")
        f.write(f"Hidden Size: {args.hidden_size}\n")
        f.write(f"Num Layers: {args.num_layers}\n")
        f.write(f"Dropout: {args.dropout}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Learning Rate: {args.lr}\n")
        f.write(f"Batch Size: {args.batch_size}\n\n")
        
        f.write("PERFORMANCE METRICS:\n")
        f.write(f"Test MCC: {test_results['mcc']:.4f}\n")
        f.write(f"Test F1 Macro: {test_results['f1_macro']:.4f}\n")
        f.write(f"Test F1 Weighted: {test_results['f1_weighted']:.4f}\n")
        f.write(f"Test Balanced Accuracy: {test_results['balanced_accuracy']:.4f}\n")
        f.write(f"Test Accuracy: {test_results['accuracy']:.4f}\n")
        f.write(f"Training Time: {training_time:.1f}s\n\n")
        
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