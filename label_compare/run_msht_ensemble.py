#!/usr/bin/env python3
"""
MSHT Ensemble - Train multiple Ultra-Simple MSHT models and ensemble their predictions
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    matthews_corrcoef,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    log_loss,
)
import argparse
from tqdm import tqdm
import time
import json
from datetime import datetime
import pandas as pd

# Add the label_compare directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ts import load_data
from model.transformers.msht_ultra_simple import UltraSimpleMSHT
from trainers import train_model

def build_sequences(df, seq_len, labeler, scale: bool = True):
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
    
    scaler = None
    if scale:
        # Simple scaler (standardize features)
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        # Reshape for scaling
        n_samples, seq_len, n_features = sequences.shape
        sequences_reshaped = sequences.reshape(-1, n_features)
        sequences_scaled = scaler.fit_transform(sequences_reshaped)
        sequences = sequences_scaled.reshape(n_samples, seq_len, n_features)
    
    return sequences, labels, scaler

def _get_group_column_positions(num_features: int):
    """Return index ranges for groups assuming canonical ordering.
    price: 0-4, fundamental: 5-30, technical: 31-72, sentiment: 73-87
    Safeguards if num_features differs.
    """
    # Default boundaries based on known dataset layout (88 features)
    price = (0, min(5, num_features))
    fundamental = (5, min(31, num_features)) if num_features > 5 else (0, 0)
    technical = (31, min(73, num_features)) if num_features > 31 else (0, 0)
    sentiment = (73, min(88, num_features)) if num_features > 73 else (0, 0)
    return {
        'price': price,
        'fundamental': fundamental,
        'technical': technical,
        'sentiment': sentiment,
    }

def apply_feature_engineering(X: pd.DataFrame,
                             groups: list,
                             fe_pct_change: bool = False,
                             fe_rolling_zscore: int = 0,
                             fe_ewm_span: int = 0,
                             fe_lags: list = None) -> pd.DataFrame:
    """Apply light FE to selected groups in X in time order.
    - fe_ewm_span: if >0 apply EWM smoothing (span=fe_ewm_span)
    - fe_pct_change: if True apply pct_change()
    - fe_rolling_zscore: if >0 apply rolling (x-mean)/std with window
    - fe_lags: list of positive ints; append lagged copies for selected groups
    All operations are applied only to the selected group columns.
    """
    if fe_lags is None:
        fe_lags = []
    X_fe = X.copy()
    num_features = X_fe.shape[1]
    group_pos = _get_group_column_positions(num_features)

    # Resolve column indexers per group
    group_to_cols = {}
    for g in groups:
        start, end = group_pos.get(g, (0, 0))
        if end > start:
            group_to_cols[g] = X_fe.columns[start:end]
        else:
            group_to_cols[g] = []

    # Apply transforms in order: EWM -> pct_change -> rolling z-score
    # 1) EWM smoothing
    if fe_ewm_span and fe_ewm_span > 0:
        for g, cols in group_to_cols.items():
            if len(cols) == 0:
                continue
            X_fe[cols] = X_fe[cols].ewm(span=fe_ewm_span, adjust=False, ignore_na=True).mean()

    # 2) Percentage change
    if fe_pct_change:
        for g, cols in group_to_cols.items():
            if len(cols) == 0:
                continue
            X_fe[cols] = X_fe[cols].pct_change().replace([np.inf, -np.inf], np.nan)

    # 3) Rolling z-score
    if fe_rolling_zscore and fe_rolling_zscore > 1:
        w = fe_rolling_zscore
        for g, cols in group_to_cols.items():
            if len(cols) == 0:
                continue
            roll_mean = X_fe[cols].rolling(window=w, min_periods=1).mean()
            roll_std = X_fe[cols].rolling(window=w, min_periods=1).std(ddof=0)
            X_fe[cols] = (X_fe[cols] - roll_mean) / (roll_std.replace(0, np.nan))

    # 4) Append lags
    for lag in sorted([l for l in fe_lags if isinstance(l, int) and l > 0]):
        for g, cols in group_to_cols.items():
            if len(cols) == 0:
                continue
            lagged = X_fe[cols].shift(lag)
            lagged.columns = [f"{c}_lag{lag}" for c in cols]
            X_fe = pd.concat([X_fe, lagged], axis=1)

    # Clean NaNs produced by transforms (early rows)
    X_fe = X_fe.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X_fe

def scale_sequences_per_split(train_sequences: np.ndarray, val_sequences: np.ndarray):
    """Fit StandardScaler on training split only, transform both splits."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    n_train, tlen, nfeat = train_sequences.shape
    n_val = val_sequences.shape[0]
    train_2d = train_sequences.reshape(-1, nfeat)
    val_2d = val_sequences.reshape(-1, nfeat)
    train_scaled = scaler.fit_transform(train_2d).reshape(n_train, tlen, nfeat)
    val_scaled = scaler.transform(val_2d).reshape(n_val, tlen, nfeat)
    return train_scaled, val_scaled, scaler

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
    """Train a single Ultra-Simple MSHT model with given seed"""
    print(f"\n=== Training MSHT Model {model_idx+1}/{args.n_models} (seed={seed}) ===")
    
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
        group_dropout_p=args.group_dropout_p,
        residual_concat=args.residual_concat,
        mlp_head=args.mlp_head,
        long_fund_branch=args.long_fund_branch,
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
        clip_grad_norm=args.clip_grad_norm,
        attn_min_mass=args.attn_min_mass,
        attn_reg_lambda=args.attn_reg_lambda,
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

def compute_multiclass_metrics(y_true, y_pred, probs=None, num_classes=None):
    """Compute a rich set of multiclass metrics.
    probs: optional array of shape (n_samples, n_classes) for probabilistic metrics.
    """
    metrics = {}
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    metrics['precision_macro'] = p_macro
    metrics['recall_macro'] = r_macro
    metrics['f1_macro'] = f_macro
    metrics['precision_weighted'] = p_weighted
    metrics['recall_weighted'] = r_weighted
    metrics['f1_weighted'] = f_weighted
    # Confusion matrices
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)) if num_classes is not None else None)
    metrics['confusion_matrix'] = cm
    with np.errstate(all='ignore'):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    metrics['confusion_matrix_normalized'] = cm_norm
    # Probabilistic metrics when probabilities are provided
    if probs is not None:
        try:
            metrics['log_loss'] = log_loss(y_true, probs, labels=list(range(num_classes)) if num_classes is not None else None)
        except Exception:
            metrics['log_loss'] = None
        try:
            # macro ROC-AUC (one-vs-rest)
            metrics['roc_auc_macro_ovr'] = roc_auc_score(y_true, probs, multi_class='ovr', average='macro')
            metrics['roc_auc_weighted_ovr'] = roc_auc_score(y_true, probs, multi_class='ovr', average='weighted')
        except Exception:
            metrics['roc_auc_macro_ovr'] = None
            metrics['roc_auc_weighted_ovr'] = None
    # Classification report (string)
    try:
        metrics['classification_report'] = classification_report(y_true, y_pred, digits=4)
    except Exception:
        metrics['classification_report'] = ""
    return metrics

def main():
    parser = argparse.ArgumentParser(description='MSHT Ensemble')
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision', help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=45, help='Sequence length')
    parser.add_argument('--d_model', type=int, default=32, help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=2, help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--label_smoothing', type=float, default=0.05, help='Label smoothing')
    parser.add_argument('--ce_class_weights', type=str, default='auto', help='Class weights')
    parser.add_argument('--n_models', type=int, default=5, help='Number of models in ensemble')
    parser.add_argument('--seeds', type=str, default='', help='Comma-separated list of seeds to use (overrides default)')
    # Walk-forward validation options (no folds)
    parser.add_argument('--walkforward', action='store_true', help='Enable anchored walk-forward validation')
    parser.add_argument('--wf_min_train', type=int, default=2000, help='Minimum training samples before first validation window')
    parser.add_argument('--wf_val_len', type=int, default=300, help='Validation window length for each step')
    parser.add_argument('--wf_step', type=int, default=300, help='Step size to advance the window')
    parser.add_argument('--wf_max_steps', type=int, default=0, help='Optional cap on number of walk-forward steps (0 = all)')
    parser.add_argument('--out', type=str, required=True, help='Output file path')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--lambda_ent', type=float, default=0.02, help='Entropy regularization')
    parser.add_argument('--lambda_var', type=float, default=0.01, help='Variance regularization')
    parser.add_argument('--use_ema', type=bool, default=True, help='Use EMA')
    parser.add_argument('--balanced_sampler', type=bool, default=True, help='Use balanced sampler')
    parser.add_argument('--anti_collapse', type=bool, default=True, help='Use anti-collapse')
    parser.add_argument('--anti_collapse_patience', type=int, default=3, help='Anti-collapse patience')
    parser.add_argument('--anti_collapse_boost', type=float, default=2.0, help='Anti-collapse boost')
    parser.add_argument('--reinit_head_on_collapse', type=bool, default=True, help='Reinit head on collapse')
    parser.add_argument('--ema_pause_on_collapse', type=bool, default=True, help='Pause EMA on collapse')
    parser.add_argument('--clip_grad_norm', type=float, default=1.0, help='Gradient clipping')
    parser.add_argument('--group_impact', action='store_true', help='Evaluate group-level impact via occlusion on test set')
    # Feature selection (subset columns by group)
    parser.add_argument('--feature_group', type=str, default='all', choices=['all','price_tech','price_fund','price_sent'], help='Select subset of feature groups')
    # Regularizers and architecture options
    parser.add_argument('--group_dropout_p', type=float, default=0.0, help='Probability to drop technical stream during training')
    parser.add_argument('--attn_min_mass', type=float, default=0.0, help='Minimum attention mass target on fund+sent')
    parser.add_argument('--attn_reg_lambda', type=float, default=0.0, help='Strength of attention mass regularization')
    parser.add_argument('--residual_concat', action='store_true', help='Concat pooled fund/sent into classifier input')
    parser.add_argument('--mlp_head', action='store_true', help='Use MLP head instead of single Linear')
    parser.add_argument('--long_fund_branch', action='store_true', help='Enable long-horizon fund/sent branch')
    # Evaluation options
    parser.add_argument('--eval_margin_threshold', type=float, default=0.0, help='If >0, apply margin threshold on ensemble probs: if max prob < tau → class 1 (Neutral)')
    # Feature engineering flags (apply before sequence building)
    parser.add_argument('--fe_groups', type=str, default='fundamental,sentiment', help='Comma-separated groups to apply FE to (price,fundamental,technical,sentiment)')
    parser.add_argument('--fe_pct_change', action='store_true', help='Apply percentage change transform')
    parser.add_argument('--fe_rolling_zscore', type=int, default=0, help='Apply rolling z-score with this window if >0')
    parser.add_argument('--fe_ewm_span', type=int, default=0, help='Apply EWMA smoothing with this span if >0')
    parser.add_argument('--fe_lags', type=str, default='', help='Comma-separated positive integers to append as lags for selected groups')
    # Curated sentiment feature selection
    parser.add_argument('--curate_sentiment', action='store_true', help='Zero out non-curated sentiment columns after FE')
    parser.add_argument('--sent_keep', type=str, default='dir_sent,sent_score_avg,p_pos_avg,p_neg_avg,news_count,conf_side_avg', help='Comma-separated base sentiment feature names to keep (others zeroed). Lags matching kept bases are kept as well.')
    
    args = parser.parse_args()
    
    # Set device
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {args.device}")

    # Reconstruct the exact command for provenance
    run_cmd = f"python {os.path.basename(__file__)} " + " ".join(sys.argv[1:])
    
    # Load data
    print("Loading data...")
    X, y = load_data(args.csv, labeler=args.labeler)
    print(f"Final dataset: {len(X)} samples, {X.shape[1]} features")
    
    # NOTE: We keep the full feature set to preserve canonical group positions expected by the model.
    # Group selection will be applied later by zero-masking non-selected groups in the sequence tensor.

    # Optional feature engineering for selected groups before sequence building
    fe_groups = [g.strip() for g in (args.fe_groups.split(',') if args.fe_groups else []) if g.strip()]
    fe_lags = [int(x) for x in args.fe_lags.split(',') if x.strip().isdigit()] if args.fe_lags else []
    if fe_groups and (args.fe_pct_change or args.fe_rolling_zscore > 0 or args.fe_ewm_span > 0 or fe_lags):
        print(f"Applying FE to groups={fe_groups} | pct_change={args.fe_pct_change} | roll_z={args.fe_rolling_zscore} | ewm_span={args.fe_ewm_span} | lags={fe_lags}")
        X = apply_feature_engineering(
            X,
            groups=fe_groups,
            fe_pct_change=args.fe_pct_change,
            fe_rolling_zscore=args.fe_rolling_zscore,
            fe_ewm_span=args.fe_ewm_span,
            fe_lags=fe_lags,
        )
        print(f"Post-FE features: {X.shape[1]}")

    # Curate sentiment columns after FE (by name), before sequence building
    if args.curate_sentiment:
        # Base sentiment names present in dataset (superset)
        all_sent_bases = {
            'dir_sent_total','dir_sent_avg','news_count','side_total','side_avg',
            'sent_score_total','sent_score_avg','conf_side_total','conf_side_avg',
            'p_pos_avg','p_neg_avg','p_neu_avg','dir_sent','side','sent_score'
        }
        keep_bases = {b.strip() for b in (args.sent_keep.split(',') if args.sent_keep else []) if b.strip()}
        def base_name(col: str) -> str:
            # strip optional _lagN suffix
            if '_lag' in col:
                return col.split('_lag')[0]
            return col
        zero_cols = []
        for col in list(X.columns):
            b = base_name(col)
            if b in all_sent_bases and b not in keep_bases:
                zero_cols.append(col)
        if zero_cols:
            X.loc[:, zero_cols] = 0.0
            print(f"Curated sentiment: zeroed {len(zero_cols)} columns; kept bases={sorted(list(keep_bases))}")
    
    # Combine X and y into a single dataframe for build_sequences
    df = X.copy()
    df['label'] = y
    
    # Build sequences (avoid global scaling if doing walk-forward to prevent leakage)
    sequences, labels, scaler = build_sequences(
        df, seq_len=args.seq_len, labeler=args.labeler, scale=(not args.walkforward)
    )
    # Apply group selection by zero-masking non-selected groups (preserve feature ordering/count)
    if args.feature_group != 'all':
        num_feat = sequences.shape[-1]
        pos = _get_group_column_positions(num_feat)
        keep_groups = []
        if args.feature_group == 'price_tech':
            keep_groups = ['price','technical']
        elif args.feature_group == 'price_fund':
            keep_groups = ['price','fundamental']
        elif args.feature_group == 'price_sent':
            keep_groups = ['price','sentiment']
        keep_idx = []
        for g in keep_groups:
            start, end = pos[g]
            if end > start:
                keep_idx.extend(list(range(start, end)))
        # Preserve sentiment lag columns when sentiment is selected
        if 'sentiment' in keep_groups:
            col_names = [c for c in df.columns if c != 'label']
            for j, name in enumerate(col_names):
                if '_lag' in name:
                    keep_idx.append(j)
        keep_set = set(keep_idx)
        drop_idx = [i for i in range(num_feat) if i not in keep_set]
        if drop_idx:
            sequences[:, :, drop_idx] = 0.0
        print(f"Applied feature_group={args.feature_group}: zeroed {len(drop_idx)} of {num_feat} features")
    
    # If walk-forward: run anchored walk-forward validation and exit after writing results
    if args.walkforward:
        n_samples = len(sequences)
        args.input_dim = sequences.shape[-1]
        args.n_classes = len(np.unique(labels))
        print(f"Total samples: {n_samples}")

        # Seeds setup
        seeds = [42, 123, 456, 789, 999]
        if args.seeds:
            try:
                seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
            except ValueError:
                print(f"Invalid --seeds value: {args.seeds}. Falling back to defaults {seeds}")
        if args.seeds:
            args.n_models = min(args.n_models, len(seeds))

        # Generate steps
        start_t = args.wf_min_train
        val_len = args.wf_val_len
        step = max(1, args.wf_step)
        max_steps = max(0, args.wf_max_steps)

        step_metrics = []
        step_ranges = []

        from torch.utils.data import TensorDataset, DataLoader
        step_idx = 0
        t = start_t
        while t + val_len <= n_samples:
            train_idx = np.arange(0, t)
            val_idx = np.arange(t, t + val_len)
            step_ranges.append((int(train_idx[0]), int(train_idx[-1]), int(val_idx[0]), int(val_idx[-1])))

            train_seq_raw = sequences[train_idx]
            val_seq_raw = sequences[val_idx]
            train_lbl = labels[train_idx]
            val_lbl = labels[val_idx]

            # Scale per split
            train_seq, val_seq, _ = scale_sequences_per_split(train_seq_raw, val_seq_raw)

            # Create loaders for this step (use val as both val and test for evaluation)
            trX = torch.FloatTensor(train_seq)
            trY = torch.LongTensor(train_lbl)
            vaX = torch.FloatTensor(val_seq)
            vaY = torch.LongTensor(val_lbl)
            train_loader = DataLoader(TensorDataset(trX, trY), batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(vaX, vaY), batch_size=args.batch_size, shuffle=False)
            test_loader = val_loader

            # Train ensemble models for this step
            models = []
            for i in range(args.n_models):
                seed = seeds[i] if i < len(seeds) else 42 + i
                model, _ = train_single_model(train_loader, val_loader, test_loader, args, seed, i)
                models.append(model)

            # Evaluate on validation window
            ens = ensemble_predict(models, val_loader, args.device)
            true_labels = np.concatenate([y.numpy() for _, y in DataLoader(TensorDataset(vaX, vaY), batch_size=args.batch_size)])
            num_classes = args.n_classes
            metrics_majority = compute_multiclass_metrics(true_labels, ens['majority_vote'], probs=ens['ensemble_probs'], num_classes=num_classes)

            step_metrics.append({
                'step': step_idx,
                'train_end': int(train_idx[-1]),
                'val_start': int(val_idx[0]),
                'val_end': int(val_idx[-1]),
                'accuracy': metrics_majority['accuracy'],
                'mcc': metrics_majority['mcc'],
                'balanced_accuracy': metrics_majority['balanced_accuracy'],
                'f1_macro': metrics_majority['f1_macro'],
            })

            step_idx += 1
            if max_steps and step_idx >= max_steps:
                break
            t += step

        # Aggregate and write results
        accs = [m['accuracy'] for m in step_metrics]
        mccs = [m['mcc'] for m in step_metrics]
        bas = [m['balanced_accuracy'] for m in step_metrics]
        f1s = [m['f1_macro'] for m in step_metrics]

        with open(args.out, 'w') as f:
            f.write("MSHT Walk-Forward Validation Results\n")
            f.write("===============================\n\n")
            f.write(f"Script: {os.path.basename(__file__)}\n")
            run_cmd = f"python {os.path.basename(__file__)} " + " ".join(sys.argv[1:])
            f.write(f"Command: {run_cmd}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"Device: {args.device}\n")
            f.write(f"Seeds: {seeds}\n\n")

            f.write("Configuration:\n")
            f.write(f"  Walk-Forward: True\n")
            f.write(f"  Min Train: {args.wf_min_train}\n")
            f.write(f"  Val Len: {args.wf_val_len}\n")
            f.write(f"  Step: {args.wf_step}\n")
            f.write(f"  Models: {args.n_models}\n")
            f.write(f"  Labeler: {args.labeler}\n")
            f.write(f"  Seq Length: {args.seq_len}\n")
            f.write(f"  D Model: {args.d_model}\n")
            f.write(f"  N Heads: {args.n_heads}\n")
            f.write(f"  Dropout: {args.dropout}\n")
            f.write(f"  Label Smoothing: {args.label_smoothing}\n")
            f.write(f"  Batch Size: {args.batch_size}\n")
            f.write(f"  Learning Rate: {args.lr}\n")
            f.write(f"  Epochs: {args.epochs}\n")
            f.write(f"  Weight Decay: {args.weight_decay}\n\n")
        f.write("Regularizers/Architecture:\n")
        f.write(f"  Group Dropout p: {args.group_dropout_p}\n")
        f.write(f"  Attention min mass: {args.attn_min_mass}\n")
        f.write(f"  Attention reg lambda: {args.attn_reg_lambda}\n")
        f.write(f"  Residual concat: {args.residual_concat}\n\n")

        f.write("Per-Step Metrics (Majority Vote on Validation Window):\n")
        for m in step_metrics:
            f.write(
                f"  step={m['step']:02d} train_end={m['train_end']} val=[{m['val_start']},{m['val_end']}] "
                f"acc={m['accuracy']:.4f} mcc={m['mcc']:.4f} ba={m['balanced_accuracy']:.4f} f1_macro={m['f1_macro']:.4f}\n"
            )
        f.write("\n")
        f.write("Averages:\n")
        f.write(f"  Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}\n")
        f.write(f"  MCC: {np.mean(mccs):.4f} ± {np.std(mccs):.4f}\n")
        f.write(f"  Balanced Accuracy: {np.mean(bas):.4f} ± {np.std(bas):.4f}\n")
        f.write(f"  F1 Macro: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}\n")

        print(f"Walk-forward results saved to: {args.out}")
        return

    # Default path: single train/val/test split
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
    if args.seeds:
        try:
            seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
        except ValueError:
            print(f"Invalid --seeds value: {args.seeds}. Falling back to defaults {seeds}")
    # If seeds provided, limit number of models accordingly
    if args.seeds:
        args.n_models = min(args.n_models, len(seeds))
    
    print(f"\n=== Training Ensemble of {args.n_models} Ultra-Simple MSHT Models ===")
    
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
    
    # Optional: group-level impact via occlusion (price/fund/tech/sent as per model encoders)
    group_impact_results = None
    if args.group_impact and hasattr(models[0], 'group_encoders'):
        # Map model group names to feature indices in current dataset
        # Assumes columns ordering consistent with build_sequences (88 features) and groups below
        group_to_indices = {
            'price': np.arange(0, 5),            # 0..4
            'fundamental': np.arange(5, 31),     # 5..30
            'technical': np.arange(31, 73),      # 31..72
            'sentiment': np.arange(73, 88),      # 73..87
        }
        # Build a single tensor of test inputs
        test_X_all = []
        for batch_x, _ in test_loader:
            test_X_all.append(batch_x)
        test_X_all = torch.cat(test_X_all, dim=0)

        base_probs_list = []
        with torch.no_grad():
            for m in models:
                base_logits = m(test_X_all.to(args.device))
                if isinstance(base_logits, dict):
                    base_logits = base_logits.get('logits', base_logits.get('prediction', base_logits))
                base_probs_list.append(torch.softmax(base_logits, dim=-1).cpu().numpy())
        base_probs = np.mean(np.stack(base_probs_list, axis=0), axis=0)
        base_preds = np.argmax(base_probs, axis=1)
        base_mcc = matthews_corrcoef(true_labels, base_preds)

        group_impact = {}
        for gname, idxs in group_to_indices.items():
            X_occluded = test_X_all.clone()
            X_occluded[:, :, idxs] = 0.0
            with torch.no_grad():
                probs_list = []
                for m in models:
                    logits = m(X_occluded.to(args.device))
                    if isinstance(logits, dict):
                        logits = logits.get('logits', logits.get('prediction', logits))
                    probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
                probs = np.mean(np.stack(probs_list, axis=0), axis=0)
            preds = np.argmax(probs, axis=1)
            mcc = matthews_corrcoef(true_labels, preds)
            group_impact[gname] = {
                'delta_mcc': float(base_mcc - mcc),
                'mcc_with_occlusion': float(mcc),
            }
        group_impact_results = {
            'base_mcc': float(base_mcc),
            'group_impact': group_impact,
        }
    
    # Evaluate ensemble methods (rich metrics)
    num_classes = args.n_classes
    metrics_majority = compute_multiclass_metrics(
        true_labels, ensemble_results['majority_vote'], probs=ensemble_results['ensemble_probs'], num_classes=num_classes
    )
    metrics_avg = compute_multiclass_metrics(
        true_labels, ensemble_results['average_probs'], probs=ensemble_results['ensemble_probs'], num_classes=num_classes
    )
    metrics_margin = None
    if args.eval_margin_threshold and args.eval_margin_threshold > 0 and 'ensemble_probs' in ensemble_results:
        probs = ensemble_results['ensemble_probs']
        pred_argmax = np.argmax(probs, axis=1)
        pred_conf = probs[np.arange(len(probs)), pred_argmax]
        # Class 1 assumed to be Neutral
        preds_margin = pred_argmax.copy()
        preds_margin[pred_conf < args.eval_margin_threshold] = 1
        metrics_margin = compute_multiclass_metrics(true_labels, preds_margin, probs=probs, num_classes=num_classes)
    majority_mcc = metrics_majority['mcc']
    majority_f1_macro = metrics_majority['f1_macro']
    majority_ba = metrics_majority['balanced_accuracy']
    avg_mcc = metrics_avg['mcc']
    avg_f1_macro = metrics_avg['f1_macro']
    avg_ba = metrics_avg['balanced_accuracy']
    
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
    
    # Find best individual model by MCC
    best_idx = int(np.argmax(individual_mccs)) if len(individual_mccs) > 0 else 0
    best_indiv_probs = ensemble_results['individual_probs'][best_idx] if len(ensemble_results['individual_probs']) > 0 else None
    best_indiv_preds = ensemble_results['individual_preds'][best_idx] if len(ensemble_results['individual_preds']) > 0 else None
    best_metrics = compute_multiclass_metrics(true_labels, best_indiv_preds, probs=best_indiv_probs, num_classes=args.n_classes)
    
    # Save results
    with open(args.out, 'w') as f:
        f.write(f"MSHT Ensemble Results\n")
        f.write(f"===================\n\n")
        f.write(f"Script: {os.path.basename(__file__)}\n")
        f.write(f"Command: {run_cmd}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Device: {args.device}\n")
        f.write(f"Seeds: {seeds}\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Models: {args.n_models}\n")
        f.write(f"  Model Type: Ultra-Simple MSHT\n")
        f.write(f"  Labeler: {args.labeler}\n")
        f.write(f"  Seq Length: {args.seq_len}\n")
        f.write(f"  D Model: {args.d_model}\n")
        f.write(f"  N Heads: {args.n_heads}\n")
        f.write(f"  Dropout: {args.dropout}\n")
        f.write(f"  Label Smoothing: {args.label_smoothing}\n")
        f.write(f"  Batch Size: {args.batch_size}\n")
        f.write(f"  Learning Rate: {args.lr}\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Weight Decay: {args.weight_decay}\n")
        f.write(f"  Lambda Entropy: {args.lambda_ent}\n")
        f.write(f"  Lambda Variance: {args.lambda_var}\n")
        f.write(f"  Use EMA: {args.use_ema}\n")
        f.write(f"  Balanced Sampler: {args.balanced_sampler}\n")
        f.write(f"  Anti-collapse: {args.anti_collapse}\n")
        f.write(f"  Anti-collapse Patience: {args.anti_collapse_patience}\n")
        f.write(f"  Anti-collapse Boost: {args.anti_collapse_boost}\n")
        f.write(f"  Reinit Head on Collapse: {args.reinit_head_on_collapse}\n")
        f.write(f"  EMA Pause on Collapse: {args.ema_pause_on_collapse}\n")
        f.write(f"  Clip Grad Norm: {args.clip_grad_norm}\n\n")
        # FE configuration logging
        f.write("Feature Engineering:\n")
        f.write(f"  FE Groups: {fe_groups}\n")
        f.write(f"  FE pct_change: {args.fe_pct_change}\n")
        f.write(f"  FE rolling_zscore: {args.fe_rolling_zscore}\n")
        f.write(f"  FE ewm_span: {args.fe_ewm_span}\n")
        f.write(f"  FE lags: {fe_lags}\n\n")
        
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
        if metrics_margin is not None:
            f.write(f"  Margin(tau={args.eval_margin_threshold:.2f}): MCC={metrics_margin['mcc']:.4f}, F1_macro={metrics_margin['f1_macro']:.4f}, BA={metrics_margin['balanced_accuracy']:.4f}\n\n")

        # Detailed metrics sections
        def write_cm(fh, cm, title):
            fh.write(f"{title}\n")
            for row in cm:
                fh.write("  " + "\t".join(f"{int(v):d}" for v in row) + "\n")
            fh.write("\n")
        def write_cm_float(fh, cm, title):
            fh.write(f"{title}\n")
            for row in cm:
                fh.write("  " + "\t".join(f"{v:.4f}" if np.isfinite(v) else "nan" for v in row) + "\n")
            fh.write("\n")

        f.write("Ensemble Detailed Metrics (Majority Vote)\n")
        f.write(f"  Accuracy: {metrics_majority['accuracy']:.4f}\n")
        f.write(f"  MCC: {metrics_majority['mcc']:.4f}\n")
        f.write(f"  Balanced Accuracy: {metrics_majority['balanced_accuracy']:.4f}\n")
        f.write(f"  Precision (macro): {metrics_majority['precision_macro']:.4f}\n")
        f.write(f"  Recall (macro): {metrics_majority['recall_macro']:.4f}\n")
        f.write(f"  F1 (macro): {metrics_majority['f1_macro']:.4f}\n")
        f.write(f"  Precision (weighted): {metrics_majority['precision_weighted']:.4f}\n")
        f.write(f"  Recall (weighted): {metrics_majority['recall_weighted']:.4f}\n")
        f.write(f"  F1 (weighted): {metrics_majority['f1_weighted']:.4f}\n")
        if metrics_majority.get('log_loss') is not None:
            f.write(f"  Log Loss: {metrics_majority['log_loss']:.4f}\n")
        if metrics_majority.get('roc_auc_macro_ovr') is not None:
            f.write(f"  ROC-AUC (macro, OVR): {metrics_majority['roc_auc_macro_ovr']:.4f}\n")
            f.write(f"  ROC-AUC (weighted, OVR): {metrics_majority['roc_auc_weighted_ovr']:.4f}\n")
        f.write("\n")
        write_cm(f, metrics_majority['confusion_matrix'], "Confusion Matrix (counts)")
        write_cm_float(f, metrics_majority['confusion_matrix_normalized'], "Confusion Matrix (row-normalized)")
        f.write("Classification Report (Majority Vote):\n")
        f.write(metrics_majority['classification_report'] + "\n\n")

        f.write("Ensemble Detailed Metrics (Average Probabilities)\n")
        f.write(f"  Accuracy: {metrics_avg['accuracy']:.4f}\n")
        f.write(f"  MCC: {metrics_avg['mcc']:.4f}\n")
        f.write(f"  Balanced Accuracy: {metrics_avg['balanced_accuracy']:.4f}\n")
        f.write(f"  Precision (macro): {metrics_avg['precision_macro']:.4f}\n")
        f.write(f"  Recall (macro): {metrics_avg['recall_macro']:.4f}\n")
        f.write(f"  F1 (macro): {metrics_avg['f1_macro']:.4f}\n")
        f.write(f"  Precision (weighted): {metrics_avg['precision_weighted']:.4f}\n")
        f.write(f"  Recall (weighted): {metrics_avg['recall_weighted']:.4f}\n")
        f.write(f"  F1 (weighted): {metrics_avg['f1_weighted']:.4f}\n")
        if metrics_avg.get('log_loss') is not None:
            f.write(f"  Log Loss: {metrics_avg['log_loss']:.4f}\n")
        if metrics_avg.get('roc_auc_macro_ovr') is not None:
            f.write(f"  ROC-AUC (macro, OVR): {metrics_avg['roc_auc_macro_ovr']:.4f}\n")
            f.write(f"  ROC-AUC (weighted, OVR): {metrics_avg['roc_auc_weighted_ovr']:.4f}\n")
        f.write("\n")
        write_cm(f, metrics_avg['confusion_matrix'], "Confusion Matrix (counts)")
        write_cm_float(f, metrics_avg['confusion_matrix_normalized'], "Confusion Matrix (row-normalized)")
        f.write("Classification Report (Average Probabilities):\n")
        f.write(metrics_avg['classification_report'] + "\n\n")

        if metrics_margin is not None:
            f.write("Ensemble Detailed Metrics (Margin Threshold)\n")
            f.write(f"  tau: {args.eval_margin_threshold:.2f}\n")
            f.write(f"  Accuracy: {metrics_margin['accuracy']:.4f}\n")
            f.write(f"  MCC: {metrics_margin['mcc']:.4f}\n")
            f.write(f"  Balanced Accuracy: {metrics_margin['balanced_accuracy']:.4f}\n")
            f.write(f"  Precision (macro): {metrics_margin['precision_macro']:.4f}\n")
            f.write(f"  Recall (macro): {metrics_margin['recall_macro']:.4f}\n")
            f.write(f"  F1 (macro): {metrics_margin['f1_macro']:.4f}\n")
            if metrics_margin.get('log_loss') is not None:
                f.write(f"  Log Loss: {metrics_margin['log_loss']:.4f}\n")
            if metrics_margin.get('roc_auc_macro_ovr') is not None:
                f.write(f"  ROC-AUC (macro, OVR): {metrics_margin['roc_auc_macro_ovr']:.4f}\n")
                f.write(f"  ROC-AUC (weighted, OVR): {metrics_margin['roc_auc_weighted_ovr']:.4f}\n")
            f.write("\n")
            write_cm(f, metrics_margin['confusion_matrix'], "Confusion Matrix (counts)")
            write_cm_float(f, metrics_margin['confusion_matrix_normalized'], "Confusion Matrix (row-normalized)")
            f.write("Classification Report (Margin Threshold):\n")
            f.write(metrics_margin['classification_report'] + "\n\n")

        # Best individual model detailed metrics
        f.write(f"Best Individual Model Detailed Metrics (Model {best_idx+1})\n")
        f.write(f"  Accuracy: {best_metrics['accuracy']:.4f}\n")
        f.write(f"  MCC: {best_metrics['mcc']:.4f}\n")
        f.write(f"  Balanced Accuracy: {best_metrics['balanced_accuracy']:.4f}\n")
        f.write(f"  Precision (macro): {best_metrics['precision_macro']:.4f}\n")
        f.write(f"  Recall (macro): {best_metrics['recall_macro']:.4f}\n")
        f.write(f"  F1 (macro): {best_metrics['f1_macro']:.4f}\n")
        if best_metrics.get('log_loss') is not None:
            f.write(f"  Log Loss: {best_metrics['log_loss']:.4f}\n")
        if best_metrics.get('roc_auc_macro_ovr') is not None:
            f.write(f"  ROC-AUC (macro, OVR): {best_metrics['roc_auc_macro_ovr']:.4f}\n")
            f.write(f"  ROC-AUC (weighted, OVR): {best_metrics['roc_auc_weighted_ovr']:.4f}\n")
        f.write("\n")
        write_cm(f, best_metrics['confusion_matrix'], "Confusion Matrix (counts)")
        write_cm_float(f, best_metrics['confusion_matrix_normalized'], "Confusion Matrix (row-normalized)")
        f.write("Classification Report (Best Individual):\n")
        f.write(best_metrics['classification_report'] + "\n\n")
        
        f.write(f"Training Times:\n")
        f.write(f"  Individual: {train_times}\n")
        f.write(f"  Total Time: {sum(train_times):.1f}s\n")
        f.write(f"  Average Time: {np.mean(train_times):.1f}s ± {np.std(train_times):.1f}s\n")
        if group_impact_results is not None:
            f.write("\nGroup Impact via Occlusion (Delta MCC when zeroing group features):\n")
            f.write(f"  Base MCC (no occlusion): {group_impact_results['base_mcc']:.4f}\n")
            for gname, vals in group_impact_results['group_impact'].items():
                f.write(f"  {gname:12s} DeltaMCC={vals['delta_mcc']:.4f} | MCC_occluded={vals['mcc_with_occlusion']:.4f}\n")

    # Also write a JSON sidecar with full provenance for reproducibility
    try:
        import sklearn as sk
        meta = {
            "script": os.path.basename(__file__),
            "command": run_cmd,
            "timestamp": datetime.now().isoformat(),
            "device": str(args.device),
            "seeds": seeds,
            "data_csv": args.csv,
            "labeler": args.labeler,
            "model": "UltraSimpleMSHT",
            "args": {
                "seq_len": args.seq_len,
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "dropout": args.dropout,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "epochs": args.epochs,
                "patience": args.patience,
                "label_smoothing": args.label_smoothing,
                "ce_class_weights": args.ce_class_weights,
                "weight_decay": args.weight_decay,
                "lambda_ent": args.lambda_ent,
                "lambda_var": args.lambda_var,
                "use_ema": args.use_ema,
                "balanced_sampler": args.balanced_sampler,
                "anti_collapse": args.anti_collapse,
                "anti_collapse_patience": args.anti_collapse_patience,
                "anti_collapse_boost": args.anti_collapse_boost,
                "reinit_head_on_collapse": args.reinit_head_on_collapse,
                "ema_pause_on_collapse": args.ema_pause_on_collapse,
                "clip_grad_norm": args.clip_grad_norm,
                "fe_groups": fe_groups,
                "fe_pct_change": args.fe_pct_change,
                "fe_rolling_zscore": args.fe_rolling_zscore,
                "fe_ewm_span": args.fe_ewm_span,
                "fe_lags": fe_lags,
            },
            "versions": {
                "python": sys.version,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "sklearn": sk.__version__,
            },
        }
        meta_path = (
            args.out[:-4] + ".meta.json" if args.out.lower().endswith(".txt") else args.out + ".meta.json"
        )
        with open(meta_path, "w") as mf:
            json.dump(meta, mf, indent=2)
    except Exception:
        pass
    
    # Print summary
    print(f"\n=== MSHT ENSEMBLE RESULTS SUMMARY ===")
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