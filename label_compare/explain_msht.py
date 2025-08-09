#!/usr/bin/env python3
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ts import load_data
from run_msht_ensemble import build_sequences, create_data_loaders
from model.transformers.msht_ultra_simple import UltraSimpleMSHT
from trainers import train_model


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def plot_save(figpath: str):
    os.makedirs(os.path.dirname(figpath), exist_ok=True)
    plt.tight_layout()
    plt.savefig(figpath, dpi=200, bbox_inches='tight')
    plt.close()


def aggregate_group_self_attention(outputs_list, out_dir):
    # outputs_list: list of dicts returned by model
    # Each contains 'attn_group': {group: [B, T, T]}
    if not outputs_list:
        return
    groups = list(outputs_list[0].get('attn_group', {}).keys())
    if not groups:
        return
    for g in groups:
        acc = []
        for out in outputs_list:
            attn = out['attn_group'].get(g, None)
            if attn is None:
                continue
            acc.append(attn.cpu().numpy())
        if not acc:
            continue
        A = np.concatenate(acc, axis=0)  # [N, T, T]
        A_mean = A.mean(axis=0)
        plt.figure(figsize=(6, 5))
        sns.heatmap(A_mean, cmap='viridis')
        plt.title(f'Group Self-Attention: {g}')
        plt.xlabel('Key (time)')
        plt.ylabel('Query (time)')
        plot_save(os.path.join(out_dir, f'attn_group_{g}.png'))


def aggregate_cross_group_attention(outputs_list, seq_len: int, out_dir):
    # attn_cross shape: [B, Ttot, Ttot] where Ttot = seq_len * n_groups (n_groups=4)
    if not outputs_list:
        return
    attn = None
    for out in outputs_list:
        ac = out.get('attn_cross', None)
        if ac is not None:
            attn = ac
            break
    if attn is None:
        return
    groups = ['price', 'fundamental', 'technical', 'sentiment']
    n_groups = len(groups)
    A = attn.cpu().numpy()  # [B, Ttot, Ttot]
    B, Ttot, _ = A.shape
    assert Ttot == seq_len * n_groups, 'Unexpected attention shape for cross-attn'
    # reshape to [B, g_q, t_q, g_k, t_k]
    A5 = A.reshape(B, n_groups, seq_len, n_groups, seq_len)
    # average over times -> [B, g_q, g_k]
    A_gg = A5.mean(axis=(2, 4)).mean(axis=0)  # [g_q, g_k]
    plt.figure(figsize=(5, 4))
    sns.heatmap(A_gg, xticklabels=groups, yticklabels=groups, annot=True, fmt='.3f', cmap='Blues')
    plt.title('Cross-Group Attention (avg over time)')
    plt.xlabel('Key group')
    plt.ylabel('Query group')
    plot_save(os.path.join(out_dir, 'attn_cross_groups.png'))


def compute_grad_saliency(model, device, test_loader):
    model.eval()
    all_grads = []
    all_inputs = []
    with torch.enable_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            xb.requires_grad_(True)
            out = model(xb)
            logits = out['logits'] if isinstance(out, dict) else out
            preds = torch.argmax(logits, dim=1)
            selected = logits.gather(1, preds.view(-1, 1)).sum()
            model.zero_grad(set_to_none=True)
            if xb.grad is not None:
                xb.grad.zero_()
            selected.backward()
            grads = xb.grad.detach().abs().cpu().numpy()  # [B, T, F]
            all_grads.append(grads)
            all_inputs.append(xb.detach().cpu().numpy())
    G = np.concatenate(all_grads, axis=0)
    X = np.concatenate(all_inputs, axis=0)
    return G, X  # shapes [N, T, F]


def agg_saliency_plots(G, seq_len, out_dir):
    N, T, F = G.shape
    # Feature importance (avg over time & samples)
    feat_imp = G.mean(axis=(0, 1))  # [F]
    top_idx = np.argsort(feat_imp)[::-1][:20]
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(top_idx)), feat_imp[top_idx])
    plt.xticks(range(len(top_idx)), [f'F{i}' for i in top_idx], rotation=45)
    plt.title('Top-20 Feature Importance (Grad-based)')
    plt.ylabel('Importance')
    plot_save(os.path.join(out_dir, 'saliency_top_features.png'))

    # Lag importance (avg over features & samples)
    lag_imp = G.mean(axis=(0, 2))  # [T]
    plt.figure(figsize=(8, 3))
    plt.plot(range(T), lag_imp, 'o-')
    plt.title('Lag Importance (Grad-based)')
    plt.xlabel('Time step (0..T-1)')
    plt.ylabel('Importance')
    plot_save(os.path.join(out_dir, 'saliency_lags.png'))

    # Group importance by summing feature ranges
    grp_slices = {
        'price': (0, 5),
        'fundamental': (5, 31),
        'technical': (31, 73),
        'sentiment': (73, 88),
    }
    grp_scores = {}
    for g, (s, e) in grp_slices.items():
        grp_scores[g] = float(G[:, :, s:e].mean())
    plt.figure(figsize=(5, 3))
    names = list(grp_scores.keys())
    vals = [grp_scores[k] for k in names]
    plt.bar(names, vals, color=['tab:red', 'tab:blue', 'tab:green', 'tab:gray'])
    plt.title('Group Importance (Grad-based)')
    plot_save(os.path.join(out_dir, 'saliency_groups.png'))

    # Save summary
    with open(os.path.join(out_dir, 'explain_summary.txt'), 'w') as f:
        f.write('Explainability Summary (Gradient-based)\n')
        f.write('=====================================\n\n')
        f.write('Top-20 features (by mean abs grad):\n')
        for i, idx in enumerate(top_idx):
            f.write(f'  {i+1:02d}. F{idx}: {feat_imp[idx]:.6f}\n')
        f.write('\nGroup scores (mean abs grad):\n')
        for k in names:
            f.write(f'  {k}: {grp_scores[k]:.6f}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--labeler', default='weak_supervision')
    ap.add_argument('--seed', type=int, default=789)
    ap.add_argument('--out_dir', default='outputs/explain_msht')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--seq_len', type=int, default=45)
    ap.add_argument('--d_model', type=int, default=32)
    ap.add_argument('--n_heads', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--patience', type=int, default=10)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    # Data
    X, y = load_data(args.csv, labeler=args.labeler)
    df = X.copy()
    df['label'] = y
    sequences, labels, _ = build_sequences(df, seq_len=args.seq_len, labeler=args.labeler)

    n_samples = len(sequences)
    n_train = int(0.7 * n_samples)
    n_val = int(0.15 * n_samples)
    train_sequences = sequences[:n_train]
    train_labels = labels[:n_train]
    val_sequences = sequences[n_train:n_train+n_val]
    val_labels = labels[n_train:n_train+n_val]
    test_sequences = sequences[n_train+n_val:]
    test_labels = labels[n_train+n_val:]

    train_loader, val_loader, test_loader = create_data_loaders(
        train_sequences, train_labels, val_sequences, val_labels,
        test_sequences, test_labels, args.batch_size
    )

    # Model
    model = UltraSimpleMSHT(
        input_dim=sequences.shape[-1], num_classes=len(np.unique(labels)),
        d_model=args.d_model, n_heads=args.n_heads, dropout=args.dropout,
        seq_len=args.seq_len,
    )
    model.init_classifier_with_priors(train_labels)

    _ = train_model(
        model, train_loader, val_loader, test_loader,
        loss_type='ce', device=device, epochs=args.epochs, lr=args.lr,
        patience=args.patience, label_smoothing=0.05, ce_class_weights=None,
        weight_decay=1e-4, lambda_ent=0.02, lambda_var=0.01,
        use_ema=True, balanced_sampler=True, anti_collapse=True,
        anti_collapse_patience=3, anti_collapse_boost=2.0,
        reinit_head_on_collapse=True, ema_pause_on_collapse=True,
        clip_grad_norm=1.0
    )

    model.to(device)
    model.eval()

    # Pass test set to collect attention for a few batches
    outputs_collected = []
    with torch.no_grad():
        for i, (xb, yb) in enumerate(test_loader):
            xb = xb.to(device)
            out = model(xb)
            outputs_collected.append({
                'attn_group': out.get('attn_group', {}),
                'attn_cross': out.get('attn_cross', None),
            })
            if i >= 4:
                break

    # Plot attentions
    aggregate_group_self_attention(outputs_collected, args.out_dir)
    aggregate_cross_group_attention(outputs_collected, args.seq_len, args.out_dir)

    # Gradient-based saliency
    G, X_test = compute_grad_saliency(model, device, test_loader)
    agg_saliency_plots(G, args.seq_len, args.out_dir)

    print(f'Explainability artifacts saved to: {args.out_dir}')


if __name__ == '__main__':
    main()


