# model/lstm.py
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

def _set_seed(seed:int=42):
    import random, os
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); 
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class LSTMClassifier(nn.Module):
    def __init__(self, n_features:int, hidden:int=64, num_layers:int=1, dropout:float=0.0, n_classes:int=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers>1 else 0.0, bidirectional=False)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):           # x: (B, T, F)
        out, _ = self.lstm(x)       # (B, T, H)
        last = out[:, -1, :]        # (B, H)
        logits = self.head(last)    # (B, C)
        return {'logits': logits}
    
    def init_classifier_with_priors(self, y_train):
        """Initialize classifier with class priors."""
        if y_train is not None:
            class_counts = torch.bincount(torch.tensor(y_train, dtype=torch.long))
            class_probs = class_counts.float() / class_counts.sum()
            log_priors = torch.log(class_probs + 1e-8)
            
            with torch.no_grad():
                self.head.bias.data = log_priors
    
    def get_representation(self, x):
        """Get learned representations."""
        out, _ = self.lstm(x)       # (B, T, H)
        last = out[:, -1, :]        # (B, H)
        return last

def make_sequences(X: np.ndarray, y: np.ndarray, seq_len:int=30) -> Tuple[np.ndarray, np.ndarray]:
    # X: (N, F), y: (N,), build samples for t >= seq_len-1 with window [t-seq_len+1..t]
    N, F = X.shape
    if N < seq_len: 
        return np.empty((0, seq_len, F), dtype=np.float32), np.empty((0,), dtype=np.int64)
    Xseq = np.stack([X[i-seq_len+1:i+1] for i in range(seq_len-1, N)], axis=0)
    yseq = y[seq_len-1:]
    return Xseq.astype(np.float32), yseq.astype(np.int64)

def train_eval_lstm(X_tr, y_tr, X_te, y_te,
                    seq_len:int=30, hidden:int=64, num_layers:int=1, dropout:float=0.0,
                    lr:float=1e-3, epochs:int=20, batch_size:int=64, seed:int=42):
    """
    Train LSTM on time windows built from X_tr, evaluate on X_te. 
    Returns (y_pred, proba) on the test portion.
    """
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # build sequences separately on train/test to avoid leakage
    Xtr_seq, ytr_seq = make_sequences(X_tr.values, y_tr.values, seq_len=seq_len)
    Xte_seq, yte_seq = make_sequences(X_te.values, y_te.values, seq_len=seq_len)

    # edge cases: need at least 2 classes to train
    if len(np.unique(ytr_seq)) < 2 or len(Xtr_seq)==0 or len(Xte_seq)==0:
        # fall back to majority on test
        if len(ytr_seq)==0:
            y_pred = np.full(len(yte_seq), 1, dtype=int)
            proba = np.tile(np.array([1/3,1/3,1/3]), (len(y_pred),1))
        else:
            majority = np.bincount(ytr_seq).argmax()
            y_pred = np.full(len(yte_seq), majority, dtype=int)
            proba = np.zeros((len(y_pred), 3), dtype=float)
            proba[:, majority] = 1.0
        # Need to align back to original test index (drop first seq_len-1)
        pad = np.full(seq_len-1, fill_value=np.nan)
        return y_pred, proba, pad

    # class weights to handle imbalance
    counts = np.bincount(ytr_seq, minlength=3) + 1
    weights = counts.sum() / counts
    weights = torch.tensor(weights, dtype=torch.float32, device=device)

    # model
    n_features = X_tr.shape[1]
    model = LSTMClassifier(n_features, hidden=hidden, num_layers=num_layers, dropout=dropout, n_classes=3).to(device)

    # data
    def _torch_ds(Xseq, yseq):
        X_t = torch.from_numpy(Xseq)  # (N,T,F) float32
        y_t = torch.from_numpy(yseq)  # (N,)   int64
        return X_t, y_t
    Xtr_t, ytr_t = _torch_ds(Xtr_seq, ytr_seq)
    Xte_t, yte_t = _torch_ds(Xte_seq, yte_seq)

    # train/val split inside train
    n = len(Xtr_t)
    cut = int(0.9*n)
    Xtr_i, ytr_i = Xtr_t[:cut], ytr_t[:cut]
    Xva_i, yva_i = Xtr_t[cut:], ytr_t[cut:]

    train_ds = torch.utils.data.TensorDataset(Xtr_i, ytr_i)
    val_ds   = torch.utils.data.TensorDataset(Xva_i, yva_i)
    tr_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # opt/crit with improved training
    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=weights)
    scheduler = ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2)

    best_state = None; best_val = float("inf"); patience=8; bad=0
    pbar = tqdm(range(epochs), desc="    Training", leave=False, disable=False)
    for ep in pbar:
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            outputs = model(xb)
            logits = outputs['logits']
            loss = crit(logits, yb)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        # val
        model.eval()
        val_loss = 0.0; nva=0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                outputs = model(xb)
                logits = outputs['logits']
                val_loss += crit(logits, yb).item() * len(yb); nva += len(yb)
        val_loss /= max(1,nva)
        scheduler.step(val_loss)
        
        # Update progress bar
        pbar.set_postfix({'val_loss': f'{val_loss:.4f}', 'best': f'{best_val:.4f}', 'bad': bad})
        
        if val_loss < best_val - 1e-6:
            best_val = val_loss; best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad += 1
            if bad >= patience: 
                pbar.set_description(f"    Early stop (ep {ep+1})")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k,v in best_state.items()})

    # test
    model.eval()
    with torch.no_grad():
        logits = []
        for i in range(0, len(Xte_t), batch_size):
            xb = Xte_t[i:i+batch_size].to(device)
            outputs = model(xb)
            logits.append(outputs['logits'].cpu().numpy())
        logits = np.concatenate(logits, axis=0)
        proba = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        y_pred = proba.argmax(axis=1)

    # For alignment with original test index, we dropped the first (seq_len-1) samples.
    pad = np.full(seq_len-1, fill_value=np.nan)
    return y_pred.astype(int), proba.astype(float), pad 