import pandas as pd, numpy as np, os
import torch
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, classification_report, confusion_matrix)

ASCII_SEP = "-"*58

def remap_labels_to_zero_based(y: np.ndarray) -> np.ndarray:
    """Remap labels to be 0-based for consistent processing."""
    uniq = np.unique(y)
    mapping = {v: i for i, v in enumerate(sorted(uniq))}
    y2 = np.vectorize(mapping.get)(y)
    if set(np.unique(y2)) != set(range(len(uniq))):
        raise ValueError(f"Remap failed: {uniq} -> {np.unique(y2)}")
    return y2

def check_batch_labels(y_t: torch.Tensor):
    """Assert labels are in range 0..2."""
    u = torch.unique(y_t.detach())
    assert u.min() >= 0 and u.max() <= 2, f"Labels must be 0..2, got {u}"

def load_df(csv_path:str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.sort_values('DATE').set_index('DATE')
    return df

def build_features(df: pd.DataFrame, drop_cols=None) -> pd.DataFrame:
    drop_cols = set(drop_cols or [])
    num = df.select_dtypes(include=[np.number]).copy()
    for c in drop_cols:
        if c in num: num.drop(columns=c, inplace=True)
    return num

def train_test_split_time(df: pd.DataFrame, frac: float=0.8):
    n = len(df); cut = int(n*frac)
    return df.iloc[:cut], df.iloc[cut:]

def compute_report(y_true, y_pred) -> str:
    acc  = accuracy_score(y_true, y_pred)
    macro= f1_score(y_true, y_pred, average='macro')
    wF1  = f1_score(y_true, y_pred, average='weighted')
    ba   = balanced_accuracy_score(y_true, y_pred)
    mcc  = matthews_corrcoef(y_true, y_pred)
    cm   = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    rep  = classification_report(y_true, y_pred, labels=[0,1,2], digits=3)
    lines = [
        f"Accuracy: {acc:.4f}",
        f"Macro F1: {macro:.4f}",
        f"Weighted F1: {wF1:.4f}",
        f"Balanced Accuracy: {ba:.4f}",
        f"MCC: {mcc:.4f}",
        "Confusion Matrix (rows=actual 0/1/2, cols=pred 0/1/2):",
        str(cm),
        "Classification Report:",
        rep
    ]
    return "\n".join(lines) 