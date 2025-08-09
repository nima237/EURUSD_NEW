# utils_metrics.py
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, matthews_corrcoef, classification_report
from typing import Tuple, Optional
import torch.nn as nn
import torch.nn.functional as F

def confusion_matrix_fixed(y_true: np.ndarray, y_pred: np.ndarray, labels=[0, 1, 2]) -> np.ndarray:
    """
    Compute confusion matrix for 3-class classification with fixed labels.
    
    Args:
        y_true: true labels
        y_pred: predicted labels
        labels: fixed label order
    
    Returns:
        cm: (3, 3) confusion matrix with labels [0, 1, 2]
    """
    return confusion_matrix(y_true, y_pred, labels=labels)

def compute_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute various classification scores.
    
    Args:
        y_true: true labels
        y_pred: predicted labels
    
    Returns:
        scores: dictionary with MCC, F1 scores, and balanced accuracy
    """
    mcc = matthews_corrcoef(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    ba = balanced_accuracy_score(y_true, y_pred)
    
    return {
        'mcc': mcc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'balanced_accuracy': ba
    }

def classification_report_str(y_true: np.ndarray, y_pred: np.ndarray, labels=[0, 1, 2]) -> str:
    """
    Generate classification report string.
    
    Args:
        y_true: true labels
        y_pred: predicted labels
        labels: label order
    
    Returns:
        report: formatted classification report string
    """
    return classification_report(y_true, y_pred, labels=labels, 
                               target_names=['Down', 'Neutral', 'Up'], digits=4)

def search_thresholds(val_probs: np.ndarray, val_targets: np.ndarray, 
                     grid: np.ndarray = None) -> Tuple[float, float]:
    """
    Search optimal thresholds for CORN probabilities.
    
    Args:
        val_probs: (N, 3) validation probabilities
        val_targets: (N,) validation targets
        grid: threshold grid to search (default: np.linspace(0.2, 0.8, 31))
    
    Returns:
        t1, t2: optimal thresholds
    """
    if grid is None:
        grid = np.linspace(0.2, 0.8, 31)
    
    best_mcc = -1.0
    best_t1, best_t2 = 0.5, 0.5
    
    for t1 in grid:
        for t2 in grid:
            if t1 >= t2:  # Enforce ordinal constraint
                continue
            
            # Apply thresholds
            preds = np.zeros(len(val_probs))
            preds[val_probs[:, 0] >= t1] = 1
            preds[val_probs[:, 1] >= t2] = 2
            
            # Compute MCC
            try:
                mcc = matthews_corrcoef(val_targets, preds)
                if mcc > best_mcc:
                    best_mcc = mcc
                    best_t1, best_t2 = t1, t2
            except:
                continue
    
    return best_t1, best_t2

class CornTempScaler(nn.Module):
    """Temperature scaler for CORN logits."""
    
    def __init__(self, T_init: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(T_init))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Scale logits by temperature.
        
        Args:
            logits: (B, 2) CORN logits
        
        Returns:
            scaled_logits: (B, 2) temperature-scaled logits
        """
        return logits / self.temperature
    
    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        """Alias for forward method."""
        return self.forward(logits)

def fit_temperature_scaling_corn(val_logits: torch.Tensor, val_targets: torch.Tensor, 
                               device: torch.device, max_iter: int = 50) -> float:
    """
    Fit temperature scaling for CORN logits.
    
    Args:
        val_logits: (N, 2) validation logits
        val_targets: (N,) validation targets
        device: torch device
        max_iter: maximum iterations for optimization
    
    Returns:
        temperature: optimal temperature parameter
    """
    scaler = CornTempScaler().to(device)
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=max_iter)
    
    def eval_loss():
        optimizer.zero_grad()
        scaled_logits = scaler(val_logits.to(device))
        
        # Create binary targets for CORN
        t1 = (val_targets.to(device) >= 1).float()
        t2 = (val_targets.to(device) >= 2).float()
        
        # CORN BCE loss
        b1 = torch.nn.functional.binary_cross_entropy_with_logits(scaled_logits[:, 0], t1)
        b2 = torch.nn.functional.binary_cross_entropy_with_logits(scaled_logits[:, 1], t2)
        loss = 0.5 * (b1 + b2)
        
        loss.backward()
        return loss
    
    optimizer.step(eval_loss)
    
    # Clamp temperature to reasonable range
    with torch.no_grad():
        scaler.temperature.clamp_(0.5, 10.0)
    
    return scaler.temperature.item()

def fit_temperature_scaling_ce(val_logits: torch.Tensor, val_targets: torch.Tensor, 
                             device: torch.device, max_iter: int = 50) -> float:
    """
    Fit temperature scaling for CE logits.
    
    Args:
        val_logits: (N, 3) validation logits
        val_targets: (N,) validation targets
        device: torch device
        max_iter: maximum iterations for optimization
    
    Returns:
        temperature: optimal temperature parameter
    """
    class TempScaler(nn.Module):
        def __init__(self, T_init: float = 1.0):
            super().__init__()
            self.temperature = nn.Parameter(torch.tensor(T_init))
        
        def forward(self, logits: torch.Tensor) -> torch.Tensor:
            return logits / self.temperature
    
    scaler = TempScaler().to(device)
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=max_iter)
    
    def eval_loss():
        optimizer.zero_grad()
        scaled_logits = scaler(val_logits.to(device))
        loss = F.cross_entropy(scaled_logits, val_targets.to(device))
        loss.backward()
        return loss
    
    optimizer.step(eval_loss)
    
    # Clamp temperature to reasonable range
    with torch.no_grad():
        scaler.temperature.clamp_(0.5, 10.0)
    
    return scaler.temperature.item()

def compute_class_counts(y: np.ndarray) -> dict:
    """
    Compute class distribution.
    
    Args:
        y: labels
    
    Returns:
        counts: dictionary with class counts and percentages
    """
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    result = {}
    for i in range(3):  # Always 3 classes
        count = counts[unique == i][0] if i in unique else 0
        percentage = (count / total) * 100
        result[f'class_{i}'] = {'count': count, 'percentage': percentage}
    
    return result

def compute_mean_probabilities(probs: np.ndarray) -> dict:
    """
    Compute mean probabilities per class.
    
    Args:
        probs: (N, 3) class probabilities
    
    Returns:
        means: dictionary with mean probabilities per class
    """
    means = {}
    for i in range(3):
        means[f'mean_prob_class_{i}'] = float(probs[:, i].mean())
    
    return means

def compute_entropy(probs: torch.Tensor) -> torch.Tensor:
    """
    Compute entropy of probability distribution.
    
    Args:
        probs: (B, C) probabilities
    
    Returns:
        entropy: (B,) entropy values
    """
    eps = 1e-8
    probs_safe = torch.clamp(probs, eps, 1.0 - eps)
    entropy = -torch.sum(probs_safe * torch.log(probs_safe), dim=-1)
    return entropy

def logits_covariance(logits: np.ndarray) -> np.ndarray:
    """
    Compute covariance matrix of logits.
    
    Args:
        logits: (N, 3) logits for 3 classes
    
    Returns:
        covariance: (3, 3) covariance matrix
    """
    return np.cov(logits, rowvar=False)

def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error (ECE).
    
    Args:
        probs: (N, 3) class probabilities
        y_true: (N,) true labels
        n_bins: number of confidence bins
    
    Returns:
        ece: Expected Calibration Error
    """
    # Get confidence and predicted class
    confidence = np.max(probs, axis=1)  # (N,)
    predicted_class = np.argmax(probs, axis=1)  # (N,)
    
    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    total_samples = len(probs)
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidence > bin_lower) & (confidence <= bin_upper)
        bin_size = np.sum(in_bin)
        
        if bin_size == 0:
            continue
        
        # Compute accuracy and confidence for this bin
        bin_accuracy = np.sum((predicted_class[in_bin] == y_true[in_bin]).astype(float)) / bin_size
        bin_confidence = np.mean(confidence[in_bin])
        
        # Add to ECE
        ece += bin_size * np.abs(bin_accuracy - bin_confidence)
    
    # Guard against division by zero for tiny datasets
    if total_samples == 0:
        return 0.0
    
    return ece / total_samples 