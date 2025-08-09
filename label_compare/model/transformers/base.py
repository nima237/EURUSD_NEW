# model/transformers/base.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class PositionalEncoding(nn.Module):
    """Standard sine-cosine positional encoding for length L."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: (B, L, d_model)
        pe = self.pe[:x.size(1), :].transpose(0, 1).to(x.device)
        return x + pe

def lengths_to_mask(lengths, max_len):
    """Helper to create attention mask from sequence lengths."""
    # lengths: (B,), max_len: int
    batch_size = lengths.size(0)
    mask = torch.arange(max_len, device=lengths.device).expand(batch_size, max_len) < lengths.unsqueeze(1)
    return mask

def init_head_with_priors(linear: nn.Linear, y_train_np: np.ndarray):
    """
    Initialize classifier head with log-priors for better training stability.
    
    Args:
        linear: nn.Linear layer to initialize
        y_train_np: training labels as numpy array
    """
    priors = np.bincount(y_train_np, minlength=3).astype(np.float64)
    priors = priors / priors.sum()
    bias = np.log(np.clip(priors, 1e-8, 1.0))
    
    with torch.no_grad():
        nn.init.xavier_uniform_(linear.weight)
        linear.bias.copy_(torch.from_numpy(bias).to(linear.bias))

def init_head_with_priors_from_counts(linear: nn.Linear, train_counts: dict):
    """
    Initialize classifier head with log-priors from count dictionary.
    
    Args:
        linear: nn.Linear layer to initialize
        train_counts: dictionary with class counts {0: count, 1: count, 2: count}
    """
    counts = torch.tensor([train_counts.get(0,1), train_counts.get(1,1), train_counts.get(2,1)], dtype=torch.float32)
    prior = counts / counts.sum()
    bias = torch.log(prior.clamp_min(1e-6))  # log-prob; softmax(logits) → prior at start
    
    with torch.no_grad():
        nn.init.xavier_uniform_(linear.weight)
        linear.bias.copy_(bias.to(linear.bias))

def find_and_init_head_with_priors(model, train_counts: dict):
    """
    Find classifier head in model and initialize with priors.
    Supports both 'head' and 'classifier' attributes.
    """
    head = None
    
    # Try to find head by attribute name
    for attr_name in ['head', 'classifier', 'fc']:
        if hasattr(model, attr_name):
            head_candidate = getattr(model, attr_name)
            if isinstance(head_candidate, nn.Linear) and head_candidate.out_features == 3:
                head = head_candidate
                print(f"Found classification head: model.{attr_name}")
                break
    
    # If not found, search through all modules
    if head is None:
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and module.out_features == 3:
                head = module
                print(f"Found classification head: {name}")
                break
    
    if head is not None:
        init_head_with_priors_from_counts(head, train_counts)
        return True
    else:
        print("Warning: Could not find classification head for prior initialization")
        return False

class ClassifierHead(nn.Module):
    """Unified classifier head for transformer models."""
    
    def __init__(self, d_model: int, n_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(d_model, n_classes)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)
    
    def forward(self, x):  # x: (B, L, d) or (B, d)
        if x.dim() == 3:
            # Global average pooling over time
            x = x.mean(dim=1)
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        logits = self.out(x)  # logits (B, C)
        

        
        return logits 