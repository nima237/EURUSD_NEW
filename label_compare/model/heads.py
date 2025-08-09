# model/heads.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class CEHead(nn.Module):
    """Cross-entropy head for standard classification."""
    
    def __init__(self, d_model: int, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Linear(d_model, n_classes)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights for better training
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, d_model) input features
        
        Returns:
            logits: (B, n_classes) logits
        """
        x = self.dropout(x)
        return self.head(x)

class CORNHead(nn.Module):
    """CORN head for ordinal classification."""
    
    def __init__(self, d_model: int, n_thresholds: int, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Linear(d_model, n_thresholds)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights for better training
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, d_model) input features
        
        Returns:
            logits: (B, n_thresholds) logits for thresholds (no softmax)
        """
        x = self.dropout(x)
        return self.head(x)

class VolBucketHead(nn.Module):
    """Auxiliary head for volatility bucket classification."""
    
    def __init__(self, d_model: int, n_buckets: int = 3, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Linear(d_model, n_buckets)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, d_model) input features
        
        Returns:
            logits: (B, n_buckets) logits
        """
        x = self.dropout(x)
        return self.head(x)

class SignHead(nn.Module):
    """Auxiliary head for sign prediction."""
    
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Linear(d_model, 2)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, d_model) input features
        
        Returns:
            logits: (B, 2) logits for sign prediction
        """
        x = self.dropout(x)
        return self.head(x) 