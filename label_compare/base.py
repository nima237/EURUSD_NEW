import torch.nn as nn
import torch
import numpy as np

def init_classifier_with_priors(head: nn.Linear, train_labels: torch.Tensor):
    """Initialize classifier head with log-priors for better training stability."""
    # train_labels are 0..K-1
    K = head.out_features
    counts = torch.bincount(train_labels, minlength=K).float()
    priors = counts / counts.sum().clamp_min(1.0)
    
    with torch.no_grad():
        nn.init.normal_(head.weight, std=1e-3)
        head.bias.copy_(priors.clamp_min(1e-6).log())

class TimeSeriesClassifier(nn.Module):
    def forward(self, x):
        """Returns logits of shape [B, 3] (no softmax)."""
        raise NotImplementedError

    def get_representation(self, x):
        """Returns tensor before classifier, shape [B, D]."""
        raise NotImplementedError