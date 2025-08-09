import numpy as np, pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier as SklearnRF

class RandomForestClassifier(nn.Module):
    def __init__(self, n_estimators=600, min_samples_leaf=3, class_weight='balanced_subsample', random_state=42):
        super().__init__()
        self.rf = SklearnRF(
            n_estimators=n_estimators, 
            min_samples_leaf=min_samples_leaf, 
            class_weight=class_weight,
            random_state=random_state, 
            n_jobs=-1
        )
        self.is_fitted = False
        
    def parameters(self):
        # Return empty iterator since RF doesn't have torch parameters
        return iter([])
        
    def forward(self, x):
        if not self.is_fitted:
            raise RuntimeError("RandomForestClassifier must be fitted before forward pass")
        
        # Convert to numpy for sklearn
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = x
            
        # Reshape if needed (B, T, F) -> (B, T*F)
        if len(x_np.shape) == 3:
            x_np = x_np.reshape(x_np.shape[0], -1)
            
        # Get predictions
        proba = self.rf.predict_proba(x_np)
        logits = np.log(proba + 1e-8)  # Convert to logits
        
        return {'logits': torch.from_numpy(logits).float()}
        
    def fit(self, X, y):
        # Reshape if needed (B, T, F) -> (B, T*F)
        if len(X.shape) == 3:
            X = X.reshape(X.shape[0], -1)
        self.rf.fit(X, y)
        self.is_fitted = True

def train_eval_rf(X_train, y_train, X_test, y_test):
    rf = RandomForestClassifier(
        n_estimators=600, min_samples_leaf=3, class_weight='balanced_subsample',
        random_state=42
    )
    rf.fit(X_train, y_train)
    proba = rf.rf.predict_proba(X_test)
    y_pred = proba.argmax(axis=1)
    return y_pred, proba 