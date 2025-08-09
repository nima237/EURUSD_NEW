# labels/weak_supervision.py
import numpy as np, pandas as pd, importlib

def build_labels(df: pd.DataFrame,
                 base_labelers=None,
                 theta_agg: float = 0.60,
                 consensus: int = 2,
                 use_weights: bool = True) -> pd.Series:
    # Use only high-performing labelers (exclude poor performers)
    base_labelers = base_labelers or ["multi_res_ema","ema_slope","kalman_trend"]
    
    # Performance weights from LSTM comparison (MCC scores)
    performance_weights = {
        "multi_res_ema": 0.6133,
        "kalman_trend": 0.5275, 
        "ema_slope": 0.4861,
        "weak_supervision": 0.5603,
        "ema_slope_hysteresis": 0.4491,
        "ordinal_two_thresholds": 0.4342,
        "regime_ema_slope": 0.4052,
        "rolling_slope": 0.1103,  # Poor performer
        "triple_barrier": 0.0000   # Very poor performer
    }
    Y = []
    weights = []
    for name in base_labelers:
        mod = importlib.import_module(f"labels.{name}")
        y = mod.build_labels(df)
        Y.append(y.astype(int).values)
        # Get performance weight, default to 0.3 if not found
        weights.append(performance_weights.get(name, 0.3))
    
    Y = np.stack(Y, axis=1)
    weights = np.array(weights)
    if not use_weights:
        weights = np.ones(len(weights))  # Equal weights if disabled
    
    y_final = np.ones(Y.shape[0], dtype=int)
    for i in range(Y.shape[0]):
        votes = Y[i]
        # Weighted voting
        w0 = np.sum(weights[votes == 0])  # Weight for class 0
        w1 = np.sum(weights[votes == 1])  # Weight for class 1  
        w2 = np.sum(weights[votes == 2])  # Weight for class 2
        
        # Assign class with highest weighted vote
        if w0 > w1 and w0 > w2: y_final[i] = 0
        elif w2 > w1 and w2 > w0: y_final[i] = 2
        else: y_final[i] = 1
    s = pd.Series(y_final, index=df.index, name="label")
    s.attrs.update(dict(base_labelers=base_labelers, theta_agg=float(theta_agg), consensus=int(consensus)))
    return s 