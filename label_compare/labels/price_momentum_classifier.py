# labels/price_momentum_classifier.py
"""
Next-Day Price Momentum Classifier
Classifies tomorrow's price momentum strength relative to recent volatility
"""
import numpy as np
import pandas as pd

def build_labels(df: pd.DataFrame,
                 volatility_window: int = 20,
                 weak_threshold: float = 0.7,
                 strong_threshold: float = 1.2,
                 col_close: str = "EURUSD_Close") -> pd.Series:
    """
    Classify next-day price momentum strength
    
    Logic:
    - Calculate tomorrow's absolute return
    - Compare to recent volatility (rolling std)
    - 0 = Weak movement (< weak_threshold * vol)
    - 1 = Normal movement (between thresholds)
    - 2 = Strong movement (> strong_threshold * vol)
    
    Args:
        volatility_window: Window for calculating rolling volatility
        weak_threshold: Multiplier for weak movement threshold
        strong_threshold: Multiplier for strong movement threshold
    """
    c = df[col_close].astype(float)
    returns = c.pct_change()
    
    # Calculate rolling volatility (shifted to avoid lookahead)
    rolling_vol = returns.rolling(volatility_window).std().shift(1)
    
    # Tomorrow's absolute return (this is what we want to predict)
    next_abs_return = returns.shift(-1).abs()
    
    # Create labels based on momentum strength
    labels = np.ones(len(df), dtype=int)  # Default: normal
    
    # Weak movement: tomorrow's |return| < weak_threshold * volatility
    weak_mask = next_abs_return < (weak_threshold * rolling_vol)
    labels[weak_mask] = 0
    
    # Strong movement: tomorrow's |return| > strong_threshold * volatility  
    strong_mask = next_abs_return > (strong_threshold * rolling_vol)
    labels[strong_mask] = 2
    
    # Handle NaN values (set to neutral)
    nan_mask = pd.isna(next_abs_return) | pd.isna(rolling_vol)
    labels[nan_mask] = 1
    
    s = pd.Series(labels, index=df.index, name="label", dtype=int)
    s.attrs.update({
        'method': 'price_momentum_classifier',
        'volatility_window': volatility_window,
        'weak_threshold': weak_threshold,
        'strong_threshold': strong_threshold
    })
    return s