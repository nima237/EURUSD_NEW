# labels/price_gap_continuation.py
"""
Price Gap Continuation Predictor
Predicts if tomorrow continues today's price direction
"""
import numpy as np
import pandas as pd

def build_labels(df: pd.DataFrame,
                 range_window: int = 10,
                 sideways_threshold: float = 0.15,
                 col_close: str = "EURUSD_Close",
                 col_high: str = "EURUSD_High",
                 col_low: str = "EURUSD_Low") -> pd.Series:
    """
    Predict if tomorrow continues today's price direction
    
    Logic:
    - Calculate today's price direction (close vs open)
    - Calculate tomorrow's price direction  
    - Compare magnitudes to recent average daily range
    - 0 = Reversal (opposite directions)
    - 1 = Sideways (small movements)
    - 2 = Continuation (same direction, significant move)
    
    Args:
        range_window: Window for calculating average daily range
        sideways_threshold: Threshold for sideways movement (fraction of avg range)
    """
    c = df[col_close].astype(float)
    h = df[col_high].astype(float)
    l = df[col_low].astype(float)
    
    # Calculate daily range and average range
    daily_range = h - l
    avg_range = daily_range.rolling(range_window).mean().shift(1)
    
    # Today's and tomorrow's price changes
    today_change = c - c.shift(1)  # Today's close vs yesterday's close
    tomorrow_change = c.shift(-1) - c  # Tomorrow's close vs today's close
    
    # Direction signs
    today_sign = np.sign(today_change)
    tomorrow_sign = np.sign(tomorrow_change)
    
    # Magnitude relative to average range
    today_magnitude = today_change.abs()
    tomorrow_magnitude = tomorrow_change.abs()
    
    # Create labels
    labels = np.ones(len(df), dtype=int)  # Default: sideways
    
    # Significant movement threshold
    significant_threshold = sideways_threshold * avg_range
    
    for i in range(len(df)):
        if pd.isna(tomorrow_change.iloc[i]) or pd.isna(avg_range.iloc[i]):
            labels[i] = 1  # Neutral for NaN
            continue
            
        today_sig = today_sign.iloc[i]
        tomorrow_sig = tomorrow_sign.iloc[i]
        today_mag = today_magnitude.iloc[i]
        tomorrow_mag = tomorrow_magnitude.iloc[i]
        sig_thresh = significant_threshold.iloc[i]
        
        # Check if movements are significant
        today_significant = today_mag > sig_thresh
        tomorrow_significant = tomorrow_mag > sig_thresh
        
        if not tomorrow_significant:
            # Tomorrow's movement is small -> sideways
            labels[i] = 1
        elif today_significant and (today_sig * tomorrow_sig > 0):
            # Both significant and same direction -> continuation
            labels[i] = 2
        elif today_significant and (today_sig * tomorrow_sig < 0):
            # Both significant but opposite directions -> reversal
            labels[i] = 0
        else:
            # Mixed signals -> sideways
            labels[i] = 1
    
    s = pd.Series(labels, index=df.index, name="label", dtype=int)
    s.attrs.update({
        'method': 'price_gap_continuation',
        'range_window': range_window,
        'sideways_threshold': sideways_threshold
    })
    return s