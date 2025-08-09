# labels/daily_range_breakout.py
"""
Daily Range Breakout Classifier
Predicts tomorrow's position relative to recent price ranges
"""
import numpy as np
import pandas as pd

def build_labels(df: pd.DataFrame,
                 range_window: int = 6,
                 breakout_buffer: float = -0.25,
                 col_close: str = "EURUSD_Close",
                 col_high: str = "EURUSD_High",
                 col_low: str = "EURUSD_Low") -> pd.Series:
    """
    Classify tomorrow's position relative to recent price ranges
    
    Logic:
    - Calculate recent high/low range (rolling max/min)
    - See where tomorrow's close falls relative to this range
    - 0 = Below range (bearish breakout)
    - 1 = Within range (consolidation)
    - 2 = Above range (bullish breakout)
    
    Args:
        range_window: Window for calculating recent range
        breakout_buffer: Buffer for breakout detection (fraction of range)
    """
    c = df[col_close].astype(float)
    h = df[col_high].astype(float)
    l = df[col_low].astype(float)
    
    # Calculate rolling high/low ranges (use past data only)
    rolling_high = h.rolling(range_window).max().shift(1)
    rolling_low = l.rolling(range_window).min().shift(1)
    range_size = rolling_high - rolling_low
    
    # Tomorrow's close (what we want to predict)
    tomorrow_close = c.shift(-1)
    
    # Breakout thresholds with buffer
    upper_breakout = rolling_high + (breakout_buffer * range_size)
    lower_breakout = rolling_low - (breakout_buffer * range_size)
    
    # Create labels
    labels = np.ones(len(df), dtype=int)  # Default: within range
    
    # Bullish breakout: tomorrow's close > upper threshold
    bullish_mask = tomorrow_close > upper_breakout
    labels[bullish_mask] = 2
    
    # Bearish breakout: tomorrow's close < lower threshold
    bearish_mask = tomorrow_close < lower_breakout
    labels[bearish_mask] = 0
    
    # Handle NaN values
    nan_mask = (pd.isna(tomorrow_close) | 
                pd.isna(rolling_high) | 
                pd.isna(rolling_low))
    labels[nan_mask] = 1
    
    s = pd.Series(labels, index=df.index, name="label", dtype=int)
    s.attrs.update({
        'method': 'daily_range_breakout',
        'range_window': range_window,
        'breakout_buffer': breakout_buffer
    })
    return s