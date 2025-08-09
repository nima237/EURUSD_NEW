# labels/intraday_range_classifier.py
"""
Intraday vs Close Range Classifier
Predicts tomorrow's intraday volatility (high-low range)
"""
import numpy as np
import pandas as pd

def build_labels(df: pd.DataFrame,
                 volatility_window: int = 20,
                 low_vol_percentile: float = 0.33,
                 high_vol_percentile: float = 0.67,
                 col_close: str = "EURUSD_Close",
                 col_high: str = "EURUSD_High", 
                 col_low: str = "EURUSD_Low") -> pd.Series:
    """
    Predict tomorrow's intraday volatility level
    
    Logic:
    - Calculate tomorrow's high-low range
    - Compare to recent volatility distribution
    - 0 = Low volatility day (bottom percentile)
    - 1 = Normal volatility day (middle percentile)
    - 2 = High volatility day (top percentile)
    
    Args:
        volatility_window: Window for volatility distribution calculation
        low_vol_percentile: Percentile threshold for low volatility
        high_vol_percentile: Percentile threshold for high volatility
    """
    c = df[col_close].astype(float)
    h = df[col_high].astype(float)
    l = df[col_low].astype(float)
    
    # Calculate daily ranges (high - low)
    daily_range = h - l
    
    # Tomorrow's range (what we want to predict)
    tomorrow_range = daily_range.shift(-1)
    
    # Calculate rolling percentiles for classification (use past data only)
    rolling_ranges = daily_range.rolling(volatility_window)
    low_threshold = rolling_ranges.quantile(low_vol_percentile).shift(1)
    high_threshold = rolling_ranges.quantile(high_vol_percentile).shift(1)
    
    # Create labels based on tomorrow's range vs thresholds
    labels = np.ones(len(df), dtype=int)  # Default: normal volatility
    
    # Low volatility: tomorrow's range < low threshold
    low_vol_mask = tomorrow_range < low_threshold
    labels[low_vol_mask] = 0
    
    # High volatility: tomorrow's range > high threshold
    high_vol_mask = tomorrow_range > high_threshold
    labels[high_vol_mask] = 2
    
    # Handle NaN values
    nan_mask = (pd.isna(tomorrow_range) | 
                pd.isna(low_threshold) | 
                pd.isna(high_threshold))
    labels[nan_mask] = 1
    
    # Additional validation: ensure we have reasonable distributions
    # If thresholds are too close, expand them
    threshold_diff = high_threshold - low_threshold
    min_diff = daily_range.rolling(volatility_window).std().shift(1) * 0.5
    
    # Adjust thresholds if they're too close
    mask_adjust = threshold_diff < min_diff
    adjustment = (min_diff - threshold_diff) / 2
    low_threshold[mask_adjust] -= adjustment[mask_adjust]
    high_threshold[mask_adjust] += adjustment[mask_adjust]
    
    # Recalculate labels with adjusted thresholds
    labels = np.ones(len(df), dtype=int)
    low_vol_mask = tomorrow_range < low_threshold
    labels[low_vol_mask] = 0
    high_vol_mask = tomorrow_range > high_threshold
    labels[high_vol_mask] = 2
    labels[nan_mask] = 1
    
    s = pd.Series(labels, index=df.index, name="label", dtype=int)
    s.attrs.update({
        'method': 'intraday_range_classifier',
        'volatility_window': volatility_window,
        'low_vol_percentile': low_vol_percentile,
        'high_vol_percentile': high_vol_percentile
    })
    return s