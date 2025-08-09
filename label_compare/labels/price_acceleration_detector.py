# labels/price_acceleration_detector.py
"""
Price Acceleration Detector
Detects acceleration in price movements using second derivative
"""
import numpy as np
import pandas as pd

def build_labels(df: pd.DataFrame,
                 acceleration_window: int = 5,
                 smoothing_window: int = 3,
                 threshold_percentile: float = 0.2,
                 col_close: str = "EURUSD_Close") -> pd.Series:
    """
    Detect acceleration in price movements
    
    Logic:
    - Calculate price velocity (first derivative)
    - Calculate price acceleration (second derivative)  
    - Smooth acceleration to reduce noise
    - 0 = Deceleration (negative acceleration)
    - 1 = Constant velocity (near-zero acceleration)
    - 2 = Acceleration (positive acceleration)
    
    Args:
        acceleration_window: Window for calculating acceleration
        smoothing_window: Window for smoothing acceleration signal
        threshold_percentile: Percentile threshold for acceleration classification
    """
    c = df[col_close].astype(float)
    
    # Calculate price velocity (first derivative) - returns
    velocity = c.pct_change()
    
    # Calculate acceleration (second derivative) - change in returns
    acceleration = velocity.diff()
    
    # Smooth acceleration to reduce noise
    if smoothing_window > 1:
        acceleration_smooth = acceleration.rolling(smoothing_window, center=True).mean()
    else:
        acceleration_smooth = acceleration
    
    # Shift acceleration to predict tomorrow (avoid lookahead)
    tomorrow_acceleration = acceleration_smooth.shift(-1)
    
    # Calculate rolling thresholds for acceleration
    rolling_window = acceleration_window * 4
    
    # Calculate dynamic thresholds based on historical acceleration distribution
    upper_threshold = tomorrow_acceleration.rolling(rolling_window).quantile(0.5 + threshold_percentile).shift(1)
    lower_threshold = tomorrow_acceleration.rolling(rolling_window).quantile(0.5 - threshold_percentile).shift(1)
    
    # Create labels
    labels = np.ones(len(df), dtype=int)  # Default: constant velocity
    
    # Positive acceleration (speeding up)
    accel_mask = tomorrow_acceleration > upper_threshold
    labels[accel_mask] = 2
    
    # Negative acceleration (slowing down/reversing)
    decel_mask = tomorrow_acceleration < lower_threshold
    labels[decel_mask] = 0
    
    # Handle NaN values
    nan_mask = (pd.isna(tomorrow_acceleration) | 
                pd.isna(upper_threshold) | 
                pd.isna(lower_threshold))
    labels[nan_mask] = 1
    
    s = pd.Series(labels, index=df.index, name="label", dtype=int)
    s.attrs.update({
        'method': 'price_acceleration_detector',
        'acceleration_window': acceleration_window,
        'smoothing_window': smoothing_window,
        'threshold_percentile': threshold_percentile
    })
    return s