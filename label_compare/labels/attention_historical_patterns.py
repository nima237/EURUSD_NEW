# labels/attention_historical_patterns.py
"""
Attention-Weighted Historical Patterns Labeling (with robustness options)
- Finds similar historical price patterns via cosine-attention
- Predicts next-day return as attention-weighted average of historical outcomes
- Converts prediction to 3-class label with configurable thresholds

Improvements for stability/predictability:
- Quantile thresholds (avoid over-labeling direction, increase Neutral)
- Regime gating (allow 0/2 only in trending regimes)
- Hysteresis (require confirmation before switching to 0/2)
"""
import numpy as np
import pandas as pd
from typing import Tuple

def _compute_attention_weights(query_pattern: np.ndarray, 
                              historical_patterns: np.ndarray,
                              temperature: float = 0.1) -> np.ndarray:
    """
    Compute attention weights between query pattern and historical patterns
    
    Args:
        query_pattern: Current price pattern (window_size,)
        historical_patterns: All historical patterns (n_patterns, window_size)
        temperature: Temperature for softmax (lower = more focused)
    
    Returns:
        Attention weights (n_patterns,)
    """
    # Cosine similarity between query and all historical patterns
    query_norm = np.linalg.norm(query_pattern)
    hist_norms = np.linalg.norm(historical_patterns, axis=1)
    
    # Avoid division by zero
    query_norm = max(query_norm, 1e-8)
    hist_norms = np.maximum(hist_norms, 1e-8)
    
    # Compute cosine similarities
    similarities = np.dot(historical_patterns, query_pattern) / (hist_norms * query_norm)
    
    # Apply temperature and softmax
    attention_scores = similarities / temperature
    # Subtract max for numerical stability
    attention_scores = attention_scores - np.max(attention_scores)
    attention_weights = np.exp(attention_scores)
    attention_weights = attention_weights / (np.sum(attention_weights) + 1e-8)
    
    return attention_weights

def _create_price_patterns(prices: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create normalized price patterns and their next-day returns
    
    Args:
        prices: Price series
        window_size: Size of pattern window
    
    Returns:
        patterns: Normalized price patterns (n_patterns, window_size)
        next_returns: Next-day returns after each pattern (n_patterns,)
    """
    n = len(prices)
    patterns = []
    next_returns = []
    
    for i in range(window_size, n-1):  # -1 because we need next day
        # Extract pattern
        pattern = prices[i-window_size:i]
        # Normalize pattern (relative to first price in window)
        if pattern[0] != 0:
            normalized_pattern = (pattern - pattern[0]) / pattern[0]
        else:
            normalized_pattern = pattern - pattern[0]
        
        patterns.append(normalized_pattern)
        
        # Next day return
        next_return = (prices[i+1] - prices[i]) / prices[i] if prices[i] != 0 else 0
        next_returns.append(next_return)
    
    return np.array(patterns), np.array(next_returns)

def build_labels(
    df: pd.DataFrame,
    window_size: int = 6,
    min_history: int = 60,
    temperature: float = 0.1,
    volatility_window: int = 20,
    threshold_factor: float = 0.02,
    col_close: str = "EURUSD_Close",
    # New options
    threshold_mode: str = "vol_factor",  # "quantile" or "vol_factor"
    quantile_high: float = 0.70,
    quantile_lookback: int = 252,
    regime_filter: bool = False,
    regime_ema_span: int = 10,
    regime_slope_thresh: float = 0.0,
    hysteresis_window: int = 2,
    hysteresis_confirm: int = 1,
) -> pd.Series:
    """
    Create labels using attention-weighted historical patterns
    
    Args:
        window_size: Size of price pattern window
        min_history: Minimum history needed before making predictions
        temperature: Attention temperature (lower = more focused)
        volatility_window: Window for volatility calculation
        threshold_factor: Factor for determining up/down thresholds
    """
    prices = df[col_close].astype(float).values
    n = len(prices)
    labels = np.ones(n, dtype=int)  # Default: neutral
    
    # Calculate rolling volatility for adaptive thresholds
    returns = pd.Series(prices).pct_change()
    rolling_vol = returns.rolling(volatility_window).std().values

    # Regime filter via EMA slope
    if regime_filter:
        ema = pd.Series(prices).ewm(span=regime_ema_span, adjust=False).mean().values
        ema_slope = np.diff(ema, prepend=ema[0])
    else:
        ema_slope = np.zeros_like(prices)
    
    # Start labeling after we have enough history
    recent_dirs = []  # store recent directional signals (0 for bearish, 2 for bullish)
    for t in range(min_history, n-1):  # -1 because we predict next day
        try:
            # Current price pattern (query)
            if t < window_size:
                continue
                
            query_pattern = prices[t-window_size:t]
            # Normalize query pattern
            if query_pattern[0] != 0:
                query_normalized = (query_pattern - query_pattern[0]) / query_pattern[0]
            else:
                query_normalized = query_pattern - query_pattern[0]
            
            # Historical patterns (up to current time - 1)
            historical_patterns, historical_returns = _create_price_patterns(
                prices[:t], window_size
            )
            
            if len(historical_patterns) < 10:  # Need minimum patterns
                continue
            
            # Compute attention weights
            attention_weights = _compute_attention_weights(
                query_normalized, historical_patterns, temperature
            )
            
            # Weighted prediction of next-day return
            predicted_return = np.sum(attention_weights * historical_returns)
            
            # Thresholds
            if threshold_mode == "quantile":
                # Use the last quantile_lookback outcomes for thresholds
                hist = historical_returns[max(0, len(historical_returns) - quantile_lookback):]
                # Separate pos/neg tails for asymmetric thresholds
                pos = hist[hist > 0]
                neg = -hist[hist < 0]
                if len(pos) >= 20 and len(neg) >= 20:
                    up_th = np.quantile(pos, quantile_high)
                    down_th = -np.quantile(neg, quantile_high)
                else:
                    current_vol = rolling_vol[t] if not np.isnan(rolling_vol[t]) else 0.01
                    up_th = threshold_factor * current_vol
                    down_th = -threshold_factor * current_vol
            else:
                current_vol = rolling_vol[t] if not np.isnan(rolling_vol[t]) else 0.01
                up_th = threshold_factor * current_vol
                down_th = -threshold_factor * current_vol
            
            # Raw directional suggestion
            raw_label = 1
            if predicted_return > up_th:
                raw_label = 2
            elif predicted_return < down_th:
                raw_label = 0

            # Regime gating: require trend for directional labels
            if regime_filter and raw_label != 1:
                if abs(ema_slope[t]) <= regime_slope_thresh:
                    raw_label = 1

            # Hysteresis: require confirmation over recent signals
            final_label = 1
            if raw_label in (0, 2):
                # push current dir into buffer
                recent_dirs.append(raw_label)
                if len(recent_dirs) > hysteresis_window:
                    recent_dirs = recent_dirs[-hysteresis_window:]
                # confirmation count for current direction
                confirm = sum(1 for d in recent_dirs if d == raw_label)
                if confirm >= hysteresis_confirm:
                    final_label = raw_label
                else:
                    final_label = 1
            else:
                # reset buffer lightly (keep recent_dirs but favor neutrality)
                final_label = 1
            
            labels[t+1] = final_label
                
        except Exception as e:
            # If any error occurs, keep neutral label
            labels[t+1] = 1
    
    s = pd.Series(labels, index=df.index, name="label", dtype=int)
    s.attrs.update({
        'method': 'attention_historical_patterns',
        'window_size': window_size,
        'min_history': min_history,
        'temperature': temperature,
        'threshold_mode': threshold_mode,
        'quantile_high': quantile_high,
        'quantile_lookback': quantile_lookback,
        'volatility_window': volatility_window,
        'threshold_factor': threshold_factor,
        'regime_filter': regime_filter,
        'regime_ema_span': regime_ema_span,
        'regime_slope_thresh': regime_slope_thresh,
        'hysteresis_window': hysteresis_window,
        'hysteresis_confirm': hysteresis_confirm,
    })
    return s