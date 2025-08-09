# labels/triple_barrier.py
import numpy as np, pandas as pd

def build_labels(df: pd.DataFrame,
                 k_mult: float = 0.5,
                 horizon: int = 3,
                 tie: str = "neutral",
                 method: str = "return_based",  # "barrier_hit" or "return_based"
                 col_close: str = "EURUSD_Close") -> pd.Series:
    c = df[col_close].astype(float)
    
    if method == "return_based":
        # BETTER METHOD: Use forward returns vs dynamic thresholds
        # Calculate rolling volatility for adaptive thresholds
        returns = c.pct_change()
        vol = returns.rolling(20).std().shift(1)  # Use past volatility only
        
        # Forward return over horizon
        fwd_return = (c.shift(-horizon) - c) / c
        
        # Dynamic thresholds based on volatility
        upper_thresh = k_mult * vol * np.sqrt(horizon)  # Scale by sqrt(time)
        lower_thresh = -k_mult * vol * np.sqrt(horizon)
        
        y = np.ones(len(df), dtype=int)
        y[fwd_return > upper_thresh] = 2  # Up if return > +threshold
        y[fwd_return < lower_thresh] = 0  # Down if return < -threshold
        # Neutral otherwise (between thresholds)
        
    else:
        # ORIGINAL METHOD: Barrier hits (problematic)
        hl = df["EURUSD_High"] - df["EURUSD_Low"]
        hc = (df["EURUSD_High"] - df[col_close].shift(1)).abs()
        lc = (df["EURUSD_Low"]  - df[col_close].shift(1)).abs()
        tr = pd.concat([hl,hc,lc], axis=1).max(axis=1)
        atr = tr.ewm(span=14, adjust=False).mean().shift(1)

        upper = c + k_mult * atr
        lower = c - k_mult * atr

        y = np.ones(len(df), dtype=int)
        H = max(1, int(horizon))
        hi = df["EURUSD_High"].astype(float).values
        lo = df["EURUSD_Low"].astype(float).values
        upv = upper.values
        lov = lower.values
        n = len(df)
        
        # Add minimum holding period to reduce noise
        min_hold = 2  # Minimum days before label can change
        last_change = -min_hold
        
        for t in range(n):
            u, l = upv[t], lov[t]
            if np.isnan(u) or np.isnan(l):
                y[t] = 1; continue
            
            hit_up = hit_dn = None
            for h in range(1, H+1):
                if t+h >= n: break
                if hi[t+h] >= u and hit_up is None: hit_up = h
                if lo[t+h] <= l and hit_dn is None: hit_dn = h
                if hit_up is not None or hit_dn is not None:
                    new_label = 1  # default neutral
                    if hit_up is not None and hit_dn is not None:
                        if   hit_up < hit_dn: new_label = 2
                        elif hit_dn < hit_up: new_label = 0
                        else: new_label = 1 if tie == "neutral" else (2 if tie=="up" else 0)
                    elif hit_up is not None: new_label = 2
                    else: new_label = 0
                    
                    # Apply minimum holding period to reduce noise
                    if t - last_change >= min_hold or new_label == 1:
                        y[t] = new_label
                        if new_label != 1:  # Only track non-neutral changes
                            last_change = t
                    else:
                        y[t] = y[t-1] if t > 0 else 1  # Keep previous label
                    break
    s = pd.Series(y, index=df.index, name="label")
    s.attrs.update(dict(k_mult=float(k_mult), horizon=int(horizon), tie=str(tie), method=str(method)))
    return s 