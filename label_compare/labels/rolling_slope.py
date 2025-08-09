# labels/rolling_slope.py
import numpy as np, pandas as pd

def _mad(a):
    med = np.median(a)
    return np.median(np.abs(a - med))

def build_labels(df: pd.DataFrame,
                 win: int = 30,
                 ema_smooth: int = 5,
                 mode: str = "quantile",   # "z", "robust", "quantile"
                 deadzone: float = 0.25,    # used in z/robust
                 lookback: int = 50,        # rolling window for z/robust/quantile thresholds
                 q_low: float = 0.25,       # used in quantile mode
                 q_high: float = 0.75,      # used in quantile mode
                 col_close: str = "EURUSD_Close") -> pd.Series:
    c = df[col_close].astype(float)
    t = np.arange(win)
    t = (t - t.mean()) / (t.std() + 1e-12)

    def _slope(x):
        xv = x.values
        return (t * xv).mean()  # cov(t,x) since mean(t)=0 and var(t)=1

    slope = c.rolling(win, min_periods=win).apply(_slope, raw=False)
    slope_s = slope.ewm(span=ema_smooth, adjust=False).mean().shift(1)
    ds = slope_s.shift(-1) - slope_s

    y = np.ones(len(df), dtype=int)

    if mode == "z":
        mu = ds.rolling(lookback).mean().shift(1)
        sd = ds.rolling(lookback).std().shift(1)
        z = (ds - mu) / (sd + 1e-12)
        y[z >  deadzone] = 2
        y[z < -deadzone] = 0

    elif mode == "robust":
        med = ds.rolling(lookback).median().shift(1)
        mad = ds.rolling(lookback).apply(_mad, raw=True).shift(1)
        z = (ds - med) / (1.4826 * (mad + 1e-12))
        y[z >  deadzone] = 2
        y[z < -deadzone] = 0

    elif mode == "quantile":
        lo = ds.rolling(lookback).quantile(q_low).shift(1)
        hi = ds.rolling(lookback).quantile(q_high).shift(1)
        y[ds > hi] = 2
        y[ds < lo] = 0

    else:
        raise ValueError(f"unknown mode={mode}")

    s = pd.Series(y, index=df.index, name="label")
    s.attrs.update(dict(win=int(win), ema_smooth=int(ema_smooth), mode=str(mode),
                        deadzone=float(deadzone), lookback=int(lookback),
                        q_low=float(q_low), q_high=float(q_high)))
    return s 