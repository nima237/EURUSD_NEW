# labels/regime_ema_slope.py
import numpy as np, pandas as pd

def _atr14(df: pd.DataFrame) -> pd.Series:
    hl = df['EURUSD_High'] - df['EURUSD_Low']
    hc = (df['EURUSD_High'] - df['EURUSD_Close'].shift(1)).abs()
    lc = (df['EURUSD_Low']  - df['EURUSD_Close'].shift(1)).abs()
    tr = pd.concat([hl,hc,lc], axis=1).max(axis=1)
    return tr.ewm(span=14, adjust=False).mean().shift(1)

def build_labels(
    df: pd.DataFrame,
    short:int=10, long:int=30, roll:int=50,
    # dead-zones per regime (low / mid / high)
    dz_low:float=0.25, dz_mid:float=0.35, dz_high:float=0.45,
    q_low:float=0.33, q_high:float=0.66,
    col_close:str='EURUSD_Close'
) -> pd.Series:
    """
    Regime-aware EMA-slope day-ahead labeling: choose dead-zone by ATR regime.
    """
    c = df[col_close].astype(float)
    ema_s = c.ewm(span=short, adjust=False).mean()
    ema_l = c.ewm(span=long,  adjust=False).mean()
    m  = (ema_s - ema_l).shift(1)
    dm = m.shift(-1) - m
    mu = dm.rolling(roll).mean().shift(1)
    sd = dm.rolling(roll).std().shift(1)
    z  = (dm - mu) / (sd + 1e-12)

    atr = _atr14(df)
    lo, hi = atr.quantile(q_low), atr.quantile(q_high)
    dz = np.where(atr <= lo, dz_low, np.where(atr >= hi, dz_high, dz_mid))

    y = np.ones(len(df), dtype=int)
    y[z >  dz] = 2
    y[z < -dz] = 0

    s = pd.Series(y, index=df.index, name='label')
    s.attrs.update(dict(dz_low=dz_low, dz_mid=dz_mid, dz_high=dz_high, q_low=q_low, q_high=q_high))
    return s 