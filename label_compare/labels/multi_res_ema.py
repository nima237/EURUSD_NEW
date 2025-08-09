# labels/multi_res_ema.py
import numpy as np, pandas as pd

PAIRS = [(5,13), (8,21), (10,30), (12,26), (21,55)]

def _z_from_dm(c: pd.Series, short:int, long:int, roll:int=50):
    ema_s = c.ewm(span=short, adjust=False).mean()
    ema_l = c.ewm(span=long,  adjust=False).mean()
    m = (ema_s - ema_l).shift(1)
    dm = m.shift(-1) - m                      # day-ahead change (for label only)
    mu = dm.rolling(roll).mean().shift(1)
    sd = dm.rolling(roll).std().shift(1)
    return (dm - mu) / (sd + 1e-12)

def build_labels(df: pd.DataFrame,
                 pairs=None, roll:int=30,
                 deadzone:float=0.30,
                 col_close:str='EURUSD_Close') -> pd.Series:
    c = df[col_close].astype(float)
    pairs = pairs or PAIRS
    Z = [ _z_from_dm(c, a, b, roll) for (a,b) in pairs ]
    # bounded aggregation to prevent one z from dominating
    def squash(z): return z / (1.0 + np.abs(z))
    agg = sum(squash(z) for z in Z) / len(Z)
    y = np.ones(len(df), dtype=int)
    y[agg >  deadzone] = 2
    y[agg < -deadzone] = 0
    s = pd.Series(y, index=df.index, name='label')
    s.attrs.update(dict(deadzone=float(deadzone), pairs=pairs, roll=int(roll)))
    return s 