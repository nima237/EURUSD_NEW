import numpy as np, pandas as pd

def build_labels(df: pd.DataFrame,
                 short:int=8, long:int=26, roll:int=30,
                 deadzone:float=None,
                 deadzone_grid=(0.10,0.20,0.30,0.40),
                 target_neutral=(0.20,0.35),
                 col_close:str='EURUSD_Close') -> pd.Series:
    c = df[col_close].astype(float)
    ema_s = c.ewm(span=short, adjust=False).mean()
    ema_l = c.ewm(span=long,  adjust=False).mean()
    m = (ema_s - ema_l).shift(1)      # known at t
    dm_fwd = m.shift(-1) - m          # for labeling only (day-ahead)
    mu = dm_fwd.rolling(roll).mean().shift(1)
    sd = dm_fwd.rolling(roll).std().shift(1)
    z = (dm_fwd - mu) / (sd + 1e-12)
    if deadzone is not None:
        dzs = [deadzone]
    else:
        dzs = list(deadzone_grid)
    cands = []
    for d in dzs:
        y = np.ones(len(df), dtype=int)
        y[z >  d] = 2
        y[z < -d] = 0
        cands.append((y, (y==1).mean(), d))
    low, high = target_neutral
    target = 0.5*(low+high)
    y_best, neu, dsel = min(cands, key=lambda t: abs(t[1]-target))
    s = pd.Series(y_best, index=df.index, name='label')
    s.attrs['deadzone'] = dsel
    return s 