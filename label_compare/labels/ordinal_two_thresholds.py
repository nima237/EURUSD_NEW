# labels/ordinal_two_thresholds.py
import numpy as np, pandas as pd

def build_labels(df: pd.DataFrame,
                 short:int=10, long:int=30, roll:int=50,
                 delta_down:float=0.50,   # stricter for Down
                 delta_up:float=0.40,     # a bit looser for Up
                 col_close:str='EURUSD_Close') -> pd.Series:
    c = df[col_close].astype(float)
    ema_s = c.ewm(span=short, adjust=False).mean()
    ema_l = c.ewm(span=long,  adjust=False).mean()
    m  = (ema_s - ema_l).shift(1)
    dm = m.shift(-1) - m
    mu = dm.rolling(roll).mean().shift(1)
    sd = dm.rolling(roll).std().shift(1)
    z  = (dm - mu) / (sd + 1e-12)

    y = np.ones(len(df), dtype=int)
    y[z >  delta_up]  = 2
    y[z < -delta_down]= 0
    s = pd.Series(y, index=df.index, name='label')
    s.attrs.update(dict(delta_down=float(delta_down), delta_up=float(delta_up)))
    return s 