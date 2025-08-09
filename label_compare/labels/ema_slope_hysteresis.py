# labels/ema_slope_hysteresis.py
import numpy as np, pandas as pd

def build_labels(
    df: pd.DataFrame,
    short:int=10, long:int=30, roll:int=50,
    delta_in:float=0.25, delta_out:float=0.45,
    target_neutral=(0.25, 0.40),
    col_close:str='EURUSD_Close'
) -> pd.Series:
    """
    Hysteresis version of EMA-slope day-ahead labeling.
    Enter Up/Down when |z| crosses delta_in; exit/reverse only when |z| crosses delta_out (> delta_in).
    """
    c = df[col_close].astype(float)
    ema_s = c.ewm(span=short, adjust=False).mean()
    ema_l = c.ewm(span=long,  adjust=False).mean()
    m = (ema_s - ema_l).shift(1)              # known at t
    dm = m.shift(-1) - m                      # for labeling only (day-ahead)
    mu = dm.rolling(roll).mean().shift(1)
    sd = dm.rolling(roll).std().shift(1)
    z  = (dm - mu) / (sd + 1e-12)

    y = np.ones(len(df), dtype=int)           # start as Neutral
    # simple state machine with hysteresis
    state = 1  # 0=Down, 1=Neutral, 2=Up
    for i, zi in enumerate(z):
        if np.isnan(zi):
            y[i] = 1
            continue
        if state == 1:
            if zi >  delta_in: state = 2
            elif zi < -delta_in: state = 0
        elif state == 2:
            if zi < -delta_out: state = 1
        elif state == 0:
            if zi >  delta_out: state = 1
        y[i] = state

    s = pd.Series(y, index=df.index, name='label')
    s.attrs['delta_in'] = float(delta_in)
    s.attrs['delta_out'] = float(delta_out)
    return s 