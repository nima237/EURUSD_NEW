import numpy as np, pandas as pd

def build_labels(df: pd.DataFrame,
                 q:float=1e-6, r:float=1e-4,
                 roll:int=50,
                 deadzone:float=None,
                 deadzone_grid=(0.10,0.15,0.20,0.25,0.35),
                 target_neutral=(0.25,0.40),
                 col_close:str='EURUSD_Close') -> pd.Series:
    y = df[col_close].astype(float).values
    n = len(y)
    F = np.array([[1.,1.],[0.,1.]])
    H = np.array([[1.,0.]])
    Q = q * np.eye(2)
    R = np.array([[r]])
    x = np.zeros((n,2)); P = np.zeros((n,2,2))
    x[0] = [y[0], 0.0]; P[0] = np.eye(2)
    for t in range(1,n):
        x_pred = F @ x[t-1]; P_pred = F @ P[t-1] @ F.T + Q
        z = y[t] - (H @ x_pred)[0]
        S = H @ P_pred @ H.T + R
        K = (P_pred @ H.T) @ np.linalg.inv(S)
        x[t] = x_pred + (K.flatten() * z)
        P[t] = (np.eye(2) - K @ H) @ P_pred
    slope = pd.Series(x[:,1], index=df.index).shift(1)
    ds = slope.shift(-1) - slope
    mu = ds.rolling(roll).mean().shift(1)
    sd = ds.rolling(roll).std().shift(1)
    z  = (ds - mu) / (sd + 1e-12)
    dzs = [deadzone] if deadzone is not None else list(deadzone_grid)
    cands=[]
    for d in dzs:
        y = np.ones(n, dtype=int)
        y[z >  d] = 2
        y[z < -d] = 0
        cands.append((y, (y==1).mean(), d))
    low, high = target_neutral; target = 0.5*(low+high)
    y_best, neu, dsel = min(cands, key=lambda t: abs(t[1]-target))
    s = pd.Series(y_best, index=df.index, name='label')
    s.attrs['deadzone'] = dsel
    return s 