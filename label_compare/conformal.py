# conformal.py
import numpy as np
from typing import Dict, Any, Tuple

def split_train_calib(X_tr, y_tr, calib_frac=0.2):
    n = len(X_tr); cut = int((1.0 - calib_frac) * n)
    return (X_tr.iloc[:cut], y_tr.iloc[:cut]), (X_tr.iloc[cut:], y_tr.iloc[cut:])

def fit_calibrated_sets(model, X_train, y_train, X_calib, y_calib, alpha: float=0.1) -> Dict[str, Any]:
    """
    Mondrian conformal classification with nonconformity s(x,k)=1-p_hat(k).
    Returns per-class quantiles q_k computed on calibration.
    """
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_calib)
    K = proba.shape[1]
    s = 1.0 - proba  # nonconformity per class
    q = np.zeros(K)
    for k in range(K):
        # select calib samples of class k
        mask = (y_calib.values == k)
        sk = s[mask, k]
        if sk.size == 0:
            q[k] = 1.0
        else:
            q[k] = np.quantile(sk, 1.0 - alpha, interpolation='higher') if hasattr(np, "quantile") else np.percentile(sk, (1.0 - alpha) * 100.0)
    return dict(model=model, q=q)

def predict_sets(conformal_obj, X) -> Tuple[list, np.ndarray]:
    model = conformal_obj["model"]; q = conformal_obj["q"]
    proba = model.predict_proba(X)
    s = 1.0 - proba
    sets = []
    for i in range(len(X)):
        S = [k for k in range(proba.shape[1]) if s[i, k] <= q[k]]
        sets.append(S if len(S)>0 else [int(np.argmax(proba[i]))])
    return sets, proba

def sets_to_point_with_neutral(sets: list, neutral_if_multi: bool=True) -> np.ndarray:
    y = []
    for S in sets:
        if neutral_if_multi and len(S) > 1:
            y.append(1)  # Neutral
        else:
            y.append(S[0])
    return np.array(y, dtype=int) 