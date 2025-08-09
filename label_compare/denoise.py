# denoise.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def sequential_cv_probs(X_train, y_train, n_bins:int=5):
    """
    Time-ordered CV: split train into bins; for bin t, train on [0..t-1], predict on bin t.
    Returns p_hat for each train sample (aligned to y_train.index order).
    """
    n = len(X_train); idx = np.arange(n)
    bins = np.array_split(idx, n_bins)
    proba = np.zeros((n, len(np.unique(y_train))))
    for b in range(1, len(bins)):
        tr = np.concatenate(bins[:b]); va = bins[b]
        if len(tr)==0 or len(va)==0: continue
        rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1, random_state=77, class_weight='balanced_subsample')
        rf.fit(X_train.iloc[tr], y_train.iloc[tr])
        p = rf.predict_proba(X_train.iloc[va])
        proba[va, :] = p
    return proba

def denoise_labels_train(X_train, y_train, tau:float=0.5, mode:str="neutral"):
    """
    Compute self-confidence p_hat(true_label) via sequential CV; if below tau:
      - mode='neutral': set label to 1 (Neutral)
      - mode='drop': drop sample
    Returns possibly modified y_train and a mask of kept samples.
    """
    p = sequential_cv_probs(X_train, y_train, n_bins=5)
    y_true = y_train.values
    conf = p[np.arange(len(y_true)), y_true]
    mask = np.ones(len(y_true), dtype=bool)
    if mode=="drop":
        mask = conf >= tau
        return y_train.iloc[mask], mask
    else:
        y_new = y_train.copy()
        y_new.loc[conf < tau] = 1
        return y_new, mask 