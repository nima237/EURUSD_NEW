#!/usr/bin/env python3
"""
Compute overlap between each labeling method and realized next-day direction.
Realized labels are built from next-day returns with a neutral band defined by
the 33rd percentile of absolute returns (global). This yields 3 classes:
  0: bearish (ret < -thr), 1: neutral (|ret| <= thr), 2: bullish (ret > thr)
Outputs agreement, Cohen's kappa, and MCC for each label column.
"""
import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score, matthews_corrcoef

def build_realized_labels(df: pd.DataFrame, close_col: str = 'EURUSD_Close') -> pd.Series:
    c = df[close_col].astype(float)
    ret = (c.shift(-1) - c) / c
    # neutral band via global 33rd percentile of absolute returns
    thr = np.nanquantile(ret.abs(), 0.33)
    labels = np.ones(len(df), dtype=int)
    labels[ret > thr] = 2
    labels[ret < -thr] = 0
    s = pd.Series(labels, index=df.index, name='realized_label', dtype=int)
    return s

def main():
    # Locate combined labels CSV (generated earlier)
    candidates = [
        os.path.join('..', 'dataset_with_all_labels.csv'),
        'dataset_with_all_labels.csv',
    ]
    csv_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
    df = pd.read_csv(csv_path)

    # Build realized labels
    realized = build_realized_labels(df)

    # Collect label columns
    label_cols = [col for col in df.columns if col.startswith('label_')]

    rows = []
    for col in label_cols:
        y_true = realized
        y_pred = df[col]
        mask = y_true.notna() & y_pred.notna()
        y_t = y_true[mask].astype(int)
        y_p = y_pred[mask].astype(int)
        if len(y_t) == 0:
            continue
        agree = (y_t == y_p).mean()
        kappa = cohen_kappa_score(y_t, y_p, labels=[0,1,2])
        mcc = matthews_corrcoef(y_t, y_p)
        rows.append({'labeler': col.replace('label_',''), 'agreement': agree, 'kappa': kappa, 'mcc': mcc})

    res = pd.DataFrame(rows).sort_values(['agreement','kappa','mcc'], ascending=False)
    # Print summary
    print('Realized-label overlap (top 10 by agreement)')
    print(res.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print('\nFull summary saved to label_overlap_realized.csv')
    out_csv = os.path.join(os.path.dirname(csv_path), 'label_overlap_realized.csv')
    res.to_csv(out_csv, index=False)

if __name__ == '__main__':
    main()


