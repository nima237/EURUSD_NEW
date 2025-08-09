# run_all.py
import argparse, os, json, importlib
import numpy as np, pandas as pd
from utils import load_df, build_features, train_test_split_time, compute_report, ASCII_SEP
from model.rf import train_eval_rf
from presets import DEFAULT_STRONG

def _evaluate_simple(df, mod, lb_kwargs, out_blocks, conformal_alpha, conformal_map, denoise_tau, denoise_mode):
    from conformal import split_train_calib, fit_calibrated_sets, predict_sets, sets_to_point_with_neutral
    from denoise import denoise_labels_train
    labels = mod.build_labels(df, **lb_kwargs)
    dfx = df.copy(); dfx["LABEL"] = labels.astype("float")
    dfx = dfx.dropna(subset=["LABEL"])
    y = dfx["LABEL"].astype(int)
    X = build_features(dfx, drop_cols=["LABEL"])
    valid = X.dropna().index.intersection(y.index)
    X, y = X.loc[valid], y.loc[valid]
    X_tr, X_te = train_test_split_time(X, frac=0.8)
    y_tr, y_te = y.loc[X_tr.index], y.loc[X_te.index]

    # optional: denoise on train only
    if denoise_tau is not None:
        from denoise import denoise_labels_train
        y_tr, kept_mask = denoise_labels_train(X_tr, y_tr, tau=denoise_tau, mode=denoise_mode)

        # sync X_tr if drop mode
        if denoise_mode == "drop":
            X_tr = X_tr.iloc[kept_mask]

    if conformal_alpha is not None:
        # conformal set-valued evaluation
        (X_tr0, y_tr0), (X_cal, y_cal) = split_train_calib(X_tr, y_tr, calib_frac=0.2)
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=600, min_samples_leaf=3, class_weight='balanced_subsample', random_state=42, n_jobs=-1)
        conf_obj = fit_calibrated_sets(model, X_tr0, y_tr0, X_cal, y_cal, alpha=conformal_alpha)
        sets, proba = predict_sets(conf_obj, X_te)
        y_pred = sets_to_point_with_neutral(sets, neutral_if_multi=conformal_map)

        # compute set metrics
        cov = np.mean([ (y_te.values[i] in sets[i]) for i in range(len(y_te)) ])
        set_size = np.mean([ len(S) for S in sets ])

        report = compute_report(y_te.values, y_pred)
        dist = y_te.value_counts(normalize=True).sort_index()
        dist_str = ", ".join([f"{int(k)}={v*100:.1f}%" for k,v in dist.items()])
        header = "[CONFORMAL] set-valued -> mapped to 3-class"
        block = "\n".join([ASCII_SEP, header, f"Test class distribution: {dist_str}", report,
                           f"Set coverage: {cov:.4f}", f"Avg set size: {set_size:.3f}"])
        out_blocks.append(block)
    else:
        # standard RF
        y_pred, proba = train_eval_rf(X_tr, y_tr, X_te, y_te)
        report = compute_report(y_te.values, y_pred)
        dist = y_te.value_counts(normalize=True).sort_index()
        dist_str = ", ".join([f"{int(k)}={v*100:.1f}%" for k,v in dist.items()])
        out_blocks.append("\n".join([ASCII_SEP, f"Test class distribution: {dist_str}", report]))

def _evaluate_purged(df, mod, lb_kwargs, out_blocks, n_splits, embargo):
    from cv_purged import purged_splits
    labels = mod.build_labels(df, **lb_kwargs)
    dfx = df.copy(); dfx["LABEL"] = labels.astype("float")
    dfx = dfx.dropna(subset=["LABEL"])
    y = dfx["LABEL"].astype(int)
    X = build_features(dfx, drop_cols=["LABEL"])
    valid = X.dropna().index.intersection(y.index)
    X, y = X.loc[valid], y.loc[valid]

    splits = purged_splits(len(X), n_splits=n_splits, embargo=embargo)
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef, confusion_matrix, classification_report
    metrics = []
    for i,(tr,te) in enumerate(splits):
        y_pred, proba = train_eval_rf(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te])
        acc  = accuracy_score(y.iloc[te], y_pred)
        macro= f1_score(y.iloc[te], y_pred, average='macro')
        wF1  = f1_score(y.iloc[te], y_pred, average='weighted')
        ba   = balanced_accuracy_score(y.iloc[te], y_pred)
        mcc  = matthews_corrcoef(y.iloc[te], y_pred)
        cm   = confusion_matrix(y.iloc[te], y_pred, labels=[0,1,2])
        rep  = classification_report(y.iloc[te], y_pred, labels=[0,1,2], digits=3)
        fold_block = "\n".join([
            ASCII_SEP, f"[FOLD {i}] PurgedCV (embargo={embargo})",
            f"Accuracy: {acc:.4f}", f"Macro F1: {macro:.4f}",
            f"Weighted F1: {wF1:.4f}", f"Balanced Accuracy: {ba:.4f}",
            f"MCC: {mcc:.4f}", "Confusion Matrix:", str(cm), "Classification Report:", rep
        ])
        out_blocks.append(fold_block)
        metrics.append([acc, macro, wF1, ba, mcc])
    m = np.array(metrics); avg = m.mean(axis=0)
    out_blocks.append("\n".join([
        ASCII_SEP, "[PURGED-CV AVERAGES]",
        f"Accuracy: {avg[0]:.4f}", f"Macro F1: {avg[1]:.4f}",
        f"Weighted F1: {avg[2]:.4f}", f"Balanced Accuracy: {avg[3]:.4f}",
        f"MCC: {avg[4]:.4f}"
    ]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="Dataset_Cleaned.csv")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_STRONG)
    ap.add_argument("--kwargs", type=str, default="", help='JSON kwargs for labeler, e.g. "{\"horizon\":3,\"k_mult\":0.7}"')
    ap.add_argument("--ws_labelers", nargs="*", default=["ema_slope","rolling_slope","kalman_trend"])
    ap.add_argument("--out", type=str, default="outputs/label_report.txt")
    # Purged CV
    ap.add_argument("--cv", choices=["simple","purged"], default="simple")
    ap.add_argument("--n_splits", type=int, default=4)
    ap.add_argument("--embargo", type=int, default=5)
    # Conformal
    ap.add_argument("--conformal_alpha", type=float, default=None)
    ap.add_argument("--conformal_map_to_neutral", action="store_true")
    # Confident learning denoise on train
    ap.add_argument("--denoise_tau", type=float, default=None)
    ap.add_argument("--denoise_mode", choices=["neutral","drop"], default="neutral")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = load_df(args.csv)

    if args.kwargs:
        try: lb_kwargs_base = json.loads(args.kwargs)
        except Exception: lb_kwargs_base = {}
    else:
        lb_kwargs_base = {}

    text_blocks = []
    for m in args.methods:
        mod = importlib.import_module(f"labels.{m}")
        lb_kwargs = dict(lb_kwargs_base)
        if m == "weak_supervision" and "base_labelers" not in lb_kwargs:
            lb_kwargs["base_labelers"] = args.ws_labelers

        header = f"[METHOD] {m}"
        params = []
        # dry-run to get attrs after build; attrs will be appended inside evaluators
        if args.cv == "purged":
            _evaluate_purged(df, mod, lb_kwargs, text_blocks, args.n_splits, args.embargo)
        else:
            _evaluate_simple(df, mod, lb_kwargs, text_blocks,
                             args.conformal_alpha, args.conformal_map_to_neutral,
                             args.denoise_tau, args.denoise_mode)

        # If labeler exposes attrs, append to the header of the last block
        # (kept simple: not injecting here to avoid unicode/format issues)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(text_blocks))
    print(f"Done. Report saved to {args.out}")

if __name__ == "__main__":
    main()
