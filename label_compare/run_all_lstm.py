# run_all_lstm.py
import argparse, os, json, importlib
import numpy as np, pandas as pd
from tqdm import tqdm
from utils import load_df, build_features, train_test_split_time, compute_report, ASCII_SEP
from model.lstm import train_eval_lstm
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import mutual_info_classif
from presets import PRESETS_LSTM, DEFAULT_STRONG, ALL_METHODS

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="Dataset_Cleaned.csv")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--kwargs", type=str, default="", help="JSON kwargs for labeler")
    ap.add_argument("--ws_labelers", nargs="*", default=["ema_slope","rolling_slope","kalman_trend"])
    # Scaling and feature selection
    ap.add_argument("--scale", choices=["none","standard","robust"], default="standard")
    ap.add_argument("--top_k", type=int, default=32)  # تعداد فیچرهای برتر؛ 0 یعنی همه
    # LSTM hparams
    ap.add_argument("--seq_len", type=int, default=45)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    # Presets and method selection
    ap.add_argument("--use_presets", action="store_true")
    ap.add_argument("--which", choices=["strong","all"], default="strong")
    # Neutral mapping
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--gamma", type=float, default=0.12)
    ap.add_argument("--boost_neutral", type=float, default=1.6)
    # Auto-tuning for triple_barrier
    ap.add_argument("--autotune_tb", action="store_true",
                    help="Auto-tune triple_barrier k_mult on train only.")
    ap.add_argument("--tb_grid", type=str, default="0.8,0.9,1.0,1.1,1.2,1.3")
    ap.add_argument("--tb_neu_range", type=str, default="0.20,0.45")
    ap.add_argument("--out", type=str, default="outputs/label_report_lstm.txt")
    args = ap.parse_args()

    # Set default methods if not provided
    if args.methods is None or len(args.methods)==0:
        args.methods = DEFAULT_STRONG if args.which=="strong" else ALL_METHODS

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = load_df(args.csv)

    if args.kwargs:
        try: lb_kwargs_base = json.loads(args.kwargs)
        except Exception: lb_kwargs_base = {}
    else:
        lb_kwargs_base = {}

    text_blocks = []
    print(f"🚀 Testing {len(args.methods)} labeling methods with LSTM...")
    
    for i, m in enumerate(tqdm(args.methods, desc="Processing methods", unit="method")):
        try:
            mod = importlib.import_module(f"labels.{m}")
        except Exception as e:
            tqdm.write(f"❌ Error importing {m}: {e}")
            text_blocks.append("\n".join([ASCII_SEP, f"[METHOD] {m}", f"ERROR: cannot import labeler ({e})"]))
            continue
        
        tqdm.write(f"📊 Processing {m}...")

        lb_kwargs = dict(lb_kwargs_base)
        if args.use_presets and m in PRESETS_LSTM:
            lb_kwargs.update(PRESETS_LSTM[m])
        if m == "weak_supervision" and "base_labelers" not in lb_kwargs and m in PRESETS_LSTM:
            lb_kwargs["base_labelers"] = PRESETS_LSTM[m]["base_labelers"]

        # Auto-tuning for triple_barrier
        if m == "triple_barrier" and args.autotune_tb:
            # grid over k_mult using only TRAIN split stats (no leakage)
            k_list = [float(x) for x in args.tb_grid.split(",") if x.strip()]
            neu_lo, neu_hi = [float(x) for x in args.tb_neu_range.split(",")]
            best_k, best_score = None, -1e9
            best_labels = None

            tqdm.write(f"  🔧 Auto-tuning triple_barrier with {len(k_list)} k_mult values...")
            # We will temporarily build labels per k, then split, scale, select features, compute MI on train
            for k in tqdm(k_list, desc="  Tuning k_mult", leave=False):
                try:
                    tmp_labels = importlib.import_module("labels.triple_barrier").build_labels(df, k_mult=k, horizon=1, tie="neutral")
                except Exception as e:
                    continue
                dft = df.copy(); dft["LABEL"] = tmp_labels.astype(int)
                dft = dft.dropna(subset=["LABEL"])
                y_full = dft["LABEL"].astype(int)
                X_full = build_features(dft, drop_cols=["LABEL"])
                valid = X_full.dropna().index.intersection(y_full.index)
                X_full, y_full = X_full.loc[valid], y_full.loc[valid]

                # time split 80/20 just for scoring
                X_tr0, X_te0 = train_test_split_time(X_full, frac=0.8)
                y_tr0 = y_full.loc[X_tr0.index]

                # scale and feature select on train only
                if args.scale == "standard":
                    scaler0 = StandardScaler().fit(X_tr0)
                elif args.scale == "robust":
                    scaler0 = RobustScaler().fit(X_tr0)
                else:
                    scaler0 = None
                X_trs = pd.DataFrame(scaler0.transform(X_tr0), index=X_tr0.index, columns=X_tr0.columns) if scaler0 else X_tr0

                if args.top_k and args.top_k > 0 and args.top_k < X_trs.shape[1]:
                    mi_vec = mutual_info_classif(X_trs, y_tr0, discrete_features=False, random_state=42)
                    cols_idx = np.argsort(mi_vec)[::-1][:args.top_k]
                    X_trs = X_trs.iloc[:, cols_idx]

                # objective: average MI (proxy for separability) with penalty if neutral share out of target range
                mi_val = mutual_info_classif(X_trs, y_tr0, discrete_features=False, random_state=42).mean()
                neu_share = (y_tr0 == 1).mean()
                penalty = 0.0 if (neu_share >= neu_lo and neu_share <= neu_hi) else (abs(neu_share - 0.5*(neu_lo+neu_hi)) * 2.0)
                score = mi_val - penalty

                if score > best_score:
                    best_score = score
                    best_k = k
                    best_labels = tmp_labels

            if best_labels is not None:
                labels = best_labels
                lb_kwargs["k_mult"] = best_k
            else:
                labels = mod.build_labels(df, **lb_kwargs)
        else:
            tqdm.write(f"  🏷️  Generating {m} labels...")
            labels = mod.build_labels(df, **lb_kwargs)

        dfx = df.copy(); dfx["LABEL"] = labels.astype("float")
        dfx = dfx.dropna(subset=["LABEL"])
        y = dfx["LABEL"].astype(int)
        X = build_features(dfx, drop_cols=["LABEL"])
        valid = X.dropna().index.intersection(y.index)
        X, y = X.loc[valid], y.loc[valid]

        # time split 80/20
        X_tr, X_te = train_test_split_time(X, frac=0.8)
        y_tr, y_te = y.loc[X_tr.index], y.loc[X_te.index]

        # ==== SCALE on train only ====
        if args.scale == "standard":
            scaler = StandardScaler().fit(X_tr)
        elif args.scale == "robust":
            scaler = RobustScaler().fit(X_tr)
        else:
            scaler = None

        if scaler is not None:
            X_tr_s = pd.DataFrame(scaler.transform(X_tr), index=X_tr.index, columns=X_tr.columns)
            X_te_s = pd.DataFrame(scaler.transform(X_te), index=X_te.index, columns=X_te.columns)
        else:
            X_tr_s, X_te_s = X_tr, X_te

        # ==== FEATURE SELECTION on train only (MI) ====
        if args.top_k and args.top_k > 0 and args.top_k < X_tr_s.shape[1]:
            mi = mutual_info_classif(X_tr_s, y_tr, discrete_features=False, random_state=42)
            idx = np.argsort(mi)[::-1][:args.top_k]
            cols_sel = X_tr_s.columns[idx]
            X_tr_s = X_tr_s[cols_sel]; X_te_s = X_te_s[cols_sel]
        else:
            cols_sel = X_tr_s.columns

        # edge case: if test has <2 classes, metrics will be degenerate; just run anyway
        y_pred, proba, pad = train_eval_lstm(
            X_tr_s, y_tr, X_te_s, y_te,
            seq_len=args.seq_len, hidden=args.hidden, num_layers=args.layers, dropout=args.dropout,
            lr=args.lr, epochs=args.epochs, batch_size=args.batch
        )

        # Apply neutral mapping
        pmax = proba.max(axis=1)
        p_up, p_dn = proba[:,2], proba[:,0]
        uncertain = (pmax < args.theta) | (np.abs(p_up - p_dn) < args.gamma)
        y_pred = y_pred.copy()
        y_pred[uncertain] = 1

        # y_pred/proba correspond to test from index (seq_len-1) onward; align lengths
        if len(y_pred) < len(y_te):
            y_te_eval = y_te.iloc[args.seq_len-1:]
        else:
            y_te_eval = y_te

        # skip if empty
        if len(y_te_eval)==0:
            tqdm.write(f"  ⚠️  {m}: No evaluable test samples")
            text_blocks.append("\n".join([ASCII_SEP, f"[METHOD] {m}", "No evaluable test samples (too short after seq_len)."]))
            continue

        tqdm.write(f"  📈 Training LSTM for {m}...")
        from utils import compute_report
        report = compute_report(y_te_eval.values, y_pred)
        
        tqdm.write(f"  ✅ {m} completed!")

        dist = y_te_eval.value_counts(normalize=True).sort_index()
        dist_str = ", ".join([f"{int(k)}={v*100:.1f}%" for k,v in dist.items()])

        header = f"[METHOD] {m}  [MODEL=LSTM(seq_len={args.seq_len}, hidden={args.hidden}, layers={args.layers}, dropout={args.dropout}, scale={args.scale}, top_k={args.top_k})]"
        block = "\n".join([ASCII_SEP, header, f"Test class distribution: {dist_str}", report])
        text_blocks.append(block)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(text_blocks))
    print(f"Done. Report saved to {args.out}")

if __name__ == "__main__":
    main() 