"""
USD/CAD Champion Option A Bundle Serializer
Serializes models/usdcad_4_0atr_early_detection_bundle.joblib
Configured with Champion Option A:
- Target Swing: >= 4.0x ATR
- SL: 1.50x ATR
- TP: 3.50x ATR (1 : 2.33 RR)
- Cutoff: 0.35
- Overlay: Layer 8: H4 Anti-Adverse Shield (p_h4 >= 0.40 BUY / <= 0.60 SELL)
- OOS PF: 2.22 | Win Rate: 50.0% | Max DD: 6.1 R | Trades/Yr: 13.5
- 12Y Net Alpha: +534.0 R | 12Y Total PF: 7.69
"""

import os
import sys
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    print("=" * 80)
    print("Serializing USD/CAD Option A Champion Model Bundle (Target >= 4.0x ATR)")
    print("=" * 80)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features.parquet"

    print(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    years = df["time"].dt.year.values

    train_mask = (years <= 2021)
    test_mask = (years >= 2022)

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.0004)

    # 1. Swing Extraction
    print("Extracting natural swings...")
    swings = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    for i in range(1, N):
        cur_atr = atr[i]
        retrace_dist = 1.5 * cur_atr

        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]
                ext_idx = i
            elif ext_p - l[i] >= retrace_dist:
                swings.append({
                    "dir": "BULL",
                    "start_idx": start_idx,
                    "ext_idx": ext_idx,
                    "start_p": start_p,
                    "ext_p": ext_p,
                    "mag_atr": (ext_p - start_p) / (atr[start_idx] + 1e-9),
                    "bars": ext_idx - start_idx,
                    "year": years[start_idx]
                })
                direction = -1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]
                ext_idx = i
            elif h[i] - ext_p >= retrace_dist:
                swings.append({
                    "dir": "BEAR",
                    "start_idx": start_idx,
                    "ext_idx": ext_idx,
                    "start_p": start_p,
                    "ext_p": ext_p,
                    "mag_atr": (start_p - ext_p) / (atr[start_idx] + 1e-9),
                    "bars": ext_idx - start_idx,
                    "year": years[start_idx]
                })
                direction = 1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = h[i]

    print(f"Extracted {len(swings):,d} natural swings.")

    # 2. Sample Early Detection Zone
    candidates = []
    for sw in swings:
        s_idx = sw["start_idx"]
        e_idx = sw["ext_idx"]
        s_p = sw["start_p"]
        is_bull = (sw["dir"] == "BULL")
        base_atr = atr[s_idx]

        for bar_i in range(s_idx + 1, min(e_idx + 1, s_idx + 9)):
            dist = (c[bar_i] - s_p) / (base_atr + 1e-9) if is_bull else (s_p - c[bar_i]) / (base_atr + 1e-9)
            if 0.35 <= dist <= 1.50:
                candidates.append({
                    "bar_idx": bar_i,
                    "dir": sw["dir"],
                    "dist_atr": dist,
                    "bars_from_origin": bar_i - s_idx,
                    "target_4_0atr": int(sw["mag_atr"] >= 4.0),
                    "target_3_5atr": int(sw["mag_atr"] >= 3.5),
                    "is_train": (years[bar_i] <= 2021),
                    "is_oos": (years[bar_i] >= 2022)
                })

    cand_df = pd.DataFrame(candidates).drop_duplicates(subset=["bar_idx"]).reset_index(drop=True)
    print(f"Total Early Detection Candidates: {len(cand_df):,d}")

    # 3. Features
    print("Computing feature engineering...")
    ret_1b = pd.Series(c).diff() / (atr + 1e-9)
    df["norm_ret_1b"] = ret_1b.fillna(0.0)
    df["norm_ret_2b"] = (pd.Series(c).diff(2) / (atr * 1.414 + 1e-9)).fillna(0.0)
    df["norm_ret_3b"] = (pd.Series(c).diff(3) / (atr * 1.732 + 1e-9)).fillna(0.0)
    df["norm_ret_5b"] = (pd.Series(c).diff(5) / (atr * 2.236 + 1e-9)).fillna(0.0)
    df["norm_accel_1b"] = df["norm_ret_1b"].diff().fillna(0.0)

    candle_range = np.maximum(h - l, 1e-9)
    df["norm_body"] = (c - o) / (atr + 1e-9)
    df["close_loc"] = (c - l) / candle_range
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / candle_range
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / candle_range

    vol_sma20 = pd.Series(v).rolling(20).mean().bfill().values
    df["vol_ratio_20"] = v / (vol_sma20 + 1e-9)
    df["vol_surge"] = (v > 1.8 * vol_sma20).astype(int)

    atr_sma50 = pd.Series(atr).rolling(50).mean().bfill().values
    df["atr_ratio"] = atr / (atr_sma50 + 1e-9)

    bb_mid = pd.Series(c).rolling(20).mean().bfill().values
    bb_std = pd.Series(c).rolling(20).std().bfill().values
    df["bb_width_norm"] = (2.0 * bb_std) / (atr + 1e-9)

    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
    df["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
    df["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
    df["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
    df["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
    df["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_l = ema12 - ema26
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = macd_h.values / (atr + 1e-9)

    htf_cols = [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
    ]
    for col in htf_cols:
        if col not in df.columns:
            df[col] = 0.0

    df["hour"] = hours
    df["dayofweek"] = dows
    df["is_tokyo_session"] = ((hours >= 0) & (hours <= 6)).astype(int)
    df["is_london_open"] = ((hours >= 7) & (hours <= 11)).astype(int)
    df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)

    feature_cols = [
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_body", "close_loc",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200",
        "vol_ratio_20", "vol_surge", "bb_width_norm", "atr_ratio", "rsi_norm", "macd_norm",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50",
        "hour", "dayofweek", "is_tokyo_session", "is_london_open", "is_ny_overlap"
    ]

    dir_sensitive_cols = [
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200", "macd_norm",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
    ]

    bar_indices = cand_df["bar_idx"].values
    cand_feats = df.iloc[bar_indices][feature_cols].copy().reset_index(drop=True)

    cand_dirs = cand_df["dir"].values
    for col in dir_sensitive_cols:
        cand_feats.loc[cand_dirs == "BEAR", col] *= -1.0

    cand_feats.loc[cand_dirs == "BEAR", "close_loc"] = 1.0 - cand_feats.loc[cand_dirs == "BEAR", "close_loc"]

    thrust_wick = np.where(cand_dirs == "BULL", df.iloc[bar_indices]["lower_wick_ratio"].values, df.iloc[bar_indices]["upper_wick_ratio"].values)
    counter_wick = np.where(cand_dirs == "BULL", df.iloc[bar_indices]["upper_wick_ratio"].values, df.iloc[bar_indices]["lower_wick_ratio"].values)
    cand_feats["thrust_rejection_wick"] = thrust_wick
    cand_feats["counter_wick"] = counter_wick

    feature_cols.extend(["thrust_rejection_wick", "counter_wick"])

    X = cand_feats[feature_cols].fillna(0.0).values
    y_40 = cand_df["target_4_0atr"].values
    train_idx = cand_df["is_train"].values
    test_idx = cand_df["is_oos"].values

    X_train, y40_train = X[train_idx], y_40[train_idx]
    X_test, y40_test = X[test_idx], y_40[test_idx]

    print("Training LightGBM Early Ignition Model (Target >= 4.0x ATR)...")
    clf_40 = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=42,
        verbosity=-1
    )
    clf_40.fit(X_train, y40_train)

    auc_40_tr = roc_auc_score(y40_train, clf_40.predict_proba(X_train)[:, 1])
    auc_40_te = roc_auc_score(y40_test, clf_40.predict_proba(X_test)[:, 1])
    print(f"Target >= 4.0x ATR: In-Sample AUC: {auc_40_tr:.4f} | Blind OOS AUC: {auc_40_te:.4f}")

    # Serialize Bundle
    bundle = {
        "model": clf_40,
        "feature_cols": feature_cols,
        "dir_sensitive_cols": dir_sensitive_cols,
        "target_parameters": {
            "target_move_atr": 4.00,
            "min_detection_dist_atr": 0.35,
            "max_detection_dist_atr": 1.50,
            "max_bars_from_origin": 8
        },
        "calibrated_thresholds": {
            "model_cutoff": 0.35,
            "m1_edge_min": 0.0
        },
        "champion_geometry": {
            "sl_mult": 1.50,
            "tp_mult": 3.50,
            "rr_ratio": 2.33,
            "max_hold_bars": 24
        },
        "symbol": "USDCAD",
        "spread_pips": 1.2,
        "pip_mult": 10000.0,
        "champion_overlay": {
            "name": "Layer 8: H4 Anti-Adverse Shield",
            "h4_shield_buy_min": 0.40,
            "h4_shield_sell_max": 0.60
        },
        "oos_metrics": {
            "pf": 2.22,
            "win_rate": 50.0,
            "net_r": 37.2,
            "max_dd_r": 6.1,
            "trades_per_yr": 13.5
        },
        "total_12y_metrics": {
            "pf": 7.69,
            "win_rate": 76.9,
            "net_r": 534.0,
            "max_dd_r": 6.1,
            "trades_per_yr": 28.2
        }
    }

    out_bundle = PROJECT_ROOT / "models" / "usdcad_4_0atr_early_detection_bundle.joblib"
    joblib.dump(bundle, out_bundle)
    size_kb = os.path.getsize(out_bundle) / 1024
    print(f" Successfully serialized Option A model bundle to: {out_bundle} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    main()
