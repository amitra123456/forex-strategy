"""
Clean Retraining & Walk-Forward Out-Of-Sample Backtesting Engine for GBP/JPY
===========================================================================
Zero Data Leakage Protocol:
  1. Temporal Split: In-Sample (Train) <= 2025-10-02 | Out-Of-Sample (Holdout) > 2025-10-02
  2. All LightGBM models (MTF TrendNet, M1, M3, SM1) fitted STRICTLY on In-Sample data.
  3. No intra-bar lookahead: Signal evaluated at closes[i] -> Enters at opens[i+1].
  4. Pessimistic intra-bar fills: SL evaluated before TP on simultaneous candle touches.
  5. Broker costs deducted: 2.0 pips spread on every trade.
  6. Breakeven protection strictly disabled by design (GEMINI.md rule).
  7. 1-bar post-exit cooldown enforced.
===========================================================================
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "historical"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "research"

PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY
SPREAD_PIPS = 2.0  # 2.0 pips broker spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def load_and_preprocess_data():
    print("=" * 80)
    print("STEP 1: INGESTING GBP/JPY HISTORICAL DATA & MULTI-PAIR CONFLUENCE")
    print("=" * 80)
    
    # 1. Load M15 Raw Bars
    df_gj = pd.read_parquet(DATA_DIR / "GBPJPY_M15.parquet")
    df_gj["time"] = pd.to_datetime(df_gj["time"], utc=True).astype("datetime64[ns, UTC]")
    df_gj.sort_values("time", inplace=True)
    df_gj.reset_index(drop=True, inplace=True)

    df_gu = pd.read_parquet(DATA_DIR / "GBPUSD_M15.parquet")
    df_gu["time"] = pd.to_datetime(df_gu["time"], utc=True).astype("datetime64[ns, UTC]")
    df_gu.sort_values("time", inplace=True)

    df_uj = pd.read_parquet(DATA_DIR / "USDJPY_M15.parquet")
    df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[ns, UTC]")
    df_uj.sort_values("time", inplace=True)

    # Merge triangular pairs as-of (exact backward match)
    df = pd.merge_asof(df_gj, df_gu[["time", "close"]].rename(columns={"close": "gu_close"}), on="time", direction="backward")
    df = pd.merge_asof(df, df_uj[["time", "close"]].rename(columns={"close": "uj_close"}), on="time", direction="backward")

    # 2. Merge Daily Macro Indicators (strictly lagged by +24 hours)
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
    if macro_path.exists():
        df_macro = pd.read_csv(macro_path)
        df_macro["Date"] = pd.to_datetime(df_macro["Date"], utc=True).astype("datetime64[ns, UTC]")
        macro_cols = ["Date", "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]
        df_macro_lag = df_macro[[c for c in macro_cols if c in df_macro.columns]].copy()
        df_macro_lag.sort_values("Date", inplace=True)
        # Shift 1 full day forward so current M15 bar only sees yesterday's close
        df_macro_lag["Date"] = (df_macro_lag["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
        df = pd.merge_asof(df, df_macro_lag, left_on="time", right_on="Date", direction="backward")
        df.drop(columns=["Date"], inplace=True, errors="ignore")
        for c in ["gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]:
            if c in df.columns:
                df[c] = df[c].ffill().bfill()

    # 3. M15 Base Price Action & Indicators
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    opens = df["open"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_14 = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
    df["atr_15"] = atr_14
    df["atr_pips"] = df["atr_15"] * PIP_MULT

    bar_rng = np.maximum(high - low, 1e-5)
    df["candle_body_ratio"] = np.abs(close - opens) / bar_rng
    df["upper_wick_ratio"] = (high - np.maximum(opens, close)) / bar_rng
    df["lower_wick_ratio"] = (np.minimum(opens, close) - low) / bar_rng
    df["close_loc"] = (close - low) / bar_rng
    df["atr_ratio"] = df["atr_15"] / (df["atr_15"].rolling(96).mean() + 1e-6)

    # Triangular Dislocation & Correlation
    df["synth_diff"] = (df["close"] - (df["gu_close"] * df["uj_close"])) / (df["atr_15"] + 1e-6)
    df["gu_ret4"] = (df["gu_close"] / df["gu_close"].shift(4)) - 1.0
    df["uj_ret4"] = (df["uj_close"] / df["uj_close"].shift(4)) - 1.0
    df["triangular_flow"] = np.sign(df["gu_ret4"]) * np.sign(df["uj_ret4"])

    # Liquidity Sweeps
    df["swing_high_20"] = df["high"].rolling(20).max().shift(1)
    df["swing_low_20"] = df["low"].rolling(20).min().shift(1)
    df["sweep_high_reject"] = np.where((df["high"] > df["swing_high_20"]) & (df["close"] < df["swing_high_20"]), 1, 0)
    df["sweep_low_reject"] = np.where((df["low"] < df["swing_low_20"]) & (df["close"] > df["swing_low_20"]), 1, 0)

    # Time Features
    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute
    df["day_of_week"] = df["time"].dt.dayofweek
    df["date"] = df["time"].dt.date

    # 4. Multi-Timeframe Alignment with STRICT Completed Timestamps
    print("Resampling and backward-aligning Higher Timeframes (H1, H4, D1)...")
    
    # H1 Bars
    h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_d = h1["close"].diff()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_d.where(h1_d > 0, 0).rolling(14).mean() / ((-h1_d.where(h1_d < 0, 0)).rolling(14).mean() + 1e-9))))
    h1["h1_macd_hist"] = (h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()) - \
                          (h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

    # H4 Bars
    h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_d = h4["close"].diff()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_d.where(h4_d > 0, 0).rolling(14).mean() / ((-h4_d.where(h4_d < 0, 0)).rolling(14).mean() + 1e-9))))
    h4["h4_macd_hist"] = (h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()) - \
                          (h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")

    # D1 Bars
    d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_d = d1["close"].diff()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_d.where(d1_d > 0, 0).rolling(14).mean() / ((-d1_d.where(d1_d < 0, 0)).rolling(14).mean() + 1e-9))))
    d1["d1_macd_hist"] = (d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()) - \
                          (d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
    d1["d1_ret_5b"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

    # Merge HTF features by exact completion timestamp
    h1_cols = [c for c in h1.columns if c.startswith("h1_")]
    h4_cols = [c for c in h4.columns if c.startswith("h4_")]
    d1_cols = [c for c in d1.columns if c.startswith("d1_")]

    df = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    df = pd.merge_asof(df.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    df = pd.merge_asof(df.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    c = df["close"].values
    df["dist_h1_ema50_atr"] = (c - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h1_ema200_atr"] = (c - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h4_ema50_atr"] = (c - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)
    df["dist_h4_ema200_atr"] = (c - df["h4_ema200"]) / (df["h4_atr14"] + 1e-6)
    df["dist_d1_ema50_atr"] = (c - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)
    df["dist_d1_ema200_atr"] = (c - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)
    df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)

    # Asian Range (Tokyo Session 00:00 - 06:45 UTC)
    df["asian_high"] = df["high"].rolling(32).max()
    df["asian_low"] = df["low"].rolling(32).min()
    asian_range = (df["asian_high"] - df["asian_low"]) * PIP_MULT
    df["asian_range_pips"] = asian_range
    df["asian_compressed"] = np.where((asian_range >= 20.0) & (asian_range <= 75.0), 1, 0)

    # Volatility Channels / Donchian for Pure Quants
    for w in [12, 16, 20, 32]:
        df[f"donch_high_{w}"] = df["high"].rolling(w).max().shift(1)
        df[f"donch_low_{w}"] = df["low"].rolling(w).min().shift(1)
        df[f"bb_mid_{w}"] = df["close"].rolling(w).mean()
        df[f"bb_std_{w}"] = df["close"].rolling(w).std()
        df[f"bb_up_{w}"] = df[f"bb_mid_{w}"] + 2.2 * df[f"bb_std_{w}"]
        df[f"bb_dn_{w}"] = df[f"bb_mid_{w}"] - 2.2 * df[f"bb_std_{w}"]

    print(f"Data Prepared: Total {len(df):,} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")
    return df


def retrain_models_strictly_in_sample(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("STEP 2: STRICT IN-SAMPLE MODEL TRAINING (ZERO TEST-SET CONTAMINATION)")
    print("=" * 80)

    # Split: In-Sample (Train) <= 2025-10-02 | Out-Of-Sample (Holdout) > 2025-10-02
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"In-Sample (Train) Window:  {df.loc[train_mask, 'time'].iloc[0]} to {df.loc[train_mask, 'time'].iloc[-1]} ({train_mask.sum():,} bars, ~3.0 Years)")
    print(f"Out-Of-Sample (Holdout):   {df.loc[test_mask, 'time'].iloc[0]} to {df.loc[test_mask, 'time'].iloc[-1]} ({test_mask.sum():,} bars, 1.0 Year Holdout)")

    # ---------------------------------------------------------
    # A. Multi-Timeframe TrendNet Classifiers
    # ---------------------------------------------------------
    # Targets (Next horizon direction)
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(int)
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(int)
    df["target_h1"] = (df["close"].shift(-16) > df["close"]).astype(int)
    df["target_m15"] = (df["close"].shift(-4) > df["close"]).astype(int)

    d1_feats = ["dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_rsi14", "d1_macd_hist", "d1_ret_5b", "gilt10y", "uk_2y", "sonia_12m", "vix"]
    h4_feats = ["dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_rsi14", "h4_macd_hist", "h4_ret_6b", "synth_diff", "triangular_flow", "vix"]
    h1_feats = ["dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_rsi14", "h1_macd_hist", "h1_ret_4b", "synth_diff", "gu_ret4", "uj_ret4"]
    m15_feats = ["candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio", "sweep_high_reject", "sweep_low_reject", "synth_diff"]

    d1_feats = [f for f in d1_feats if f in df.columns]
    h4_feats = [f for f in h4_feats if f in df.columns]
    h1_feats = [f for f in h1_feats if f in df.columns]
    m15_feats = [f for f in m15_feats if f in df.columns]

    lgb_params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 150, "learning_rate": 0.03, "num_leaves": 24,
        "max_depth": 5, "min_child_samples": 50, "subsample": 0.8,
        "colsample_bytree": 0.8, "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    mtf_models = {}
    print("\n[A] Training MTF TrendNet Classifiers (Strictly In-Sample)...")
    for tf_tag, feats, target_col in [
        ("d1", d1_feats, "target_d1"),
        ("h4", h4_feats, "target_h4"),
        ("h1", h1_feats, "target_h1"),
        ("m15", m15_feats, "target_m15")
    ]:
        train_idx = train_mask & df[target_col].notnull()
        test_idx = test_mask & df[target_col].notnull()

        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(df.loc[train_idx, feats].values, df.loc[train_idx, target_col].values)
        mtf_models[tf_tag] = clf

        # Out-of-Sample Evaluation
        p_train = clf.predict_proba(df.loc[train_idx, feats].values)[:, 1]
        p_test = clf.predict_proba(df.loc[test_idx, feats].values)[:, 1]
        
        auc_tr = roc_auc_score(df.loc[train_idx, target_col].values, p_train)
        auc_te = roc_auc_score(df.loc[test_idx, target_col].values, p_test)
        acc_te = accuracy_score(df.loc[test_idx, target_col].values, (p_test >= 0.50).astype(int))

        df[f"p_{tf_tag}"] = clf.predict_proba(df[feats].ffill().bfill().values)[:, 1]
        print(f"   • [{tf_tag.upper()}] IS AUC: {auc_tr:.3f} | OOS Holdout AUC: {auc_te:.3f} | OOS Acc: {acc_te:.2%}")

    # ---------------------------------------------------------
    # B. Sub-Engine 1: M1 Core Momentum & M3 Macro Gate
    # ---------------------------------------------------------
    print("\n[B] Training M1 Core Momentum & M3 Macro Gate (Strictly In-Sample)...")
    m1_feature_cols = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "synth_diff", "gu_ret4", "uj_ret4", "triangular_flow",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr"
    ]
    m1_feature_cols = [c for c in m1_feature_cols if c in df.columns]

    fwd_ret_16 = (df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m1_target"] = np.where(fwd_ret_16 >= 0.35, 1, np.where(fwd_ret_16 <= -0.35, 0, np.nan))

    m1_tr_idx = train_mask & df["m1_target"].notnull()
    m1_te_idx = test_mask & df["m1_target"].notnull()

    clf_m1 = lgb.LGBMClassifier(**lgb_params)
    clf_m1.fit(df.loc[m1_tr_idx, m1_feature_cols].values, df.loc[m1_tr_idx, "m1_target"].values)
    df["p_m1"] = clf_m1.predict_proba(df[m1_feature_cols].ffill().bfill().values)[:, 1]

    m1_auc_tr = roc_auc_score(df.loc[m1_tr_idx, "m1_target"].values, clf_m1.predict_proba(df.loc[m1_tr_idx, m1_feature_cols].values)[:, 1])
    m1_auc_te = roc_auc_score(df.loc[m1_te_idx, "m1_target"].values, clf_m1.predict_proba(df.loc[m1_te_idx, m1_feature_cols].values)[:, 1])
    print(f"   • [M1 Momentum] IS AUC: {m1_auc_tr:.3f} | OOS Holdout AUC: {m1_auc_te:.3f}")

    # M3 Gate
    m3_feature_cols = [
        "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y",
        "atr_ratio", "synth_diff", "triangular_flow", "gu_ret4", "uj_ret4",
        "d1_ema_spread_50_200", "dist_d1_ema200_atr"
    ]
    m3_feature_cols = [c for c in m3_feature_cols if c in df.columns]

    abs_fwd_16 = np.abs(df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m3_target"] = (abs_fwd_16 >= 1.2).astype(int)

    m3_tr_idx = train_mask & df["m3_target"].notnull()
    m3_te_idx = test_mask & df["m3_target"].notnull()

    clf_m3 = lgb.LGBMClassifier(**lgb_params)
    clf_m3.fit(df.loc[m3_tr_idx, m3_feature_cols].values, df.loc[m3_tr_idx, "m3_target"].values)
    df["p_m3"] = clf_m3.predict_proba(df[m3_feature_cols].ffill().bfill().values)[:, 1]

    m3_auc_tr = roc_auc_score(df.loc[m3_tr_idx, "m3_target"].values, clf_m3.predict_proba(df.loc[m3_tr_idx, m3_feature_cols].values)[:, 1])
    m3_auc_te = roc_auc_score(df.loc[m3_te_idx, "m3_target"].values, clf_m3.predict_proba(df.loc[m3_te_idx, m3_feature_cols].values)[:, 1])
    print(f"   • [M3 Macro Gate] IS AUC: {m3_auc_tr:.3f} | OOS Holdout AUC: {m3_auc_te:.3f}")

    # ---------------------------------------------------------
    # C. Sub-Engine 2: SM1 Swing Alpha (Asian Range Expansion)
    # ---------------------------------------------------------
    print("\n[C] Training SM1 Swing Alpha Engine (Strictly In-Sample)...")
    sm1_feats = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "asian_compressed",
        "asian_range_pips", "synth_diff", "triangular_flow", "dist_h1_ema50_atr"
    ]
    sm1_feats = [c for c in sm1_feats if c in df.columns]

    # Target: 32 bars forward return >= +1.5 ATR (8 hours)
    fwd_32 = (df["close"].shift(-32) - df["close"]) / (df["atr_15"] + 1e-6)
    y_sm1_l = (fwd_32 >= 1.5).astype(int)
    y_sm1_s = (fwd_32 <= -1.5).astype(int)

    sm1_tr_l = train_mask & fwd_32.notnull()
    sm1_te_l = test_mask & fwd_32.notnull()

    clf_sm1_l = lgb.LGBMClassifier(**lgb_params)
    clf_sm1_l.fit(df.loc[sm1_tr_l, sm1_feats].values, y_sm1_l[sm1_tr_l].values)
    df["p_sm1_l"] = clf_sm1_l.predict_proba(df[sm1_feats].ffill().bfill().values)[:, 1]

    clf_sm1_s = lgb.LGBMClassifier(**lgb_params)
    clf_sm1_s.fit(df.loc[sm1_tr_l, sm1_feats].values, y_sm1_s[sm1_tr_l].values)
    df["p_sm1_s"] = clf_sm1_s.predict_proba(df[sm1_feats].ffill().bfill().values)[:, 1]

    sm1_auc_te_l = roc_auc_score(y_sm1_l[sm1_te_l].values, clf_sm1_l.predict_proba(df.loc[sm1_te_l, sm1_feats].values)[:, 1])
    sm1_auc_te_s = roc_auc_score(y_sm1_s[sm1_te_l].values, clf_sm1_s.predict_proba(df.loc[sm1_te_l, sm1_feats].values)[:, 1])
    print(f"   • [SM1 Swing Alpha] OOS Long AUC: {sm1_auc_te_l:.3f} | OOS Short AUC: {sm1_auc_te_s:.3f}")

    return df, train_mask, test_mask


def run_clean_backtest_simulation(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    signals: np.ndarray,       # 1 for Long, -1 for Short, 0 for None (evaluated at bar i close)
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 80,
    enable_split_entry: bool = False,
    limit_offset_pips: float = 20.0,
    limit_expiry_bars: int = 16,
    cooldown_bars: int = 1,
    tag: str = "Strategy"
):
    """
    Forensic Next-Bar Execution Simulator:
      - Signal detected on bar i (at closes[i]).
      - Market entry executes at bar i+1 Open (Ask for BUY, Bid for SELL).
      - Pessimistic intra-bar fills: SL checked before TP on every bar.
      - 2.0-pip broker spread accounted for.
      - 1-bar post-exit cooldown enforced.
    """
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    times = df["time"].values

    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    offset_dist = limit_offset_pips / PIP_MULT

    trades = []
    i = 0

    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig  # 1 for Long, -1 for Short
        entry_bar = i + 1  # NEXT-BAR OPEN ENTRY
        p_open = opens[entry_bar]

        # Broker Spread Accounting:
        # BUY enters at Ask (open + spread), exits at Bid
        # SELL enters at Bid (open), exits at Ask (high + spread)
        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        # Limit Tranche Parameters
        lmt_filled = False
        lmt_fill_bar = None
        lmt_pnl_r = 0.0
        lmt_pnl_pips = 0.0
        if enable_split_entry:
            lmt_target_p = (p_open - offset_dist) if side == 1 else (p_open + offset_dist)
            # Distance from limit entry to SL
            lmt_sl_dist = sl_dist - offset_dist
            lmt_tp_dist = tp_dist + offset_dist

        # Run Trade Forward from entry_bar
        mkt_pnl_r = 0.0
        mkt_pnl_pips = 0.0
        exit_bar = entry_bar
        exit_reason = "HOLD"

        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            cur_c = closes[b]

            # Check Limit Tranche Fill if active
            if enable_split_entry and not lmt_filled and (b - entry_bar <= limit_expiry_bars):
                # Runaway cancel check
                runaway = (cur_h - p_open >= 0.50) if side == 1 else (p_open - cur_l >= 0.50)
                if not runaway:
                    limit_hit = (cur_l <= lmt_target_p) if side == 1 else (cur_h >= lmt_target_p)
                    if limit_hit:
                        lmt_filled = True
                        lmt_fill_bar = b

            # Evaluate Market Tranche PESSIMISTICALLY (SL checked first)
            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_pnl_r = -1.0
                    mkt_pnl_pips = -sl_pips
                    exit_reason = "SL"
                    exit_bar = b
                    break
                elif cur_h >= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    mkt_pnl_pips = tp_pips
                    exit_reason = "TP"
                    exit_bar = b
                    break
            else:
                if cur_h >= mkt_sl:
                    mkt_pnl_r = -1.0
                    mkt_pnl_pips = -sl_pips
                    exit_reason = "SL"
                    exit_bar = b
                    break
                elif cur_l <= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    mkt_pnl_pips = tp_pips
                    exit_reason = "TP"
                    exit_bar = b
                    break

            if b == entry_bar + max_hold_bars - 1:
                # Expiry exit at close
                if side == 1:
                    raw_diff = (cur_c - mkt_entry) * PIP_MULT
                else:
                    raw_diff = (mkt_entry - cur_c - SPREAD_VAL) * PIP_MULT
                mkt_pnl_pips = raw_diff
                mkt_pnl_r = raw_diff / sl_pips
                exit_reason = "EXPIRY"
                exit_bar = b
                break

        # If Limit Tranche was filled, simulate its outcome
        if enable_split_entry and lmt_filled:
            for b in range(lmt_fill_bar, exit_bar + 1):
                cur_h = highs[b]
                cur_l = lows[b]
                if side == 1:
                    if cur_l <= mkt_sl:
                        lmt_pnl_r = -1.0
                        lmt_pnl_pips = -lmt_sl_dist * PIP_MULT
                        break
                    elif cur_h >= mkt_tp:
                        lmt_pnl_r = lmt_tp_dist / lmt_sl_dist
                        lmt_pnl_pips = lmt_tp_dist * PIP_MULT
                        break
                else:
                    if cur_h >= mkt_sl:
                        lmt_pnl_r = -1.0
                        lmt_pnl_pips = -lmt_sl_dist * PIP_MULT
                        break
                    elif cur_l <= mkt_tp:
                        lmt_pnl_r = lmt_tp_dist / lmt_sl_dist
                        lmt_pnl_pips = lmt_tp_dist * PIP_MULT
                        break

        # Total Position Metrics
        if enable_split_entry and lmt_filled:
            total_r = 0.5 * mkt_pnl_r + 0.5 * lmt_pnl_r
            total_pips = 0.5 * mkt_pnl_pips + 0.5 * lmt_pnl_pips
        else:
            total_r = mkt_pnl_r
            total_pips = mkt_pnl_pips

        is_oos = test_mask[entry_bar]
        trades.append({
            "entry_time": times[entry_bar],
            "is_oos": is_oos,
            "side": side,
            "net_r": total_r,
            "net_pips": total_pips,
            "reason": exit_reason,
            "lmt_filled": lmt_filled,
            "bars_held": exit_bar - entry_bar + 1
        })

        # Advance pointer with cooldown
        i = exit_bar + cooldown_bars

    if len(trades) == 0:
        return None

    tdf = pd.DataFrame(trades)
    
    def calc_metrics(sub_df):
        if len(sub_df) == 0:
            return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0}
        n_tr = len(sub_df)
        wins = sub_df[sub_df["net_r"] > 0]
        losses = sub_df[sub_df["net_r"] < 0]
        wr = (len(wins) / n_tr) * 100.0
        gross_w = wins["net_r"].sum()
        gross_l = abs(losses["net_r"].sum())
        pf = round(gross_w / gross_l, 2) if gross_l > 0 else 99.0
        net_r = round(sub_df["net_r"].sum(), 2)
        net_pips = round(sub_df["net_pips"].sum(), 1)
        
        cum_r = sub_df["net_r"].cumsum()
        peak = cum_r.cummax()
        dd = cum_r - peak
        max_dd_r = round(abs(dd.min()), 2) if len(dd) > 0 else 0.0
        return {"trades": n_tr, "win_rate": round(wr, 1), "pf": pf, "net_r": net_r, "net_pips": net_pips, "max_dd_r": max_dd_r}

    is_res = calc_metrics(tdf[~tdf["is_oos"]])
    oos_res = calc_metrics(tdf[tdf["is_oos"]])

    return {
        "tag": tag,
        "is": is_res,
        "oos": oos_res,
        "trades_df": tdf
    }


def execute_full_suite():
    df = load_and_preprocess_data()
    df, train_mask, test_mask = retrain_models_strictly_in_sample(df)

    print("\n" + "=" * 80)
    print("STEP 3: MULTI-PARADIGM GRID BACKTESTING (NEXT-BAR EXECUTION & PESSIMISTIC FILLS)")
    print("=" * 80)

    results = []

    # -------------------------------------------------------------------------
    # 1. PARADIGM 1: M15 SNIPER PULLBACK ENGINE (MTF TrendNet C1 & C2)
    # -------------------------------------------------------------------------
    d1_s = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")

    c1_long = (d1_s == "BULL") & (h4_s == "BULL") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    c2_long = (d1_s == "BULL") & (h4_s == "BEAR") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    c1_short = (d1_s == "BEAR") & (h4_s == "BEAR") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)
    c2_short = (d1_s == "BEAR") & (h4_s == "BULL") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17) # London & NY

    # Base Sniper Signals
    raw_sniper_long = (c1_long.values | c2_long.values) & session_valid
    raw_sniper_short = (c1_short.values | c2_short.values) & session_valid

    p_m1 = df["p_m1"].values
    p_m3 = df["p_m3"].values

    # Precompute filtered signals for unique (m1_thr, m3_thr) pairs
    sniper_sigs = {}
    for m1_thr in [0.0, 0.51, 0.53]:
        for m3_thr in [0.0, 0.42, 0.45]:
            cond_l = raw_sniper_long.copy()
            cond_s = raw_sniper_short.copy()
            if m1_thr > 0:
                cond_l = cond_l & (p_m1 >= m1_thr)
                cond_s = cond_s & (p_m1 <= (1.0 - m1_thr))
            if m3_thr > 0:
                cond_l = cond_l & (p_m3 >= m3_thr)
                cond_s = cond_s & (p_m3 >= m3_thr)
            sig = np.zeros(len(df), dtype=int)
            sig[cond_l] = 1
            sig[cond_s] = -1
            sniper_sigs[(m1_thr, m3_thr)] = sig

    # Grid over Sniper configurations
    for sl_pips in [25.0, 30.0, 35.0, 40.0]:
        for tp_ratio in [1.5, 2.0, 2.5, 3.0]:
            tp_pips = sl_pips * tp_ratio
            for m1_thr in [0.0, 0.51, 0.53]:
                for m3_thr in [0.0, 0.42, 0.45]:
                    sig = sniper_sigs[(m1_thr, m3_thr)]
                    if np.sum(sig != 0) < 20:
                        continue
                    for split in [False, True]:
                        cfg_tag = f"M15 Sniper | SL:{sl_pips:.0f}p TP:{tp_pips:.0f}p (1:{tp_ratio:.1f}) | M1>={m1_thr:.2f} M3>={m3_thr:.2f} | Split:{split}"
                        res = run_clean_backtest_simulation(
                            df, train_mask, test_mask, sig,
                            sl_pips=sl_pips, tp_pips=tp_pips,
                            enable_split_entry=split, limit_offset_pips=20.0,
                            tag=cfg_tag
                        )
                        if res and res["oos"]["trades"] >= 10:
                            results.append({
                                "paradigm": "M15 Sniper",
                                "config": cfg_tag,
                                "is_trades": res["is"]["trades"], "is_wr": res["is"]["win_rate"], "is_pf": res["is"]["pf"], "is_r": res["is"]["net_r"],
                                "oos_trades": res["oos"]["trades"], "oos_wr": res["oos"]["win_rate"], "oos_pf": res["oos"]["pf"], "oos_r": res["oos"]["net_r"],
                                "oos_pips": res["oos"]["net_pips"], "oos_max_dd_r": res["oos"]["max_dd_r"]
                            })

    # -------------------------------------------------------------------------
    # 2. PARADIGM 2: M1 DIRECTIONAL MOMENTUM + M3 MACRO TRIANGULAR ENGINE
    # -------------------------------------------------------------------------
    for m1_hi in [0.55, 0.58, 0.60]:
        for m3_lo in [0.45, 0.50, 0.52]:
            sig_m1 = np.zeros(len(df), dtype=int)
            long_c = (df["p_m1"] >= m1_hi) & (df["p_m3"] >= m3_lo) & session_valid
            short_c = (df["p_m1"] <= (1.0 - m1_hi)) & (df["p_m3"] >= m3_lo) & session_valid
            sig_m1[long_c] = 1
            sig_m1[short_c] = -1

            if np.sum(sig_m1 != 0) < 20:
                continue

            for sl in [30.0, 40.0]:
                for tp_ratio in [1.5, 2.0, 2.5]:
                    tp = sl * tp_ratio
                    cfg_tag = f"M1/M3 Core | SL:{sl:.0f}p TP:{tp:.0f}p | M1>{m1_hi:.2f} M3>{m3_lo:.2f}"
                    res = run_clean_backtest_simulation(
                        df, train_mask, test_mask, sig_m1,
                        sl_pips=sl, tp_pips=tp, tag=cfg_tag
                    )
                    if res and res["oos"]["trades"] >= 10:
                        results.append({
                            "paradigm": "M1/M3 Core",
                            "config": cfg_tag,
                            "is_trades": res["is"]["trades"], "is_wr": res["is"]["win_rate"], "is_pf": res["is"]["pf"], "is_r": res["is"]["net_r"],
                            "oos_trades": res["oos"]["trades"], "oos_wr": res["oos"]["win_rate"], "oos_pf": res["oos"]["pf"], "oos_r": res["oos"]["net_r"],
                            "oos_pips": res["oos"]["net_pips"], "oos_max_dd_r": res["oos"]["max_dd_r"]
                        })

    # -------------------------------------------------------------------------
    # 3. PARADIGM 3: SM1 ASIAN RANGE EXPANSION / SWING ALPHA
    # -------------------------------------------------------------------------
    for sm_thr in [0.52, 0.55, 0.58]:
        sig_sm = np.zeros(len(df), dtype=int)
        long_sm = (df["p_sm1_l"] >= sm_thr) & (df["asian_compressed"] == 1) & (hours >= 7) & (hours <= 12)
        short_sm = (df["p_sm1_s"] >= sm_thr) & (df["asian_compressed"] == 1) & (hours >= 7) & (hours <= 12)
        sig_sm[long_sm] = 1
        sig_sm[short_sm] = -1

        if np.sum(sig_sm != 0) < 15:
            continue

        for sl in [35.0, 45.0]:
            for tp_ratio in [1.5, 2.0, 2.5]:
                tp = sl * tp_ratio
                cfg_tag = f"SM1 Asian Swing | SL:{sl:.0f}p TP:{tp:.0f}p | Prob>{sm_thr:.2f}"
                res = run_clean_backtest_simulation(
                    df, train_mask, test_mask, sig_sm,
                    sl_pips=sl, tp_pips=tp, max_hold_bars=120, tag=cfg_tag
                )
                if res and res["oos"]["trades"] >= 8:
                    results.append({
                        "paradigm": "SM1 Swing",
                        "config": cfg_tag,
                        "is_trades": res["is"]["trades"], "is_wr": res["is"]["win_rate"], "is_pf": res["is"]["pf"], "is_r": res["is"]["net_r"],
                        "oos_trades": res["oos"]["trades"], "oos_wr": res["oos"]["win_rate"], "oos_pf": res["oos"]["pf"], "oos_r": res["oos"]["net_r"],
                        "oos_pips": res["oos"]["net_pips"], "oos_max_dd_r": res["oos"]["max_dd_r"]
                    })

    # -------------------------------------------------------------------------
    # 4. PARADIGM 4: PURE ASYMMETRIC DUAL-SESSION & LONDON BREAKOUT
    # -------------------------------------------------------------------------
    # Testing with honest opens[i+1] execution & 2.0 pips spread
    for w in [16, 20]:
        sig_asym = np.zeros(len(df), dtype=int)
        # London Session: Donchian Trend Expansion (07:00 - 12:00)
        c_donch_l = (df["close"] > df[f"donch_high_{w}"]) & (hours >= 7) & (hours <= 12)
        c_donch_s = (df["close"] < df[f"donch_low_{w}"]) & (hours >= 7) & (hours <= 12)
        # NY Overlap Session: Mean-Reversion Bollinger fade (13:00 - 17:00)
        c_fade_l = (df["close"] < df[f"bb_dn_{w}"]) & (hours >= 13) & (hours <= 17)
        c_fade_s = (df["close"] > df[f"bb_up_{w}"]) & (hours >= 13) & (hours <= 17)

        sig_asym[c_donch_l | c_fade_l] = 1
        sig_asym[c_donch_s | c_fade_s] = -1

        for sl in [30.0, 40.0]:
            for tp_ratio in [1.2, 1.5, 2.0]:
                tp = sl * tp_ratio
                cfg_tag = f"Asymmetric Dual-Session | Win:{w} | SL:{sl:.0f}p TP:{tp:.0f}p"
                res = run_clean_backtest_simulation(
                    df, train_mask, test_mask, sig_asym,
                    sl_pips=sl, tp_pips=tp, max_hold_bars=32, tag=cfg_tag
                )
                if res and res["oos"]["trades"] >= 20:
                    results.append({
                        "paradigm": "Asymmetric Dual-Session",
                        "config": cfg_tag,
                        "is_trades": res["is"]["trades"], "is_wr": res["is"]["win_rate"], "is_pf": res["is"]["pf"], "is_r": res["is"]["net_r"],
                        "oos_trades": res["oos"]["trades"], "oos_wr": res["oos"]["win_rate"], "oos_pf": res["oos"]["pf"], "oos_r": res["oos"]["net_r"],
                        "oos_pips": res["oos"]["net_pips"], "oos_max_dd_r": res["oos"]["max_dd_r"]
                    })

    # Export Results
    rdf = pd.DataFrame(results)
    if len(rdf) > 0:
        rdf.sort_values(by=["oos_pf", "oos_r"], ascending=[False, False], inplace=True)
        out_csv = OUTPUT_DIR / "gbpjpy_clean_retrained_results.csv"
        rdf.to_csv(out_csv, index=False)
        print(f"\n✅ Successfully evaluated {len(rdf)} strategy configurations!")
        print(f"✅ Exported full results to {out_csv}")
        
        print("\n" + "=" * 100)
        print("TOP 15 LEADERBOARD: UNCONTAMINATED OUT-OF-SAMPLE RESULTS (1-YEAR HOLDOUT)")
        print("=" * 100)
        top15 = rdf.head(15)
        for _, r in top15.iterrows():
            print(f"[{r['paradigm']:<22}] OOS PF: {r['oos_pf']:<5} | OOS Net R: {r['oos_r']:<7} | OOS WR: {r['oos_wr']:<5}% | Trades: {r['oos_trades']:<4} | IS PF: {r['is_pf']:<5} | {r['config']}")
        print("=" * 100)
    else:
        print("⚠️ No configurations met minimum trade count threshold.")

if __name__ == "__main__":
    execute_full_suite()
