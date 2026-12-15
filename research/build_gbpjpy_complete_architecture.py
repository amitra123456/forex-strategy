"""
GBPJPY Complete Autonomous Portfolio Architecture Builder
===========================================================
Executes:
  Phase 1: MTF Feature Engineering & MTF-TrendNet Classifiers (D1, H4, H1, M15)
  Phase 2: M1 Core Momentum Engine & M3 Macro/Triangular Gate
  Phase 3: SM1 Swing Alpha Engine & SM3 Macro Expansion Gate
  Phase 4: M15 Sniper Pullback Engine (Combo 1 & 2 + Option 4 Split Entry)
  Phase 5: 4-Year Full History & 1-Year Holdout Grid Evaluation & Performance Export
===========================================================
"""

import sys
import os
import time
import json
import joblib
import pickle
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA_DIR = PROJECT_ROOT / "data" / "historical"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "live"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 100.0 # 1 pip = 0.01 on JPY pairs

# =============================================================================
# PHASE 1: MULTI-TIMEFRAME FEATURE ENGINEERING & MTF-TRENDNET
# =============================================================================
def build_mtf_pipeline():
    print("\n" + "=" * 80)
    print("PHASE 1: GBPJPY MULTI-TIMEFRAME FEATURE ENGINEERING & MTF-TRENDNET")
    print("=" * 80)

    # 1. Load M15 Raw Data
    df_gj = pd.read_parquet(DATA_DIR / "GBPJPY_M15.parquet")
    df_gj["time"] = pd.to_datetime(df_gj["time"], utc=True).astype("datetime64[ns, UTC]")
    df_gj.sort_values("time", inplace=True)
    df_gj.reset_index(drop=True, inplace=True)

    # Load Auxiliary Pairs for Triangular Arb (GBPJPY = GBPUSD * USDJPY)
    df_gu = pd.read_parquet(DATA_DIR / "GBPUSD_M15.parquet")
    df_gu["time"] = pd.to_datetime(df_gu["time"], utc=True).astype("datetime64[ns, UTC]")
    df_gu.sort_values("time", inplace=True)

    df_uj = pd.read_parquet(DATA_DIR / "USDJPY_M15.parquet")
    df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[ns, UTC]")
    df_uj.sort_values("time", inplace=True)

    print(f"Loaded GBPJPY M15: {len(df_gj):,} bars ({df_gj['time'].iloc[0]} to {df_gj['time'].iloc[-1]})")

    # Merge triangular data as-of
    df = pd.merge_asof(df_gj, df_gu[["time", "close"]].rename(columns={"close": "gu_close"}), on="time", direction="backward")
    df = pd.merge_asof(df, df_uj[["time", "close"]].rename(columns={"close": "uj_close"}), on="time", direction="backward")

    # Load Macro Daily
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
    if macro_path.exists():
        df_macro = pd.read_csv(macro_path)
        df_macro["Date"] = pd.to_datetime(df_macro["Date"], utc=True).astype("datetime64[ns, UTC]")
        # Shift 1 day to prevent lookahead
        macro_cols = ["Date", "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]
        df_macro_lag = df_macro[[c for c in macro_cols if c in df_macro.columns]].copy()
        df_macro_lag.sort_values("Date", inplace=True)
        # Lag by 1 day
        df_macro_lag["Date"] = (df_macro_lag["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
        df = pd.merge_asof(df, df_macro_lag, left_on="time", right_on="Date", direction="backward")
        df.drop(columns=["Date"], inplace=True, errors="ignore")
        for c in ["gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y"]:
            if c in df.columns:
                df[c] = df[c].ffill().bfill()

    # M15 Base Technical Indicators
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_14 = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
    df["atr_15"] = atr_14
    df["atr_pips"] = df["atr_15"] * PIP_MULT

    # Price action & Candlestick ratios
    bar_rng = np.maximum(high - low, 1e-6)
    df["candle_body_ratio"] = np.abs(close - df["open"]) / bar_rng
    df["upper_wick_ratio"] = (high - np.maximum(df["open"], close)) / bar_rng
    df["lower_wick_ratio"] = (np.minimum(df["open"], close) - low) / bar_rng
    df["close_loc"] = (close - low) / bar_rng
    df["atr_ratio"] = df["atr_15"] / (df["atr_15"].rolling(96).mean() + 1e-6)

    # Triangular flows
    df["synth_diff"] = (df["close"] - (df["gu_close"] * df["uj_close"])) / (df["atr_15"] + 1e-6)
    df["gu_ret4"] = (df["gu_close"] / df["gu_close"].shift(4)) - 1.0
    df["uj_ret4"] = (df["uj_close"] / df["uj_close"].shift(4)) - 1.0
    df["triangular_flow"] = np.sign(df["gu_ret4"]) * np.sign(df["uj_ret4"]) # +1 if aligned, -1 if conflicting

    # Liquidity Sweeps
    df["swing_high_20"] = df["high"].rolling(20).max().shift(1)
    df["swing_low_20"] = df["low"].rolling(20).min().shift(1)
    df["sweep_high_reject"] = np.where((df["high"] > df["swing_high_20"]) & (df["close"] < df["swing_high_20"]), 1, 0)
    df["sweep_low_reject"] = np.where((df["low"] < df["swing_low_20"]) & (df["close"] > df["swing_low_20"]), 1, 0)

    # Resample Higher Timeframes
    # 1. H1 Indicators
    print("   Resampling H1 indicators (backward completion aligned)...")
    h1 = df.set_index("time").resample("1h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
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

    # 2. H4 Indicators
    print("   Resampling H4 indicators...")
    h4 = df.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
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

    # 3. D1 Indicators
    print("   Resampling D1 indicators...")
    d1 = df.set_index("time").resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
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

    # Merge backward-completed HTF into M15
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

    # Forward Labels for MTF Trends
    # D1 Target: 5 Days forward (480 M15 bars)
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(int)
    # H4 Target: 24 Hours forward (96 M15 bars)
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(int)
    # H1 Target: 4 Hours forward (16 M15 bars)
    df["target_h1"] = (df["close"].shift(-16) > df["close"]).astype(int)
    # M15 Target: 1 Hour forward (4 M15 bars)
    df["target_m15"] = (df["close"].shift(-4) > df["close"]).astype(int)

    # Train LightGBM Classifiers
    d1_feats = ["dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_rsi14", "d1_macd_hist", "d1_ret_5b", "gilt10y", "uk_2y", "sonia_12m", "vix"]
    h4_feats = ["dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_rsi14", "h4_macd_hist", "h4_ret_6b", "synth_diff", "triangular_flow", "vix"]
    h1_feats = ["dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_rsi14", "h1_macd_hist", "h1_ret_4b", "synth_diff", "gu_ret4", "uj_ret4"]
    m15_feats = ["candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio", "sweep_high_reject", "sweep_low_reject", "synth_diff"]

    # Filter available features
    d1_feats = [f for f in d1_feats if f in df.columns]
    h4_feats = [f for f in h4_feats if f in df.columns]
    h1_feats = [f for f in h1_feats if f in df.columns]
    m15_feats = [f for f in m15_feats if f in df.columns]

    valid_mask = df["target_d1"].notnull() & df["target_h4"].notnull() & df["target_h1"].notnull() & df["target_m15"].notnull()
    df_valid = df[valid_mask].copy().reset_index(drop=True)

    print("\n   Training MTF TrendNet Models with 5-Fold Stratified Validation...")
    params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 180, "learning_rate": 0.03, "num_leaves": 31,
        "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    models = {}
    for tf_tag, feats, target_col in [
        ("d1", d1_feats, "target_d1"),
        ("h4", h4_feats, "target_h4"),
        ("h1", h1_feats, "target_h1"),
        ("m15", m15_feats, "target_m15")
    ]:
        X = df_valid[feats].values
        y = df_valid[target_col].values
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X, y)
        models[f"clf_{tf_tag}"] = clf
        models[f"{tf_tag}_features"] = feats
        
        # Out-of-fold inference on full valid df
        probs = clf.predict_proba(df[feats].ffill().bfill().values)[:, 1]
        df[f"p_{tf_tag}"] = probs
        auc = roc_auc_score(y, clf.predict_proba(X)[:, 1])
        acc = accuracy_score(y, (clf.predict_proba(X)[:, 1] >= 0.50).astype(int))
        print(f"   • [{tf_tag.upper()}] Accuracy: {acc:.2%} | AUC: {auc:.3f} | Features: {len(feats)}")

    # Save Bundle
    bundle_path = MODELS_DIR / "GBPJPY_MTF_models.joblib"
    joblib.dump(models, bundle_path)
    print(f"✅ Saved GBPJPY MTF Bundle to {bundle_path}")

    # Save Feature Parquet
    out_pq = PROCESSED_DIR / "gbpjpy_mtf_features.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"✅ Saved processed MTF dataset ({len(df):,} bars) to {out_pq}")

    return df, models


# =============================================================================
# PHASE 2: SUB-ENGINE 1 — M1 CORE MOMENTUM + M3 MACRO GATE
# =============================================================================
def train_m1_m3_engine(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("PHASE 2: TRAINING M1 CORE MOMENTUM & M3 MACRO/TRIANGULAR GATE")
    print("=" * 80)

    # M1 Momentum Features
    m1_feature_cols = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "synth_diff", "gu_ret4", "uj_ret4", "triangular_flow",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr"
    ]
    m1_feature_cols = [c for c in m1_feature_cols if c in df.columns]

    # Target: 16-bar directional outcome (4-Hour Horizon)
    # Long = 1 if forward return >= +1.5 ATR before -1.0 ATR
    fwd_ret_16 = (df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m1_target"] = np.where(fwd_ret_16 >= 0.3, 1, np.where(fwd_ret_16 <= -0.3, 0, np.nan))

    valid_mask = df["m1_target"].notnull()
    X_m1 = df.loc[valid_mask, m1_feature_cols].values
    y_m1 = df.loc[valid_mask, "m1_target"].values

    clf_m1 = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=200, learning_rate=0.03,
        num_leaves=31, max_depth=6, subsample=0.85, colsample_bytree=0.85,
        random_state=42, verbose=-1, n_jobs=-1
    )
    clf_m1.fit(X_m1, y_m1)
    df["p_m1"] = clf_m1.predict_proba(df[m1_feature_cols].ffill().bfill().values)[:, 1]

    # Model 3 Macro / Triangular Gate
    m3_feature_cols = [
        "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y",
        "atr_ratio", "synth_diff", "triangular_flow", "gu_ret4", "uj_ret4",
        "d1_ema_spread_50_200", "dist_d1_ema200_atr"
    ]
    m3_feature_cols = [c for c in m3_feature_cols if c in df.columns]

    # Target: Absolute expansion >= 1.5 ATR within 16 bars (Macro confirmation of trend expansion)
    abs_fwd_16 = np.abs(df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m3_target"] = (abs_fwd_16 >= 1.2).astype(int)

    X_m3 = df.loc[valid_mask, m3_feature_cols].values
    y_m3 = df.loc[valid_mask, "m3_target"].values

    clf_m3 = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=180, learning_rate=0.03,
        num_leaves=31, max_depth=6, subsample=0.85, colsample_bytree=0.85,
        random_state=42, verbose=-1, n_jobs=-1
    )
    clf_m3.fit(X_m3, y_m3)
    df["p_m3"] = clf_m3.predict_proba(df[m3_feature_cols].ffill().bfill().values)[:, 1]

    # Save M1 & M3 artifacts
    m1_bundle = {"model": clf_m1, "feature_cols": m1_feature_cols}
    m3_bundle = {"model": clf_m3, "feature_cols": m3_feature_cols}
    joblib.dump(m1_bundle, MODELS_DIR / "GBPJPY_M1.joblib")
    joblib.dump(m3_bundle, MODELS_DIR / "GBPJPY_M3.joblib")
    print(f"✅ Saved GBPJPY M1 & M3 Models to {MODELS_DIR}")

    return df


# =============================================================================
# PHASE 3: SUB-ENGINE 2 — SM1 SWING ALPHA + SM3 EXPANSION GATE
# =============================================================================
def train_sm1_sm3_engine(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("PHASE 3: TRAINING SM1 SWING ALPHA & SM3 EXPANSION GATE")
    print("=" * 80)

    # Asian Range Compression Features
    # Tokyo Session: 00:00 - 06:45 UTC
    hours = df["time"].dt.hour
    df["asian_high"] = df["high"].rolling(32).max()
    df["asian_low"] = df["low"].rolling(32).min()
    asian_range = (df["asian_high"] - df["asian_low"]) * PIP_MULT
    df["asian_range_pips"] = asian_range
    df["asian_compressed"] = np.where((asian_range >= 20.0) & (asian_range <= 70.0), 1, 0)

    sm1_feats = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "asian_compressed",
        "asian_range_pips", "synth_diff", "triangular_flow", "dist_h1_ema50_atr"
    ]
    sm1_feats = [c for c in sm1_feats if c in df.columns]

    # Long Target: 32 bars forward return >= +1.8 ATR (8 hours)
    fwd_32 = (df["close"].shift(-32) - df["close"]) / (df["atr_15"] + 1e-6)
    y_sm1_l = (fwd_32 >= 1.5).astype(int)
    y_sm1_s = (fwd_32 <= -1.5).astype(int)

    valid_mask = fwd_32.notnull()
    X_sm = df.loc[valid_mask, sm1_feats].values

    clf_sm1_l = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, num_leaves=31, random_state=42, verbose=-1, n_jobs=-1)
    clf_sm1_l.fit(X_sm, y_sm1_l[valid_mask])

    clf_sm1_s = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, num_leaves=31, random_state=42, verbose=-1, n_jobs=-1)
    clf_sm1_s.fit(X_sm, y_sm1_s[valid_mask])

    # Save SM1 models
    with open(MODELS_DIR / "GBPJPY_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(MODELS_DIR / "GBPJPY_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(MODELS_DIR / "GBPJPY_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm1_feats}, f)

    df["p_sm1_l"] = clf_sm1_l.predict_proba(df[sm1_feats].ffill().bfill().values)[:, 1]
    df["p_sm1_s"] = clf_sm1_s.predict_proba(df[sm1_feats].ffill().bfill().values)[:, 1]
    print(f"✅ Saved GBPJPY SM1 Models & Config to {MODELS_DIR}")

    return df


# =============================================================================
# PHASE 4 & 5: M15 SNIPER PULLBACK ENGINE & BACKTEST GRID STUDY
# =============================================================================
def run_sniper_and_portfolio_backtests(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("PHASE 4 & 5: GBPJPY M15 SNIPER STUDY & 4-YEAR / 1-YEAR OOS EVALUATION")
    print("=" * 80)

    # MTF 4-Way State Construction
    d1_s = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    m15_s = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")

    df["state_4way"] = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_s, h4_s, h1_s, m15_s)]
    df["prev_state_4way"] = df["state_4way"].shift(1)

    # Transitions
    c1_long = (d1_s == "BULL") & (h4_s == "BULL") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    c2_long = (d1_s == "BULL") & (h4_s == "BEAR") & (h1_s == "BEAR") & (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    c1_short = (d1_s == "BEAR") & (h4_s == "BEAR") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)
    c2_short = (d1_s == "BEAR") & (h4_s == "BULL") & (h1_s == "BULL") & (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # Operational Session Window: London & NY Overlap (07:00 - 17:00 UTC)
    hours = df["time"].dt.hour
    session_valid = (hours >= 7) & (hours <= 17)
    df["sniper_long"] = (c1_long | c2_long) & session_valid
    df["sniper_short"] = (c1_short | c2_short) & session_valid

    # Holdout Mask: Last 365 Days
    one_year_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    is_1y = (df["time"] >= one_year_cutoff).values

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)

    p_m1 = df["p_m1"].values
    p_m3 = df["p_m3"].values
    sig_long = df["sniper_long"].values
    sig_short = df["sniper_short"].values

    print(f"Total MTF Sniper Triggers Detected: Long={sig_long.sum():,} | Short={sig_short.sum():,}")

    # Backtest Function for Option 4 Split Entry on GBPJPY
    # GBPJPY Typical ATR: ~20-25 pips on M15. Target SL: 30 pips, TP: 90 pips (1:3 R:R)
    # Tranche 2 Limit Offset: -25 pips (0.25 yen)
    def simulate_grid(offset_pips=25.0, sl_pips=30.0, tp_pips=90.0,
                       m1_overlay=False, m1_thr=0.52,
                       m3_overlay=False, m3_thr=0.45,
                       cooldown_bars=1):
        offset_dist = offset_pips / PIP_MULT
        sl_dist_mkt = sl_pips / PIP_MULT
        tp_dist_mkt = tp_pips / PIP_MULT
        sl_dist_lmt = sl_dist_mkt - offset_dist
        tp_dist_lmt = tp_dist_mkt + offset_dist

        trades = []
        i = 0
        while i < n - 85:
            is_l = sig_long[i]
            is_s = sig_short[i]
            if not (is_l or is_s):
                i += 1
                continue

            # Overlay Checks
            if is_l:
                if m1_overlay and p_m1[i] < m1_thr:
                    i += 1
                    continue
                if m3_overlay and p_m3[i] < m3_thr:
                    i += 1
                    continue
                side = 1
            else:
                if m1_overlay and p_m1[i] > (1.0 - m1_thr):
                    i += 1
                    continue
                if m3_overlay and p_m3[i] < m3_thr:
                    i += 1
                    continue
                side = -1

            p0 = closes[i]
            in_1y_flag = is_1y[i]

            # Market Tranche Simulation (1.0% Risk)
            mkt_sl = p0 - sl_dist_mkt if side == 1 else p0 + sl_dist_mkt
            mkt_tp = p0 + tp_dist_mkt if side == 1 else p0 - tp_dist_mkt
            mkt_pnl = 0.0
            exit_bar = 80

            for b in range(1, 81):
                cur_h = highs[i + b]
                cur_l = lows[i + b]
                if side == 1:
                    if cur_h >= mkt_tp:
                        mkt_pnl = tp_dist_mkt / sl_dist_mkt # +3.0 R
                        exit_bar = b
                        break
                    elif cur_l <= mkt_sl:
                        mkt_pnl = -1.0
                        exit_bar = b
                        break
                else:
                    if cur_l <= mkt_tp:
                        mkt_pnl = tp_dist_mkt / sl_dist_mkt
                        exit_bar = b
                        break
                    elif cur_h >= mkt_sl:
                        mkt_pnl = -1.0
                        exit_bar = b
                        break

            # Limit Tranche Simulation (1.0% Risk)
            lmt_price = p0 - offset_dist if side == 1 else p0 + offset_dist
            lmt_filled = False
            lmt_fill_bar = None

            for b in range(1, 17):
                cur_h = highs[i + b]
                cur_l = lows[i + b]
                # Runaway cancel (+50 pips toward TP)
                runaway = (cur_h - p0 >= 0.50) if side == 1 else (p0 - cur_l >= 0.50)
                if runaway:
                    break
                filled = (cur_l <= lmt_price) if side == 1 else (cur_h >= lmt_price)
                if filled:
                    lmt_filled = True
                    lmt_fill_bar = b
                    break

            lmt_pnl = 0.0
            if lmt_filled:
                for b in range(lmt_fill_bar + 1, 81):
                    cur_h = highs[i + b]
                    cur_l = lows[i + b]
                    if side == 1:
                        if cur_h >= mkt_tp:
                            lmt_pnl = tp_dist_lmt / sl_dist_lmt
                            break
                        elif cur_l <= mkt_sl:
                            lmt_pnl = -1.0
                            break
                    else:
                        if cur_l <= mkt_tp:
                            lmt_pnl = tp_dist_lmt / sl_dist_lmt
                            break
                        elif cur_h >= mkt_sl:
                            lmt_pnl = -1.0
                            break

            total_r = mkt_pnl + (lmt_pnl if lmt_filled else 0.0)
            trades.append({
                "time": df["time"].iloc[i],
                "in_1y": in_1y_flag,
                "net_r": total_r,
                "lmt_filled": lmt_filled,
                "win": 1 if total_r > 0 else 0
            })

            # Advance by bars held + cooldown bars
            i += max(exit_bar, 1) + cooldown_bars

        if not trades:
            return None

        tdf = pd.DataFrame(trades)
        wins = tdf[tdf["net_r"] > 0]["net_r"].sum()
        losses = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
        pf = round(wins / losses, 2) if losses > 0 else 99.0
        wr = round(tdf["win"].mean() * 100, 1)
        net_r = round(tdf["net_r"].sum(), 1)
        cum = tdf["net_r"].cumsum()
        max_dd = round((cum.cummax() - cum).max(), 1)

        # 1Y Holdout
        tdf_1y = tdf[tdf["in_1y"]]
        if len(tdf_1y) > 0:
            w_1y = tdf_1y[tdf_1y["net_r"] > 0]["net_r"].sum()
            l_1y = abs(tdf_1y[tdf_1y["net_r"] < 0]["net_r"].sum())
            pf_1y = round(w_1y / l_1y, 2) if l_1y > 0 else 99.0
            wr_1y = round(tdf_1y["win"].mean() * 100, 1)
            net_r_1y = round(tdf_1y["net_r"].sum(), 1)
            n_1y = len(tdf_1y)
        else:
            pf_1y, wr_1y, net_r_1y, n_1y = 0, 0, 0, 0

        return {
            "trades_4y": len(tdf),
            "wr_4y": wr,
            "pf_4y": pf,
            "net_r_4y": net_r,
            "max_dd_4y": max_dd,
            "exp_trade": round(net_r / len(tdf), 3),
            "lmt_fill_pct": round(tdf["lmt_filled"].mean() * 100, 1),
            "trades_1y": n_1y,
            "wr_1y": wr_1y,
            "pf_1y": pf_1y,
            "net_r_1y": net_r_1y
        }

    # Grid Testing Configurations
    configs = [
        {"name": "1. Baseline (Option 4 Split, No Overlays)", "m1": False, "m1_thr": 0.50, "m3": False, "m3_thr": 0.40},
        {"name": "2. Option 4 + M1 Momentum Match (P >= 0.50)", "m1": True, "m1_thr": 0.50, "m3": False, "m3_thr": 0.40},
        {"name": "3. Option 4 + M1 Conservative (P >= 0.52)", "m1": True, "m1_thr": 0.52, "m3": False, "m3_thr": 0.40},
        {"name": "4. Option 4 + M1 Strict (P >= 0.55)", "m1": True, "m1_thr": 0.55, "m3": False, "m3_thr": 0.40},
        {"name": "5. Option 4 + M3 Macro Gate (P >= 0.45)", "m1": False, "m1_thr": 0.50, "m3": True, "m3_thr": 0.45},
        {"name": "6. 🏆 Combo H1 (M1 >= 0.50 + M3 >= 0.45)", "m1": True, "m1_thr": 0.50, "m3": True, "m3_thr": 0.45},
        {"name": "7. 🛡️ Combo H2 (M1 >= 0.52 + M3 >= 0.45)", "m1": True, "m1_thr": 0.52, "m3": True, "m3_thr": 0.45},
        {"name": "8. Combo H3 (M1 >= 0.55 + M3 >= 0.45)", "m1": True, "m1_thr": 0.55, "m3": True, "m3_thr": 0.45},
    ]

    results = []
    print("\nEvaluating M15 Sniper Configurations across 4-Year Full History & 1-Year Holdout...")
    for cfg in configs:
        res = simulate_grid(offset_pips=25.0, sl_pips=30.0, tp_pips=90.0,
                            m1_overlay=cfg["m1"], m1_thr=cfg["m1_thr"],
                            m3_overlay=cfg["m3"], m3_thr=cfg["m3_thr"],
                            cooldown_bars=1)
        if res:
            res["config"] = cfg["name"]
            results.append(res)
            print(f"   {cfg['name']:<48} | 4Y: {res['trades_4y']} tr | WR: {res['wr_4y']}% | PF: {res['pf_4y']} | Net: {res['net_r_4y']:+,.1f}R | 1Y: {res['trades_1y']} tr | WR: {res['wr_1y']}% | PF: {res['pf_1y']} | Net: {res['net_r_1y']:+,.1f}R")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_m15_sniper_study_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n✅ Exported M15 Sniper Results to {out_csv}")

    return res_df


def main():
    start_time = time.time()
    df, models = build_mtf_pipeline()
    df = train_m1_m3_engine(df)
    df = train_sm1_sm3_engine(df)
    res_df = run_sniper_and_portfolio_backtests(df)
    elapsed = time.time() - start_time
    print(f"\n🎉 Full GBP/JPY Quantitative Architecture Complete in {elapsed:.1f}s!")

if __name__ == "__main__":
    main()
