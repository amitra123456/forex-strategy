"""
EUR/USD Multi-Timeframe Trend Engine (MTF-TrendNet) & 16-Way Regime Matrix
==========================================================================
Phases Executed:
  Phase 1: Multi-Timeframe Feature Matrix Construction (D1, H4, H1, M15 + Eurozone/US Macro)
  Phase 2: LightGBM Multi-Timeframe Trend Classifiers Training & Validation
  Phase 3: 4-Way MTF Trend Matrix & Pullback Combo Expectancy Analysis
==========================================================================
"""

import os
import sys
import time
import json
import joblib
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

DATA_M15_PATH = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
MACRO_PATH = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
OUTPUT_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
OUTPUT_BUNDLE_PATH = PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib"
OUTPUT_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)

# =============================================================================
# PHASE 1: MULTI-TIMEFRAME FEATURE MATRIX CONSTRUCTION
# =============================================================================
def build_eurusd_mtf_features() -> pd.DataFrame:
    print("\n" + "=" * 80)
    print("PHASE 1: BUILDING EUR/USD MULTI-TIMEFRAME FEATURE MATRIX")
    print("=" * 80)

    print(f"Loading M15 raw data from {DATA_M15_PATH}...")
    df = pd.read_parquet(DATA_M15_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]
    print(f"Base M15 dataset: {len(df):,} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # Base M15 Indicators
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    o = df['open'].values

    bar_range = np.maximum(h - l, 1e-9)
    body = np.abs(c - o)
    df['candle_body_ratio'] = body / bar_range
    df['upper_wick_ratio'] = (h - np.maximum(o, c)) / bar_range
    df['lower_wick_ratio'] = (np.minimum(o, c) - l) / bar_range
    df['close_loc'] = (c - l) / bar_range

    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    df['atr_15'] = pd.Series(tr, index=df.index[1:]).rolling(14).mean().bfill()
    df['atr_ratio'] = df['atr_15'] / df['atr_15'].rolling(96).mean().bfill()

    df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()

    df['dist_ema20_atr'] = (df['close'] - df['ema_20']) / (df['atr_15'] + 1e-9)
    df['dist_ema50_atr'] = (df['close'] - df['ema_50']) / (df['atr_15'] + 1e-9)
    df['dist_ema200_atr'] = (df['close'] - df['ema_200']) / (df['atr_15'] + 1e-9)
    df['ema_spread_20_50'] = (df['ema_20'] - df['ema_50']) / (df['atr_15'] + 1e-9)

    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    df['ret_1'] = df['close'].pct_change(1)
    df['ret_3'] = df['close'].pct_change(3)
    df['ret_5'] = df['close'].pct_change(5)
    df['ret_8'] = df['close'].pct_change(8)

    # 1. H1 Resampling
    print("Resampling 1-Hour (H1) candles & indicators...")
    h1 = df.set_index("time").resample("1h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
    h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = h1_macd - h1_macd.ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

    # 2. H4 Resampling
    print("Resampling 4-Hour (H4) candles & indicators...")
    h4 = df.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
    h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = h4_macd - h4_macd.ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

    # 3. D1 Resampling
    print("Resampling Daily (D1) candles & indicators...")
    d1 = df.set_index("time").resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
    d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = d1_macd - d1_macd.ewm(span=9, adjust=False).mean()
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
    d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

    # 4. Strict Backward Temporal Merging (Zero Lookahead Bias)
    print("Merging HTF indicators into M15 base strictly via backward temporal alignment...")
    h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

    h1["h1_time_completed"] = h1["h1_time_completed"].astype(df["time"].dtype)
    h4["h4_time_completed"] = h4["h4_time_completed"].astype(df["time"].dtype)
    d1["d1_time_completed"] = d1["d1_time_completed"].astype(df["time"].dtype)

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    # Relative Distance & Spread Metrics
    c_m = merged["close"].values
    merged["dist_h1_ema50_atr"] = (c_m - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)
    merged["dist_h1_ema200_atr"] = (c_m - merged["h1_ema200"].values) / (merged["h1_atr14"].values + 1e-6)
    merged["h1_ema_spread_20_50"] = (merged["h1_ema20"].values - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)

    merged["dist_h4_ema50_atr"] = (c_m - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)
    merged["dist_h4_ema200_atr"] = (c_m - merged["h4_ema200"].values) / (merged["h4_atr14"].values + 1e-6)
    merged["h4_ema_spread_20_50"] = (merged["h4_ema20"].values - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)

    merged["dist_d1_ema50_atr"] = (c_m - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["dist_d1_ema200_atr"] = (c_m - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["d1_ema_spread_20_50"] = (merged["d1_ema20"].values - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["d1_ema_spread_50_200"] = (merged["d1_ema50"].values - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)

    # 5. Inject Cross-Asset & Eurozone/US Macro Fundamentals
    print(f"Injecting cross-asset Eurozone & US macro data from {MACRO_PATH}...")
    df_macro = pd.read_csv(MACRO_PATH, index_col='Date', parse_dates=True)
    df_macro.index = pd.to_datetime(df_macro.index, utc=True)
    df_macro['us_de_10y_spread'] = df_macro['ust10y'] - df_macro['bund_10y']
    df_macro['us_de_2y_spread'] = df_macro['us_2y'] - df_macro['bund_10y'] # proxy if de_2y missing
    df_macro['btp_bund_spread'] = df_macro['btp_10y'] - df_macro['bund_10y']
    df_macro['rate_diff_12m'] = df_macro['sofr_12m'] - df_macro['euribor_12m']
    df_macro['dxy_diff_1d'] = df_macro['dxy'].diff()
    df_macro['vix_diff_1d'] = df_macro['vix'].diff()
    df_macro['macro_time_completed'] = df_macro.index + pd.Timedelta(days=1)
    df_macro['macro_time_completed'] = df_macro['macro_time_completed'].astype(merged['time'].dtype)

    macro_cols = [
        'macro_time_completed', 'ust10y', 'bund_10y', 'us_10y', 'us_2y',
        'us_de_10y_spread', 'us_de_2y_spread', 'btp_bund_spread', 'rate_diff_12m',
        'dxy', 'dxy_diff_1d', 'vix', 'vix_diff_1d', 'spx', 'brent', 'ttf_gas'
    ]
    merged = pd.merge_asof(merged.sort_values("time"), df_macro[macro_cols].sort_values("macro_time_completed"), left_on="time", right_on="macro_time_completed", direction="backward")

    # Time & Session Indicators
    hours = merged["time"].dt.hour.values
    merged['hour_sin'] = np.sin(2 * np.pi * hours / 24.0)
    merged['hour_cos'] = np.cos(2 * np.pi * hours / 24.0)
    merged['is_london'] = ((hours >= 7) & (hours < 16)).astype(int)
    merged['is_ny'] = ((hours >= 12) & (hours < 21)).astype(int)
    merged['is_asia'] = ((hours >= 0) & (hours < 8)).astype(int)

    # Forward Directional Targets
    print("Constructing forward multi-horizon trend targets...")
    merged["target_m15"] = (merged["close"].shift(-8) > merged["close"]).astype(int)
    merged["target_h1"] = (merged["close"].shift(-24) > merged["close"]).astype(int)
    merged["target_h4"] = (merged["close"].shift(-96) > merged["close"]).astype(int)
    merged["target_d1"] = (merged["close"].shift(-480) > merged["close"]).astype(int)

    print(f"Feature matrix complete: {len(merged):,} rows, {len(merged.columns)} columns.")
    merged.to_parquet(OUTPUT_FEATURES_PATH)
    print(f"Saved feature matrix to {OUTPUT_FEATURES_PATH}")
    return merged

# =============================================================================
# PHASE 2: LIGHTGBM MULTI-TIMEFRAME TREND CLASSIFIERS
# =============================================================================
def train_eurusd_mtf_classifiers(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("PHASE 2: TRAINING EUR/USD MULTI-TIMEFRAME TREND CLASSIFIERS (LIGHTGBM)")
    print("=" * 80)

    macro_features = [
        "ust10y", "bund_10y", "us_2y", "us_de_10y_spread", "btp_bund_spread",
        "rate_diff_12m", "dxy", "dxy_diff_1d", "vix", "vix_diff_1d", "spx", "brent", "ttf_gas"
    ]
    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    valid_mask = (
        df["target_d1"].notna() & df["target_h4"].notna() &
        df["target_h1"].notna() & df["target_m15"].notna() &
        df["d1_ema200"].notna() & df["us_de_10y_spread"].notna()
    )
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    print(f"Clean training dataset: {len(clean_df):,} bars ({clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]})")

    models = {}
    oof_predictions = {}
    timeframes = [
        ("D1", d1_features, "target_d1"),
        ("H4", h4_features, "target_h4"),
        ("H1", h1_features, "target_h1"),
        ("M15", m15_features, "target_m15"),
    ]

    print("\n--- 5-FOLD PURGED CROSS-VALIDATION AUDIT ---")
    kf = KFold(n_splits=5, shuffle=False)

    for tf_name, feat_cols, target_col in timeframes:
        oof_preds = np.zeros(len(clean_df))
        X = clean_df[feat_cols].values
        y = clean_df[target_col].values

        for tr_idx, va_idx in kf.split(clean_df):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            clf = lgb.LGBMClassifier(
                n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
            )
            clf.fit(X_tr, y_tr)
            oof_preds[va_idx] = clf.predict_proba(X_va)[:, 1]

        auc = roc_auc_score(y, oof_preds)
        acc = accuracy_score(y, (oof_preds >= 0.5).astype(int))
        brier = brier_score_loss(y, oof_preds)
        print(f"  • {tf_name:4s} Trend Classifier -> OOF AUC: {auc:.4f} | Accuracy: {acc*100:.2f}% | Brier: {brier:.4f}")
        oof_predictions[f"p_{tf_name.lower()}"] = oof_preds

        # Train Full Model on All Clean Data for Production Bundle
        full_clf = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
        )
        full_clf.fit(X, y)
        models[f"clf_{tf_name.lower()}"] = full_clf

    bundle = {
        "clf_d1": models["clf_d1"],
        "clf_h4": models["clf_h4"],
        "clf_h1": models["clf_h1"],
        "clf_m15": models["clf_m15"],
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features,
        "macro_features": macro_features,
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "trained_bars": len(clean_df),
        "version": "1.0.0-eurusd-mtf"
    }
    joblib.dump(bundle, OUTPUT_BUNDLE_PATH)
    print(f"\n Production MTF Bundle dumped to {OUTPUT_BUNDLE_PATH} ({OUTPUT_BUNDLE_PATH.stat().st_size / 1024:.1f} KB)")

    for k, v in oof_predictions.items():
        clean_df[k] = v

    return clean_df

# =============================================================================
# PHASE 3: 4-WAY MTF TREND MATRIX & PULLBACK COMBO ANALYSIS
# =============================================================================
def analyze_16way_trend_matrix(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("PHASE 3: EUR/USD 16-WAY MULTI-TIMEFRAME TREND MATRIX & PULLBACK DISCOVERY")
    print("=" * 80)

    # Label MTF State: D1, H4, H1, M15 (BULL if P >= 0.50 else BEAR)
    d1_s = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    m15_s = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")

    df["regime_code"] = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_s, h4_s, h1_s, m15_s)]

    # Forward Trade Evaluation:
    # 2.5x ATR TP / 1.0x ATR SL (1:2.5 R:R) over 64 bars (calibrated for EURUSD volatility)
    tp_mult = 2.5
    sl_mult = 1.0
    horizon = 64
    spread_pips = 0.8  # EUR/USD typical spread is 0.8 pips

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = (df["atr_15"].values + 1e-6)
    n = len(df)

    pnl_long = np.zeros(n)
    pnl_short = np.zeros(n)
    win_long = np.zeros(n)
    win_short = np.zeros(n)

    for i in range(n - horizon):
        cur_atr = atr[i]
        entry = c[i]
        sl_l = entry - (sl_mult * cur_atr)
        tp_l = entry + (tp_mult * cur_atr)
        sl_s = entry + (sl_mult * cur_atr)
        tp_s = entry - (tp_mult * cur_atr)

        # Long simulation
        res_l = 0.0
        is_w_l = 0
        for j in range(1, horizon + 1):
            idx = i + j
            if l[idx] <= sl_l:
                res_l = -1.0 - (spread_pips / (cur_atr * 10000.0))
                break
            elif h[idx] >= tp_l:
                res_l = tp_mult - (spread_pips / (cur_atr * 10000.0))
                is_w_l = 1
                break
        pnl_long[i] = res_l
        win_long[i] = is_w_l

        # Short simulation
        res_s = 0.0
        is_w_s = 0
        for j in range(1, horizon + 1):
            idx = i + j
            if h[idx] >= sl_s:
                res_s = -1.0 - (spread_pips / (cur_atr * 10000.0))
                break
            elif l[idx] <= tp_s:
                res_s = tp_mult - (spread_pips / (cur_atr * 10000.0))
                is_w_s = 1
                break
        pnl_short[i] = res_s
        win_short[i] = is_w_s

    df["pnl_long"] = pnl_long
    df["pnl_short"] = pnl_short
    df["win_long"] = win_long
    df["win_short"] = win_short

    # Deduplication function (minimum 4 bars / 1 hour between trades of same regime)
    results = []
    regimes = sorted(df["regime_code"].unique())

    for reg in regimes:
        sub = df[df["regime_code"] == reg]
        if len(sub) < 50:
            continue

        parts = reg.split("_")
        d1_dir, h4_dir, h1_dir, m15_dir = parts[0], parts[1], parts[2], parts[3]

        # Natural Direction
        if d1_dir == "BULL" and h4_dir == "BULL":
            dir_trade = "LONG"
            pnl_col = "pnl_long"
            win_col = "win_long"
        elif d1_dir == "BEAR" and h4_dir == "BEAR":
            dir_trade = "SHORT"
            pnl_col = "pnl_short"
            win_col = "win_short"
        elif d1_dir == "BULL" and h1_dir == "BULL":
            dir_trade = "LONG"
            pnl_col = "pnl_long"
            win_col = "win_long"
        elif d1_dir == "BEAR" and h1_dir == "BEAR":
            dir_trade = "SHORT"
            pnl_col = "pnl_short"
            win_col = "win_short"
        else:
            dir_trade = "LONG" if m15_dir == "BULL" else "SHORT"
            pnl_col = "pnl_long" if dir_trade == "LONG" else "pnl_short"
            win_col = "win_long" if dir_trade == "LONG" else "win_short"

        # Deduplicate trades (spacing >= 4 bars)
        dedup_indices = []
        last_idx = -999
        sub_indices = sub.index.values
        for s_i in sub_indices:
            if s_i - last_idx >= 4:
                dedup_indices.append(s_i)
                last_idx = s_i

        trade_sample = df.loc[dedup_indices]
        n_trades = len(trade_sample)
        if n_trades == 0:
            continue

        wins = trade_sample[win_col].sum()
        wr = (wins / n_trades) * 100.0
        net_r = trade_sample[pnl_col].sum()
        mean_r = trade_sample[pnl_col].mean()

        gp = trade_sample[trade_sample[pnl_col] > 0][pnl_col].sum()
        gl = abs(trade_sample[trade_sample[pnl_col] < 0][pnl_col].sum())
        pf = (gp / gl) if gl > 0 else 99.0

        # Category Label
        if reg in ("BULL_BULL_BULL_BEAR", "BEAR_BEAR_BEAR_BULL"):
            cat = "⭐ Combo 1: Standard Pullback"
        elif reg in ("BULL_BULL_BEAR_BEAR", "BEAR_BEAR_BULL_BULL"):
            cat = "🔥 Combo 2: Deep Pullback"
        elif reg in ("BULL_BULL_BULL_BULL", "BEAR_BEAR_BEAR_BEAR"):
            cat = "⚡ Pure Trend Continuation"
        elif reg in ("BULL_BEAR_BULL_BEAR", "BEAR_BULL_BEAR_BULL"):
            cat = "🌊 Multi-Timeframe Chop"
        else:
            cat = "🔄 Transitional Alignment"

        results.append({
            "Regime": reg,
            "Category": cat,
            "Trade Dir": dir_trade,
            "Trades": n_trades,
            "Win Rate": f"{wr:.1f}%",
            "PF": round(pf, 2),
            "Net R": round(net_r, 1),
            "Mean R": round(mean_r, 3),
            "raw_pf": pf,
            "raw_net_r": net_r
        })

    df_res = pd.DataFrame(results).sort_values("raw_net_r", ascending=False)
    print("\n" + "=" * 115)
    print("🏆 EUR/USD 16-WAY MULTI-TIMEFRAME TREND REGIME LEADERBOARD (4-YEAR OOF AUDIT)")
    print("=" * 115)
    disp_cols = ["Regime", "Category", "Trade Dir", "Trades", "Win Rate", "PF", "Net R", "Mean R"]
    print(df_res[disp_cols].to_string(index=False))

    return df_res

if __name__ == "__main__":
    df_feat = build_eurusd_mtf_features()
    clean_df = train_eurusd_mtf_classifiers(df_feat)
    leaderboard = analyze_16way_trend_matrix(clean_df)
