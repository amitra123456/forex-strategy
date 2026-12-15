"""
TRAIN & DEPLOY: EUR/JPY Multi-Timeframe Trend Classifiers (D1 / H4 / H1 / M15)
=============================================================================
Trains 4 causal LightGBM classifiers for EUR/JPY:
  1. D1 Trend Classifier: 5-Day Horizon (480 bars)
  2. H4 Tide Classifier: 24-Hour Horizon (96 bars)
  3. H1 Wave Classifier: 6-Hour Horizon (24 bars)
  4. M15 Turn Trigger Classifier: 2-Hour Horizon (8 bars)

Zero Lookahead: All HTF aggregations strictly merge on completed bar timestamps.
Saves bundle to research/eurjpy/EURJPY_MTF_models.joblib and models/live/EURJPY_MTF_models.joblib.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import warnings
warnings.filterwarnings("ignore")

IS_SPLIT_DATE = pd.Timestamp("2025-06-01", tz="UTC")
PIP_MULT = 100.0

def build_eurjpy_mtf_features():
    print("=" * 80)
    print("ENGINEERING EUR/JPY MULTI-TIMEFRAME (D1 / H4 / H1 / M15) FEATURES")
    print("=" * 80)
    data_dir = PROJECT_ROOT / "data" / "historical"

    df = pd.read_parquet(data_dir / "EURJPY_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Leg decomposition references
    df_eu = pd.read_parquet(data_dir / "EURUSD_M15.parquet")[["time", "close"]].rename(columns={"close": "eu_close"})
    df_uj = pd.read_parquet(data_dir / "USDJPY_M15.parquet")[["time", "close"]].rename(columns={"close": "uj_close"})
    df_eu["time"] = pd.to_datetime(df_eu["time"], utc=True).astype("datetime64[us, UTC]")
    df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[us, UTC]")

    df = pd.merge_asof(df, df_eu.sort_values("time"), on="time", direction="backward")
    df = pd.merge_asof(df, df_uj.sort_values("time"), on="time", direction="backward")

    # M15 Baseline Indicators
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    opens = df["open"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_14 = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
    df["atr_15"] = atr_14
    df["atr_pips"] = df["atr_15"] * PIP_MULT

    df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["m15_ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["m15_ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    bar_rng = np.maximum(high - low, 1e-5)
    df["candle_body_ratio"] = np.abs(close - opens) / bar_rng
    df["close_loc"] = (close - low) / bar_rng
    df["upper_wick_ratio"] = (high - np.maximum(opens, close)) / bar_rng
    df["lower_wick_ratio"] = (np.minimum(opens, close) - low) / bar_rng
    df["atr_ratio"] = df["atr_15"] / (df["atr_15"].rolling(96).mean() + 1e-6)

    # Returns
    for p in [1, 2, 3, 5, 8, 16]:
        df[f"ret_{p}"] = (df["close"] - df["close"].shift(p)) / (df["close"].shift(p) + 1e-9)

    # Distances to EMAs in ATR
    df["dist_ema20_atr"] = (df["close"] - df["m15_ema20"]) / (df["atr_15"] + 1e-6)
    df["dist_ema50_atr"] = (df["close"] - df["m15_ema50"]) / (df["atr_15"] + 1e-6)
    df["dist_ema200_atr"] = (df["close"] - df["m15_ema200"]) / (df["atr_15"] + 1e-6)
    df["ema_spread_20_50"] = (df["m15_ema20"] - df["m15_ema50"]) / (df["atr_15"] + 1e-6)

    # RSI 14
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-9))))

    # Leg dynamics
    df["eu_ret4"] = (df["eu_close"] / df["eu_close"].shift(4)) - 1.0
    df["uj_ret4"] = (df["uj_close"] / df["uj_close"].shift(4)) - 1.0
    df["triangular_concordance"] = np.sign(df["eu_ret4"]) * np.sign(df["uj_ret4"])
    synth = df["eu_close"] * df["uj_close"]
    df["triangular_mispricing"] = (df["close"] - synth) / (df["atr_15"] + 1e-6)

    # Tokyo Fix & Intervention timers
    time_mins = df["time"].dt.hour * 60 + df["time"].dt.minute
    df["mins_to_tokyo_fix"] = np.where(time_mins <= 55, 55 - time_mins, 1440 + 55 - time_mins)
    df["gotobi_day"] = df["time"].dt.day.isin([5, 10, 15, 20, 25, 30]).astype(float)
    df["usdjpy_dist_160"] = 160.0 - df["uj_close"]

    # -------------------------------------------------------------
    # Multi-Timeframe Higher Resampling (Causal completed timestamps)
    # -------------------------------------------------------------
    # 1. H1 Indicators
    print("   • Aggregating H1 Causal Indicators...")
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
    h1_ema12 = h1["close"].ewm(span=12, adjust=False).mean()
    h1_ema26 = h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = (h1_ema12 - h1_ema26) - (h1_ema12 - h1_ema26).ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[us, UTC]")

    # 2. H4 Indicators
    print("   • Aggregating H4 Causal Indicators...")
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
    h4_ema12 = h4["close"].ewm(span=12, adjust=False).mean()
    h4_ema26 = h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = (h4_ema12 - h4_ema26) - (h4_ema12 - h4_ema26).ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[us, UTC]")

    # 3. D1 Indicators
    print("   • Aggregating Daily (D1) Causal Indicators...")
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
    d1_ema12 = d1["close"].ewm(span=12, adjust=False).mean()
    d1_ema26 = d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = (d1_ema12 - d1_ema26) - (d1_ema12 - d1_ema26).ewm(span=9, adjust=False).mean()
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[us, UTC]")

    # Backward merge HTFs
    h1_cols = ["h1_time_completed", "close", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    df = pd.merge_asof(df.sort_values("time"), h1[h1_cols].rename(columns={"close": "h1_close"}), left_on="time", right_on="h1_time_completed", direction="backward")

    h4_cols = ["h4_time_completed", "close", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    df = pd.merge_asof(df.sort_values("time"), h4[h4_cols].rename(columns={"close": "h4_close"}), left_on="time", right_on="h4_time_completed", direction="backward")

    d1_cols = ["d1_time_completed", "close", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d"]
    df = pd.merge_asof(df.sort_values("time"), d1[d1_cols].rename(columns={"close": "d1_close"}), left_on="time", right_on="d1_time_completed", direction="backward")

    # Cross-timeframe ATR distance features
    c = df["close"]
    df["dist_h1_ema50_atr"] = (c - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h1_ema200_atr"] = (c - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
    df["h1_ema_spread_20_50"] = (df["h1_ema20"] - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)

    df["dist_h4_ema50_atr"] = (c - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)
    df["dist_h4_ema200_atr"] = (c - df["h4_ema200"]) / (df["h4_atr14"] + 1e-6)
    df["h4_ema_spread_20_50"] = (df["h4_ema20"] - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)

    df["dist_d1_ema50_atr"] = (c - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)
    df["dist_d1_ema200_atr"] = (c - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)
    df["d1_ema_spread_20_50"] = (df["d1_ema20"] - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)
    df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)

    # Forward Targets
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(float) # 5-day horizon
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(float)  # 24-hour horizon
    df["target_h1"] = (df["close"].shift(-24) > df["close"]).astype(float)  # 6-hour horizon
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(float)  # 2-hour turn

    return df

def train_eurjpy_mtf_models():
    df = build_eurjpy_mtf_features()

    macro_base = [
        "mins_to_tokyo_fix", "gotobi_day", "usdjpy_dist_160",
        "triangular_concordance", "triangular_mispricing", "eu_ret4", "uj_ret4"
    ]

    d1_features = macro_base + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]

    h4_features = macro_base + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]

    h1_features = macro_base + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]

    m15_features = macro_base + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    # Split: In-Sample vs Out-of-Sample
    is_mask = (df["time"] < IS_SPLIT_DATE) & df["target_d1"].notna() & df["target_h4"].notna() & df["target_h1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    oos_mask = (df["time"] >= IS_SPLIT_DATE) & df["target_d1"].notna() & df["target_h4"].notna() & df["target_h1"].notna() & df["target_m15"].notna()

    train_df = df[is_mask].copy().reset_index(drop=True)
    test_df = df[oos_mask].copy().reset_index(drop=True)

    print(f"\nIn-Sample Training Set:  {len(train_df):,} bars ({train_df['time'].iloc[0]} to {train_df['time'].iloc[-1]})")
    print(f"Out-of-Sample Holdout:   {len(test_df):,} bars ({test_df['time'].iloc[0]} to {test_df['time'].iloc[-1]})")

    # Sample weights: 540-day exponential decay
    max_t = train_df["time"].max()
    days_diff = (max_t - train_df["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0).values

    def fit_and_eval(target_col, feat_cols, name):
        print(f"\n[Training {name}] Target={target_col} | Features={len(feat_cols)}")
        clf = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
        )
        clf.fit(train_df[feat_cols].values, train_df[target_col].values, sample_weight=weights)
        
        # In-sample metrics
        p_is = clf.predict_proba(train_df[feat_cols].values)[:, 1]
        auc_is = roc_auc_score(train_df[target_col], p_is)
        acc_is = accuracy_score(train_df[target_col], (p_is >= 0.50).astype(int))

        # Out-of-sample metrics
        p_oos = clf.predict_proba(test_df[feat_cols].values)[:, 1]
        auc_oos = roc_auc_score(test_df[target_col], p_oos)
        acc_oos = accuracy_score(test_df[target_col], (p_oos >= 0.50).astype(int))

        print(f"  IS  -> Accuracy: {acc_is*100:.1f}% | ROC-AUC: {auc_is:.3f}")
        print(f"  OOS -> Accuracy: {acc_oos*100:.1f}% | ROC-AUC: {auc_oos:.3f}")
        return clf

    clf_d1 = fit_and_eval("target_d1", d1_features, "Daily (D1) TrendNet")
    clf_h4 = fit_and_eval("target_h4", h4_features, "4-Hour (H4) TideNet")
    clf_h1 = fit_and_eval("target_h1", h1_features, "1-Hour (H1) WaveNet")
    clf_m15 = fit_and_eval("target_m15", m15_features, "15-Minute (M15) TurnNet")

    # Bundle and Save
    bundle = {
        "pair": "EURJPY",
        "clf_d1": clf_d1,
        "clf_h4": clf_h4,
        "clf_h1": clf_h1,
        "clf_m15": clf_m15,
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features
    }

    out_res = PROJECT_ROOT / "research" / "eurjpy" / "EURJPY_MTF_models.joblib"
    out_live = PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib"
    joblib.dump(bundle, out_res)
    joblib.dump(bundle, out_live)
    print(f"\nSaved EURJPY MTF Models Bundle to:\n  -> {out_res}\n  -> {out_live}")

if __name__ == "__main__":
    train_eurjpy_mtf_models()
