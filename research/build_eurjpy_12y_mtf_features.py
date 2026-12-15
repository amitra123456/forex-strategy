"""
BUILD EUR/JPY 12-YEAR MULTI-TIMEFRAME 5-TIER FEATURE MATRIX (2014-2026)
=======================================================================
Processes 317,427 M15 bars from data/historical_12y/EURJPY_M15_12Y_2014_2026.parquet
Computes:
  - Base M15 price dynamics, candle structure, ATR, EMAs, RSI, momentum returns
  - Resampled 1-Hour (H1) completed candles + indicators (strictly backward merge)
  - Resampled 4-Hour (H4) completed candles + indicators (strictly backward merge)
  - Resampled Daily (D1) completed candles + indicators (strictly backward merge)
  - Resampled Weekly (W1) completed candles + indicators (strictly backward merge)
  - Normalized relative distance and EMA spread metrics across all 5 tiers
  - Forward directional targets for D1, H4, H1, M15 (zero-leakage)

Saves to data/processed/eurjpy_mtf_features_12y.parquet
"""

import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

def main():
    start_t = time.time()
    print("=" * 90)
    print("PHASE 1: CONSTRUCTING EUR/JPY 12-YEAR 5-TIER MULTI-TIMEFRAME FEATURE MATRIX")
    print("=" * 90)

    raw_path = PROJECT_ROOT / "data" / "historical_12y" / "EURJPY_M15_12Y_2014_2026.parquet"
    out_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw 12-year M15 candles from {raw_path.name}...")
    df = pd.read_parquet(raw_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loaded {len(df):,} M15 bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # 1. Base M15 Indicators
    print("\n[Step 1] Computing M15 Base Indicators & Candle Structure Dynamics...")
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    o = df['open'].values

    bar_range = np.maximum(h - l, 1e-6)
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

    df['dist_ema20_atr'] = (df['close'] - df['ema_20']) / (df['atr_15'] + 1e-6)
    df['dist_ema50_atr'] = (df['close'] - df['ema_50']) / (df['atr_15'] + 1e-6)
    df['dist_ema200_atr'] = (df['close'] - df['ema_200']) / (df['atr_15'] + 1e-6)
    df['ema_spread_20_50'] = (df['ema_20'] - df['ema_50']) / (df['atr_15'] + 1e-6)

    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi_14'] = 100 - (100 / (1 + (gain / (loss + 1e-9))))

    df['ret_1'] = df['close'].pct_change(1)
    df['ret_3'] = df['close'].pct_change(3)
    df['ret_5'] = df['close'].pct_change(5)
    df['ret_8'] = df['close'].pct_change(8)

    # 2. Resample 1-Hour (H1)
    print("\n[Step 2] Resampling 1-Hour (H1) candles & indicators...")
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

    # 3. Resample 4-Hour (H4)
    print("\n[Step 3] Resampling 4-Hour (H4) candles & indicators...")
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

    # 4. Resample Daily (D1)
    print("\n[Step 4] Resampling Daily (D1) candles & indicators...")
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

    # 5. Resample Weekly (W1)
    print("\n[Step 5] Resampling Weekly (W1) macro structural candles & indicators...")
    w1 = df.set_index("time").resample("1W-SUN").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    w1["w1_ema20"] = w1["close"].ewm(span=20, adjust=False).mean()
    w1["w1_ema50"] = w1["close"].ewm(span=50, adjust=False).mean()
    w1["w1_ema200"] = w1["close"].ewm(span=200, adjust=False).mean()
    w1_tr = np.maximum(w1["high"] - w1["low"], np.maximum(abs(w1["high"] - w1["close"].shift(1)), abs(w1["low"] - w1["close"].shift(1))))
    w1["w1_atr14"] = w1_tr.rolling(14).mean()
    w1_delta = w1["close"].diff()
    w1_gain = (w1_delta.where(w1_delta > 0, 0)).rolling(14).mean()
    w1_loss = (-w1_delta.where(w1_delta < 0, 0)).rolling(14).mean()
    w1["w1_rsi14"] = 100 - (100 / (1 + (w1_gain / (w1_loss + 1e-9))))
    w1_macd = (w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()) - (w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
    w1["w1_macd_hist"] = w1_macd
    w1["w1_ret_4w"] = (w1["close"] / w1["close"].shift(4)) - 1.0
    w1["w1_time_completed"] = w1["time"] + pd.Timedelta(days=7)

    # 6. Backward Temporal Alignment
    print("\n[Step 6] Merging HTF indicators into base M15 strictly via backward temporal alignment...")
    h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]
    w1_cols = ["w1_time_completed", "w1_ema20", "w1_ema50", "w1_ema200", "w1_atr14", "w1_rsi14", "w1_macd_hist", "w1_ret_4w"]

    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")
    h1["h1_time_completed"] = pd.to_datetime(h1["h1_time_completed"], utc=True).astype("datetime64[us, UTC]")
    h4["h4_time_completed"] = pd.to_datetime(h4["h4_time_completed"], utc=True).astype("datetime64[us, UTC]")
    d1["d1_time_completed"] = pd.to_datetime(d1["d1_time_completed"], utc=True).astype("datetime64[us, UTC]")
    w1["w1_time_completed"] = pd.to_datetime(w1["w1_time_completed"], utc=True).astype("datetime64[us, UTC]")

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), w1[w1_cols].sort_values("w1_time_completed"), left_on="time", right_on="w1_time_completed", direction="backward")

    # 7. Normalized Distance & Spread Metrics
    print("\n[Step 7] Computing Cross-Timeframe Normalized Spread & Distance Metrics...")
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

    merged["dist_w1_ema50_atr"] = (c_m - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)
    merged["dist_w1_ema200_atr"] = (c_m - merged["w1_ema200"].values) / (merged["w1_atr14"].values + 1e-6)
    merged["w1_ema_spread_20_50"] = (merged["w1_ema20"].values - merged["w1_ema50"].values) / (merged["w1_atr14"].values + 1e-6)

    # 8. Directional Targets
    print("\n[Step 8] Formulating Forward Directional Targets...")
    # D1 Target: Direction 5 days later (480 M15 bars)
    merged["target_d1"] = (merged["close"].shift(-480) > merged["close"]).astype(float)
    # H4 Target: Direction 24 hours later (96 M15 bars)
    merged["target_h4"] = (merged["close"].shift(-96) > merged["close"]).astype(float)
    # H1 Target: Direction 6 hours later (24 M15 bars)
    merged["target_h1"] = (merged["close"].shift(-24) > merged["close"]).astype(float)
    # M15 Target: Direction 2 hours later (8 M15 bars)
    merged["target_m15"] = (merged["close"].shift(-8) > merged["close"]).astype(float)

    # Backfill and forward fill early warmup NaNs
    feature_cols = [
        col for col in merged.columns
        if col not in ["time", "target_d1", "target_h4", "target_h1", "target_m15",
                       "h1_time_completed", "h4_time_completed", "d1_time_completed", "w1_time_completed"]
    ]
    for col in feature_cols:
        merged[col] = merged[col].bfill().ffill()

    print(f"\n[Step 9] Saving processed 12-year features to {out_path}...")
    merged.to_parquet(out_path, index=False)
    elapsed = time.time() - start_t
    print(f"✓ EUR/JPY 12-Year Feature Matrix Built Successfully! Rows: {len(merged):,} | Columns: {len(merged.columns)} | Time: {elapsed:.1f}s")

if __name__ == "__main__":
    main()
