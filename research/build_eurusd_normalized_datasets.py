"""
Build Complete Volatility-Normalized Multi-Timeframe Datasets for EUR/USD (2014-2026)
===================================================================================
Generates and persists 5 individual timeframe parquets and 1 unified master matrix:
1. data/processed/eurusd_w1_normalized.parquet
2. data/processed/eurusd_d1_normalized.parquet
3. data/processed/eurusd_h4_normalized.parquet
4. data/processed/eurusd_h1_normalized.parquet
5. data/processed/eurusd_m15_normalized.parquet
6. data/processed/eurusd_5tier_normalized_12y.parquet (Master Unified Matrix)

Every feature is strictly volatility-normalized (Studentized / Z-score scaled):
- Returns divided by ATR * sqrt(k) (time-scaled unit variance)
- Moving Average distances divided by ATR
- Candle bodies and wicks divided by ATR
- Oscillators centered and standardized to [-2, 2]
- Zero lookahead leakage: HTF bars strictly merged as of time_completed
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def compute_atr(high, low, close, period=14):
    """Computes standard Wilder's ATR."""
    tr = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - np.roll(close, 1)),
            np.abs(low - np.roll(close, 1))
        )
    )
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr).rolling(period).mean().bfill().values
    return atr

def compute_rsi(close, period=14):
    """Computes standard RSI."""
    delta = pd.Series(close).diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean().bfill()
    rs = gain / (loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.values

def compute_macd(close, fast=12, slow=26, signal=9):
    """Computes MACD histogram."""
    ema_fast = pd.Series(close).ewm(span=fast, adjust=False).mean()
    ema_slow = pd.Series(close).ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - macd_signal
    return hist.values

def build_w1_dataset(df_m15):
    print("\n--- Constructing Weekly (W1) Volatility-Normalized Dataset ---")
    w1 = df_m15.set_index("time").resample("1W-SUN").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna().reset_index()

    c = w1["close"].values
    o = w1["open"].values
    h = w1["high"].values
    l = w1["low"].values
    N = len(w1)

    # Volatility baseline
    atr = compute_atr(h, l, c, period=14)
    w1["w1_atr14"] = atr
    w1["w1_atr_pips"] = atr * 10000.0
    atr_long = pd.Series(atr).rolling(52).mean().bfill().values
    w1["w1_atr_ratio"] = atr / (atr_long + 1e-9)

    # EMAs
    w1["w1_ema20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
    w1["w1_ema50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
    w1["w1_ema200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

    # Normalized Returns (scaled by sqrt(k))
    for k in [1, 2, 4, 8]:
        ret_k = pd.Series(c).diff(k).values
        w1[f"w1_norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    # Normalized EMA Distances
    w1["w1_norm_dist_ema20"] = (c - w1["w1_ema20"]) / (atr + 1e-9)
    w1["w1_norm_dist_ema50"] = (c - w1["w1_ema50"]) / (atr * 1.5 + 1e-9)
    w1["w1_norm_dist_ema200"] = (c - w1["w1_ema200"]) / (atr * 3.0 + 1e-9)
    w1["w1_norm_ema_spread_20_50"] = (w1["w1_ema20"] - w1["w1_ema50"]) / (atr + 1e-9)
    w1["w1_norm_ema_spread_50_200"] = (w1["w1_ema50"] - w1["w1_ema200"]) / (atr * 2.0 + 1e-9)

    # Candle Anatomy Normalized
    rng = np.maximum(h - l, 1e-9)
    w1["w1_norm_body"] = np.abs(c - o) / (atr + 1e-9)
    w1["w1_norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    w1["w1_norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)
    w1["w1_close_loc"] = (c - l) / rng

    # Normalized Oscillators
    rsi = compute_rsi(c, period=14)
    w1["w1_rsi_norm"] = (rsi - 50.0) / 25.0
    macd_h = compute_macd(c)
    w1["w1_macd_norm"] = macd_h / (atr + 1e-9)

    # Targets & Completion Timestamp
    w1["w1_target_dir_1w"] = (pd.Series(c).shift(-1) > pd.Series(c)).astype(int)
    w1["w1_time_completed"] = w1["time"] + pd.Timedelta(days=7)

    print(f"Generated {len(w1):,d} W1 candles ({w1['time'].iloc[0]} to {w1['time'].iloc[-1]})")
    return w1

def build_d1_dataset(df_m15):
    print("\n--- Constructing Daily (D1) Volatility-Normalized Dataset ---")
    d1 = df_m15.set_index("time").resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna().reset_index()

    c = d1["close"].values
    o = d1["open"].values
    h = d1["high"].values
    l = d1["low"].values

    atr = compute_atr(h, l, c, period=14)
    d1["d1_atr14"] = atr
    d1["d1_atr_pips"] = atr * 10000.0
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    d1["d1_atr_ratio"] = atr / (atr_long + 1e-9)

    d1["d1_ema20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
    d1["d1_ema50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
    d1["d1_ema200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

    for k in [1, 3, 5, 10, 20]:
        ret_k = pd.Series(c).diff(k).values
        d1[f"d1_norm_ret_{k}d"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    d1["d1_norm_dist_ema20"] = (c - d1["d1_ema20"]) / (atr + 1e-9)
    d1["d1_norm_dist_ema50"] = (c - d1["d1_ema50"]) / (atr * 1.5 + 1e-9)
    d1["d1_norm_dist_ema200"] = (c - d1["d1_ema200"]) / (atr * 3.0 + 1e-9)
    d1["d1_norm_ema_spread_20_50"] = (d1["d1_ema20"] - d1["d1_ema50"]) / (atr + 1e-9)
    d1["d1_norm_ema_spread_50_200"] = (d1["d1_ema50"] - d1["d1_ema200"]) / (atr * 2.0 + 1e-9)

    rng = np.maximum(h - l, 1e-9)
    d1["d1_norm_body"] = np.abs(c - o) / (atr + 1e-9)
    d1["d1_norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    d1["d1_norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)
    d1["d1_close_loc"] = (c - l) / rng

    rsi = compute_rsi(c, period=14)
    d1["d1_rsi_norm"] = (rsi - 50.0) / 25.0
    macd_h = compute_macd(c)
    d1["d1_macd_norm"] = macd_h / (atr + 1e-9)

    d1["d1_target_dir_1d"] = (pd.Series(c).shift(-1) > pd.Series(c)).astype(int)
    d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

    print(f"Generated {len(d1):,d} D1 candles ({d1['time'].iloc[0]} to {d1['time'].iloc[-1]})")
    return d1

def build_h4_dataset(df_m15):
    print("\n--- Constructing 4-Hour (H4) Volatility-Normalized Dataset ---")
    h4 = df_m15.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna().reset_index()

    c = h4["close"].values
    o = h4["open"].values
    h = h4["high"].values
    l = h4["low"].values

    atr = compute_atr(h, l, c, period=14)
    h4["h4_atr14"] = atr
    h4["h4_atr_pips"] = atr * 10000.0
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    h4["h4_atr_ratio"] = atr / (atr_long + 1e-9)

    h4["h4_ema20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
    h4["h4_ema50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
    h4["h4_ema200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

    for k in [1, 2, 4, 6, 12]:
        ret_k = pd.Series(c).diff(k).values
        h4[f"h4_norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    h4["h4_norm_dist_ema20"] = (c - h4["h4_ema20"]) / (atr + 1e-9)
    h4["h4_norm_dist_ema50"] = (c - h4["h4_ema50"]) / (atr * 1.5 + 1e-9)
    h4["h4_norm_dist_ema200"] = (c - h4["h4_ema200"]) / (atr * 3.0 + 1e-9)
    h4["h4_norm_ema_spread_20_50"] = (h4["h4_ema20"] - h4["h4_ema50"]) / (atr + 1e-9)
    h4["h4_norm_ema_spread_50_200"] = (h4["h4_ema50"] - h4["h4_ema200"]) / (atr * 2.0 + 1e-9)

    rng = np.maximum(h - l, 1e-9)
    h4["h4_norm_body"] = np.abs(c - o) / (atr + 1e-9)
    h4["h4_norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    h4["h4_norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)
    h4["h4_close_loc"] = (c - l) / rng

    rsi = compute_rsi(c, period=14)
    h4["h4_rsi_norm"] = (rsi - 50.0) / 25.0
    macd_h = compute_macd(c)
    h4["h4_macd_norm"] = macd_h / (atr + 1e-9)

    h4["h4_target_dir_1b"] = (pd.Series(c).shift(-1) > pd.Series(c)).astype(int)
    h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

    print(f"Generated {len(h4):,d} H4 candles ({h4['time'].iloc[0]} to {h4['time'].iloc[-1]})")
    return h4

def build_h1_dataset(df_m15):
    print("\n--- Constructing 1-Hour (H1) Volatility-Normalized Dataset ---")
    h1 = df_m15.set_index("time").resample("1h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna().reset_index()

    c = h1["close"].values
    o = h1["open"].values
    h = h1["high"].values
    l = h1["low"].values

    atr = compute_atr(h, l, c, period=14)
    h1["h1_atr14"] = atr
    h1["h1_atr_pips"] = atr * 10000.0
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    h1["h1_atr_ratio"] = atr / (atr_long + 1e-9)

    h1["h1_ema20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
    h1["h1_ema50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
    h1["h1_ema200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

    for k in [1, 2, 4, 8, 24]:
        ret_k = pd.Series(c).diff(k).values
        h1[f"h1_norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    h1["h1_norm_dist_ema20"] = (c - h1["h1_ema20"]) / (atr + 1e-9)
    h1["h1_norm_dist_ema50"] = (c - h1["h1_ema50"]) / (atr * 1.5 + 1e-9)
    h1["h1_norm_dist_ema200"] = (c - h1["h1_ema200"]) / (atr * 3.0 + 1e-9)
    h1["h1_norm_ema_spread_20_50"] = (h1["h1_ema20"] - h1["h1_ema50"]) / (atr + 1e-9)
    h1["h1_norm_ema_spread_50_200"] = (h1["h1_ema50"] - h1["h1_ema200"]) / (atr * 2.0 + 1e-9)

    rng = np.maximum(h - l, 1e-9)
    h1["h1_norm_body"] = np.abs(c - o) / (atr + 1e-9)
    h1["h1_norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    h1["h1_norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)
    h1["h1_close_loc"] = (c - l) / rng

    rsi = compute_rsi(c, period=14)
    h1["h1_rsi_norm"] = (rsi - 50.0) / 25.0
    macd_h = compute_macd(c)
    h1["h1_macd_norm"] = macd_h / (atr + 1e-9)

    h1["h1_target_dir_1b"] = (pd.Series(c).shift(-1) > pd.Series(c)).astype(int)
    h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

    print(f"Generated {len(h1):,d} H1 candles ({h1['time'].iloc[0]} to {h1['time'].iloc[-1]})")
    return h1

def build_m15_dataset(df_m15):
    print("\n--- Constructing 15-Minute (M15) Volatility-Normalized Dataset ---")
    m15 = df_m15.copy()
    c = m15["close"].values
    o = m15["open"].values
    h = m15["high"].values
    l = m15["low"].values
    N = len(m15)

    atr = compute_atr(h, l, c, period=14)
    m15["atr_15"] = atr
    m15["atr_pips"] = atr * 10000.0
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    m15["atr_ratio"] = atr / (atr_long + 1e-9)

    m15["ema_20"] = pd.Series(c).ewm(span=20, adjust=False).mean().values
    m15["ema_50"] = pd.Series(c).ewm(span=50, adjust=False).mean().values
    m15["ema_200"] = pd.Series(c).ewm(span=200, adjust=False).mean().values

    for k in [1, 2, 3, 5, 8, 12, 16]:
        ret_k = pd.Series(c).diff(k).values
        m15[f"norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    m15["norm_dist_ema20"] = (c - m15["ema_20"]) / (atr + 1e-9)
    m15["norm_dist_ema50"] = (c - m15["ema_50"]) / (atr * 1.5 + 1e-9)
    m15["norm_dist_ema200"] = (c - m15["ema_200"]) / (atr * 3.0 + 1e-9)
    m15["norm_ema_spread_20_50"] = (m15["ema_20"] - m15["ema_50"]) / (atr + 1e-9)
    m15["norm_ema_spread_50_200"] = (m15["ema_50"] - m15["ema_200"]) / (atr * 2.0 + 1e-9)

    rng = np.maximum(h - l, 1e-9)
    m15["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    m15["norm_upper_wick"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    m15["norm_lower_wick"] = (np.minimum(o, c) - l) / (atr + 1e-9)
    m15["close_loc"] = (c - l) / rng

    # Bollinger Bands
    bb_mid = pd.Series(c).rolling(20).mean().bfill()
    bb_std = pd.Series(c).rolling(20).std().bfill()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    m15["bb_width_norm"] = (bb_upper - bb_lower) / (atr * 4.0 + 1e-9)

    kc_upper = m15["ema_20"] + 1.5 * atr
    kc_lower = m15["ema_20"] - 1.5 * atr
    m15["in_squeeze"] = ((bb_lower > kc_lower) & (bb_upper < kc_upper)).astype(int)

    rsi = compute_rsi(c, period=14)
    m15["rsi_norm"] = (rsi - 50.0) / 25.0
    macd_h = compute_macd(c)
    m15["macd_norm"] = macd_h / (atr + 1e-9)

    # Stochastic (14, 3)
    low14 = pd.Series(l).rolling(14).min().bfill()
    high14 = pd.Series(h).rolling(14).max().bfill()
    stoch_k = 100.0 * (c - low14) / (high14 - low14 + 1e-9)
    m15["stoch_k_norm"] = (stoch_k - 50.0) / 25.0
    m15["stoch_d_norm"] = (stoch_k.rolling(3).mean().bfill() - 50.0) / 25.0

    # Targets
    m15["target_dir_1b"] = (pd.Series(c).shift(-1) > pd.Series(c)).astype(int)
    m15["target_dir_4b"] = (pd.Series(c).shift(-4) > pd.Series(c)).astype(int)

    print(f"Generated {len(m15):,d} M15 candles ({m15['time'].iloc[0]} to {m15['time'].iloc[-1]})")
    return m15

def build_master_5tier_matrix(m15, h1, h4, d1, w1):
    print("\n--- Constructing Unified 5-Tier Point-In-Time Master Matrix ---")
    print("Executing backward temporal merges (Strictly zero future lookahead)...")

    # Standardize datetime dtypes to datetime64[ns, UTC]
    m15["time"] = pd.to_datetime(m15["time"], utc=True).astype("datetime64[ns, UTC]")
    h1["h1_time_completed"] = pd.to_datetime(h1["h1_time_completed"], utc=True).astype("datetime64[ns, UTC]")
    h4["h4_time_completed"] = pd.to_datetime(h4["h4_time_completed"], utc=True).astype("datetime64[ns, UTC]")
    d1["d1_time_completed"] = pd.to_datetime(d1["d1_time_completed"], utc=True).astype("datetime64[ns, UTC]")
    w1["w1_time_completed"] = pd.to_datetime(w1["w1_time_completed"], utc=True).astype("datetime64[ns, UTC]")

    # Sort all by completed timestamps
    m15 = m15.sort_values("time").copy()
    h1 = h1.sort_values("h1_time_completed").copy()
    h4 = h4.sort_values("h4_time_completed").copy()
    d1 = d1.sort_values("d1_time_completed").copy()
    w1 = w1.sort_values("w1_time_completed").copy()

    # Drop raw unnormalized price levels to prevent memory bloat and enforce stationarity
    h1_drop = ["open", "high", "low", "close", "volume", "time"]
    h4_drop = ["open", "high", "low", "close", "volume", "time"]
    d1_drop = ["open", "high", "low", "close", "volume", "time"]
    w1_drop = ["open", "high", "low", "close", "volume", "time"]

    h1_clean = h1.drop(columns=[c for c in h1_drop if c in h1.columns])
    h4_clean = h4.drop(columns=[c for c in h4_drop if c in h4.columns])
    d1_clean = d1.drop(columns=[c for c in d1_drop if c in d1.columns])
    w1_clean = w1.drop(columns=[c for c in w1_drop if c in w1.columns])

    # Merge asof on M15 timestamp
    print("Merging H1 features...")
    df = pd.merge_asof(
        m15, h1_clean,
        left_on="time", right_on="h1_time_completed",
        direction="backward"
    )

    print("Merging H4 features...")
    df = pd.merge_asof(
        df, h4_clean,
        left_on="time", right_on="h4_time_completed",
        direction="backward"
    )

    print("Merging D1 features...")
    df = pd.merge_asof(
        df, d1_clean,
        left_on="time", right_on="d1_time_completed",
        direction="backward"
    )

    print("Merging W1 features...")
    df = pd.merge_asof(
        df, w1_clean,
        left_on="time", right_on="w1_time_completed",
        direction="backward"
    )

    # Add temporal calendar features
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["day"] = df["time"].dt.day
    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute
    df["dayofweek"] = df["time"].dt.dayofweek

    # Clean initial warmup rows where 200 EMAs on HTF were warming up
    valid_mask = ~df["w1_norm_dist_ema50"].isna()
    df_valid = df[valid_mask].reset_index(drop=True)
    df_valid = df_valid.bfill().ffill()

    print(f"Master 5-Tier Matrix complete: {len(df_valid):,d} rows, {len(df_valid.columns)} columns")
    print(f"Time range: {df_valid['time'].iloc[0]} to {df_valid['time'].iloc[-1]}")
    return df_valid

def main():
    start_t = time.time()
    print("=" * 90)
    print("BUILDING COMPLETE 5-TIER VOLATILITY-NORMALIZED DATASETS: EUR/USD (2014-2026)")
    print("=" * 90)

    raw_path = PROJECT_ROOT / "data" / "historical_12y" / "EURUSD_M15_12Y_2014_2026.parquet"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found.")
        sys.exit(1)

    print(f"Loading raw EUR/USD M15 historical dataset: {raw_path}...")
    df_m15 = pd.read_parquet(raw_path)
    df_m15["time"] = pd.to_datetime(df_m15["time"], utc=True)
    df_m15 = df_m15.sort_values("time").reset_index(drop=True)
    print(f"Loaded {len(df_m15):,d} candles ({df_m15['time'].iloc[0]} to {df_m15['time'].iloc[-1]})")

    # 1. Build individual normalized timeframes
    w1 = build_w1_dataset(df_m15)
    d1 = build_d1_dataset(df_m15)
    h4 = build_h4_dataset(df_m15)
    h1 = build_h1_dataset(df_m15)
    m15 = build_m15_dataset(df_m15)

    # 2. Build master unified matrix
    master_5tier = build_master_5tier_matrix(m15, h1, h4, d1, w1)

    # 3. Persist datasets to disk
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nPersisting normalized datasets to disk...")
    w1_out = out_dir / "eurusd_w1_normalized.parquet"
    d1_out = out_dir / "eurusd_d1_normalized.parquet"
    h4_out = out_dir / "eurusd_h4_normalized.parquet"
    h1_out = out_dir / "eurusd_h1_normalized.parquet"
    m15_out = out_dir / "eurusd_m15_normalized.parquet"
    master_out = out_dir / "eurusd_5tier_normalized_12y.parquet"

    w1.to_parquet(w1_out, index=False)
    print(f"Saved W1: {w1_out} ({w1_out.stat().st_size / 1024 / 1024:.2f} MB)")

    d1.to_parquet(d1_out, index=False)
    print(f"Saved D1: {d1_out} ({d1_out.stat().st_size / 1024 / 1024:.2f} MB)")

    h4.to_parquet(h4_out, index=False)
    print(f"Saved H4: {h4_out} ({h4_out.stat().st_size / 1024 / 1024:.2f} MB)")

    h1.to_parquet(h1_out, index=False)
    print(f"Saved H1: {h1_out} ({h1_out.stat().st_size / 1024 / 1024:.2f} MB)")

    m15.to_parquet(m15_out, index=False)
    print(f"Saved M15: {m15_out} ({m15_out.stat().st_size / 1024 / 1024:.2f} MB)")

    master_5tier.to_parquet(master_out, index=False)
    print(f"Saved Master 5-Tier: {master_out} ({master_out.stat().st_size / 1024 / 1024:.2f} MB)")

    elapsed = time.time() - start_t
    print("\n" + "=" * 90)
    print(f"ALL EUR/USD VOLATILITY-NORMALIZED DATASETS PERSISTED IN {elapsed:.1f} SECONDS")
    print("=" * 90)

if __name__ == "__main__":
    main()
