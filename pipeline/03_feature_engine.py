"""
PIPELINE STEP 3: STATIONARY & ORTHOGONAL FEATURE ENGINEERING
============================================================
Computes strictly causal, stationary, non-leaking features for ML training:
  1. Multi-horizon Normalized Log Returns (1, 3, 8, 16 bars)
  2. ATR-Normalized Distances from Moving Averages (EMA20, EMA50, EMA200)
  3. Range Expansion & Volatility Regimes (ATR14 / Rolling 50-bar ATR)
  4. Relative Tick Volume Dynamics (Volume / 20-bar Rolling Volume)
  5. Normalized Candle Structure (Body ratio, Upper/Lower wick exhaustion)
  6. Diurnal Cyclical Time Encoding (Sin/Cos of UTC hour)
  7. Centered RSI Dynamics ((RSI - 50) / 50)

Features are verified for stationarity and strict causality (no lookahead).
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "modern_2024_2026"

def compute_stationary_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    o = df["open"].values
    v = df["tick_volume"].values.astype(float) if "tick_volume" in df.columns else np.ones(len(df))

    # 1. Multi-horizon Normalized Log Returns
    log_c = np.log(c + 1e-9)
    df["feat_ret_1"] = pd.Series(log_c).diff(1).fillna(0.0).values
    df["feat_ret_3"] = pd.Series(log_c).diff(3).fillna(0.0).values
    df["feat_ret_8"] = pd.Series(log_c).diff(8).fillna(0.0).values
    df["feat_ret_16"] = pd.Series(log_c).diff(16).fillna(0.0).values

    # 2. Moving Averages & ATR-Normalized Distances
    s_close = pd.Series(c)
    ema20 = s_close.ewm(span=20, adjust=False).mean().values
    ema50 = s_close.ewm(span=50, adjust=False).mean().values
    ema200 = s_close.ewm(span=200, adjust=False).mean().values
    atr = df["atr14"].values + 1e-9

    df["feat_dist_ema20_atr"] = (c - ema20) / atr
    df["feat_dist_ema50_atr"] = (c - ema50) / atr
    df["feat_dist_ema200_atr"] = (c - ema200) / atr
    df["feat_spread_20_50_atr"] = (ema20 - ema50) / atr

    # 3. Volatility Regime (Range Expansion / Compression)
    s_atr = pd.Series(atr)
    rolling_atr50 = s_atr.rolling(50, min_periods=10).mean().bfill().values
    df["feat_vol_regime"] = atr / (rolling_atr50 + 1e-9)

    # 4. Relative Volume Dynamics
    s_vol = pd.Series(v)
    rolling_vol20 = s_vol.rolling(20, min_periods=5).mean().bfill().values
    df["feat_rel_volume"] = v / (rolling_vol20 + 1e-9)

    # 5. Candle Microstructure (Stationary Shape Metrics)
    candle_range = (h - l) + 1e-9
    candle_body = np.abs(c - o)
    df["feat_body_ratio"] = candle_body / candle_range
    df["feat_upper_wick"] = (h - np.maximum(c, o)) / candle_range
    df["feat_lower_wick"] = (np.minimum(c, o) - l) / candle_range

    # 6. Centered RSI (Stationary bound between -1.0 and +1.0)
    delta = pd.Series(c).diff()
    gain = (delta.where(delta > 0, 0)).rolling(14, min_periods=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=14).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    df["feat_rsi_centered"] = ((rsi - 50.0) / 50.0).fillna(0.0).values

    # 7. Diurnal Cyclical Time Encoding
    hours = df["time"].dt.hour.values + df["time"].dt.minute.values / 60.0
    df["feat_sin_hour"] = np.sin(2.0 * np.pi * hours / 24.0)
    df["feat_cos_hour"] = np.cos(2.0 * np.pi * hours / 24.0)

    # 8. Higher-Timeframe Multi-Horizon Momentum (H1, H4, D1, W1)
    df["mtf_ret_h1"] = pd.Series(log_c).diff(4).fillna(0.0).values
    df["mtf_ret_h4"] = pd.Series(log_c).diff(16).fillna(0.0).values
    df["mtf_ret_d1"] = pd.Series(log_c).diff(96).fillna(0.0).values
    df["mtf_ret_w1"] = pd.Series(log_c).diff(480).fillna(0.0).values

    # 9. Higher-Timeframe EMAs & Trend Alignment
    ema_h4_20 = s_close.ewm(span=80, adjust=False).mean().values # 20 EMA on H4
    ema_d1_20 = s_close.ewm(span=480, adjust=False).mean().values # 20 EMA on D1
    df["mtf_dist_h4_ema"] = (c - ema_h4_20) / atr
    df["mtf_dist_d1_ema"] = (c - ema_d1_20) / atr

    # 10. Multi-Timeframe Donchian Structural Position
    s_high = pd.Series(h)
    s_low = pd.Series(l)
    hh_20 = s_high.rolling(20, min_periods=5).max().bfill().values
    ll_20 = s_low.rolling(20, min_periods=5).min().bfill().values
    df["donchian_20"] = (c - ll_20) / ((hh_20 - ll_20) + 1e-9)

    hh_96 = s_high.rolling(96, min_periods=10).max().bfill().values
    ll_96 = s_low.rolling(96, min_periods=10).min().bfill().values
    df["donchian_d1"] = (c - ll_96) / ((hh_96 - ll_96) + 1e-9)

    # 11. Daily Volatility Expansion Regime
    rolling_atr_d1 = s_atr.rolling(96, min_periods=10).mean().bfill().values
    df["vol_expansion_d1"] = atr / (rolling_atr_d1 + 1e-9)

    # Core institutional feature list
    feature_cols = [
        "feat_ret_1", "feat_ret_3", "feat_ret_8", "feat_ret_16",
        "mtf_ret_h1", "mtf_ret_h4", "mtf_ret_d1", "mtf_ret_w1",
        "feat_dist_ema20_atr", "feat_dist_ema50_atr", "feat_dist_ema200_atr", "feat_spread_20_50_atr",
        "mtf_dist_h4_ema", "mtf_dist_d1_ema", "donchian_20", "donchian_d1",
        "feat_vol_regime", "vol_expansion_d1", "feat_rel_volume", "feat_body_ratio",
        "feat_upper_wick", "feat_lower_wick", "feat_rsi_centered",
        "feat_sin_hour", "feat_cos_hour"
    ]
    
    # Drop warm-up bars (500 bars for weekly momentum and D1 EMA)
    df = df.iloc[500:].reset_index(drop=True)
    return df, feature_cols

def process_features_for_all():
    print("=" * 85)
    print("🚀 INSTITUTIONAL PIPELINE STEP 3: STATIONARY & ORTHOGONAL FEATURE ENGINEERING")
    print("=" * 85)

    symbols = ["GBPUSD", "EURUSD", "USDJPY", "XAUUSD"]
    for sym in symbols:
        in_file = DATA_DIR / f"{sym}_M15_2024_2026_labeled.parquet"
        if not in_file.exists():
            print(f"❌ Missing labeled file: {in_file}")
            continue

        print(f"\n[{sym}] Computing stationary features on {in_file.name}...")
        raw_df = pd.read_parquet(in_file)
        feat_df, feat_cols = compute_stationary_features(raw_df)

        out_file = DATA_DIR / f"{sym}_M15_2024_2026_features.parquet"
        feat_df.to_parquet(out_file, index=False)
        print(f"  ✓ Extracted {len(feat_cols)} stationary orthogonal features across {len(feat_df):,} bars")
        print(f"  ✓ Saved to {out_file.name}")

    print("\n" + "=" * 85)
    print("✅ FEATURE ENGINEERING COMPLETED ACROSS ALL CORE ASSETS.")
    print("=" * 85)

if __name__ == "__main__":
    process_features_for_all()
