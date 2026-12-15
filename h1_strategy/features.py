"""
H1 Strategy Feature Engineering Engine (EUR/USD)
Extracts multi-horizon returns, trend deviation, volatility envelopes,
candle microstructure, cyclical session regimes, and macro leading drivers.
"""

import sys
from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.macro_data_loader import align_macro_features

PIP_MULT = 10000.0


def build_h1_features(df_h1: pd.DataFrame, include_macro: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    """
    Constructs comprehensive feature matrix tailored for H1 candles.
    
    Parameters:
    -----------
    df_h1 : pd.DataFrame with ['time', 'open', 'high', 'low', 'close', 'volume']
    include_macro : bool, whether to merge macro leading indicators
    
    Returns:
    --------
    Tuple[pd.DataFrame, List[str]]: Feature matrix and list of feature column names.
    """
    df = df_h1.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if include_macro:
        df = align_macro_features(df, "EURUSD")

    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    feat = pd.DataFrame(index=df.index)

    # 1. Multi-Horizon Price Returns
    feat["ret_1h"] = close.pct_change(1)
    feat["ret_3h"] = close.pct_change(3)
    feat["ret_6h"] = close.pct_change(6)
    feat["ret_12h"] = close.pct_change(12)
    feat["ret_24h"] = close.pct_change(24)

    # 2. Moving Average Trend Alignment & Distance
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    feat["dist_ema20"] = (close / ema20) - 1.0
    feat["dist_ema50"] = (close / ema50) - 1.0
    feat["dist_ema200"] = (close / ema200) - 1.0
    feat["ema_spread_20_50"] = (ema20 / ema50) - 1.0
    feat["ema_spread_50_200"] = (ema50 / ema200) - 1.0

    # 3. Oscillators & Mean-Reversion Signals
    # RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    feat["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    feat["rsi_diff_6h"] = feat["rsi_14"].diff(6)

    # Bollinger Bands (20, 2.0)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    feat["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)
    feat["bb_bandwidth"] = (bb_upper - bb_lower) / (bb_mid + 1e-8)

    # Stochastic %K (14)
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    feat["stoch_k_14"] = (close - low_14) / (high_14 - low_14 + 1e-8) * 100.0

    # 4. Volatility & Candle Anatomy
    candle_range = (high - low) + 1e-6
    feat["atr_pct"] = (candle_range / close).rolling(14).mean()
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1.0)
    feat["candle_body_ratio"] = (close - open_p).abs() / candle_range
    feat["upper_wick_ratio"] = (high - np.maximum(open_p, close)) / candle_range
    feat["lower_wick_ratio"] = (np.minimum(open_p, close) - low) / candle_range

    # 5. Session Cyclicality & Temporal Features
    hours = df["time"].dt.hour
    feat["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    feat["day_of_week"] = df["time"].dt.dayofweek
    feat["is_london"] = hours.between(7, 15).astype(int)
    feat["is_ny"] = hours.between(12, 20).astype(int)
    feat["is_overlap"] = hours.between(12, 16).astype(int)
    feat["is_asian"] = hours.between(0, 6).astype(int)

    # 6. Global Macro Leading Drivers
    macro_cols = [
        "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d",
        "vix_diff_1d", "gold_ret_1d", "risk_sentiment"
    ]
    for col in macro_cols:
        feat[col] = df.get(col, 0.0)

    # Clean NaNs resulting from rolling warm-up windows
    feat.fillna(0.0, inplace=True)
    feature_cols = [c for c in feat.columns]

    return feat, feature_cols


if __name__ == "__main__":
    from data_pipeline import DATA_DIR
    parquet_path = DATA_DIR / "EURUSD_H1.parquet"
    if parquet_path.exists():
        df_raw = pd.read_parquet(parquet_path)
        X, cols = build_h1_features(df_raw)
        print(f"Generated {len(cols)} H1 features across {len(X):,} rows.")
        print(f"Feature List: {cols}")
    else:
        print("Data file not found. Run data_pipeline.py first.")
