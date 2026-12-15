"""
H1 Strategy Data Pipeline (EUR/USD)
Extracts maximum historical H1 bars from MetaTrader 5, standardizes pip metrics,
and saves partitioned/cached Parquet datasets.
"""

import os
import sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import MetaTrader5 as mt5

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
H1_DIR = Path(__file__).resolve().parent
DATA_DIR = H1_DIR / "data"
MODELS_DIR = H1_DIR / "models"
RESULTS_DIR = H1_DIR / "results"

for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SHARED_HIST_DIR = PROJECT_ROOT / "data" / "historical"
SHARED_HIST_DIR.mkdir(parents=True, exist_ok=True)

SYMBOL = "EURUSD"
TIMEFRAME = mt5.TIMEFRAME_H1
PIP_MULT = 10000.0
MAX_POSSIBLE_BARS = 60000  # MT5 terminal contiguous max


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Computes Average True Range in pips."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = (high - low) * PIP_MULT
    tr2 = (high - prev_close).abs() * PIP_MULT
    tr3 = (low - prev_close).abs() * PIP_MULT
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(15.0)


def download_max_h1_data(symbol: str = "EURUSD", max_count: int = MAX_POSSIBLE_BARS) -> pd.DataFrame:
    """Fetches maximum available H1 bars directly from local MT5 broker."""
    print(f"\n========================================================")
    print(f"📥 [H1 DATA PIPELINE] Downloading Maximum H1 History for {symbol}")
    print(f"========================================================")

    if not mt5.initialize():
        error = mt5.last_error()
        print(f"❌ Failed to connect to MetaTrader 5: {error}")
        # Try loading existing shared parquet if MT5 is unavailable
        shared_file = SHARED_HIST_DIR / f"{symbol}_H1.parquet"
        if shared_file.exists():
            print(f"⚠️ Falling back to existing shared historical file: {shared_file.name}")
            return pd.read_parquet(shared_file)
        raise RuntimeError(f"Cannot initialize MT5 and no existing dataset found: {error}")

    mt5.symbol_select(symbol, True)
    
    # Binary search or decrement to find the absolute maximum contiguous chunk
    rates = None
    counts_to_try = [60000, 59500, 59000, 58000, 55000, 50000]
    for cnt in counts_to_try:
        print(f"   Attempting to copy {cnt:,} H1 bars...")
        r = mt5.copy_rates_from_pos(symbol, TIMEFRAME, 0, cnt)
        if r is not None and len(r) > 0:
            rates = r
            print(f"   ✅ Successfully retrieved {len(rates):,} contiguous H1 bars!")
            break

    mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise RuntimeError(f"Failed to fetch H1 rates from MT5 broker.")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    df = df[["time", "open", "high", "low", "close", "volume"]].copy()

    # Engineer baseline pip metrics
    df["pip_return"] = df["close"].diff() * PIP_MULT
    df["pip_volatility"] = (df["high"] - df["low"]) * PIP_MULT
    df["atr_14"] = compute_atr(df, period=14)
    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Save to both h1_strategy/data and data/historical
    local_path = DATA_DIR / f"{symbol}_H1.parquet"
    shared_path = SHARED_HIST_DIR / f"{symbol}_H1.parquet"
    df.to_parquet(local_path, index=False)
    df.to_parquet(shared_path, index=False)

    print(f"\n✅ [DATA READY] Saved {len(df):,} H1 candles to:")
    print(f"   -> Local:  {local_path}")
    print(f"   -> Shared: {shared_path}")
    print(f"   Date Span: {df['time'].iloc[0].strftime('%Y-%m-%d %H:%M UTC')} to {df['time'].iloc[-1].strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"   Total Span: {(df['time'].iloc[-1] - df['time'].iloc[0]).days / 365.25:.1f} Years")
    print(f"   Average H1 ATR: {df['atr_14'].mean():.2f} pips")
    print(f"========================================================\n")

    return df


if __name__ == "__main__":
    download_max_h1_data()
