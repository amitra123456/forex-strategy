"""
Multi-Pair Portfolio Data Harness (Brand New Strategy Lab)
Handles loading, timestamp synchronization, and pip conversions for the 8 core Forex pairs.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PAIRS_8 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY", "AUDJPY"]
PAIRS_LIQUID_7 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY"]

PIP_MULTIPLIERS = {
    "EURUSD": 10000.0,
    "GBPUSD": 10000.0,
    "USDJPY": 100.0,
    "AUDUSD": 10000.0,
    "USDCAD": 10000.0,
    "EURJPY": 100.0,
    "GBPJPY": 100.0,
    "AUDJPY": 100.0,
    "NZDUSD": 10000.0,
    "AUDNZD": 10000.0,
    "EURGBP": 10000.0,
}

REALISTIC_SPREADS = {
    "EURUSD": 0.8,
    "GBPUSD": 1.2,
    "USDJPY": 1.0,
    "AUDUSD": 1.0,
    "USDCAD": 1.2,
    "EURJPY": 1.5,
    "GBPJPY": 2.0,
    "AUDJPY": 1.3,
    "NZDUSD": 1.2,
    "AUDNZD": 2.8,
    "EURGBP": 1.8,
}


def load_pair_data(symbol: str, timeframe: str = "M15") -> pd.DataFrame:
    """Loads cleaned historical parquet data for a single pair."""
    p_path = PROJECT_ROOT / "data" / "historical" / f"{symbol}_{timeframe}.parquet"
    if not p_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {p_path}")
    
    df = pd.read_parquet(p_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.drop_duplicates(subset=["time"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    # Compute True Range and ATR (14-period)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_series = pd.Series(index=df.index[1:], data=tr).rolling(14).mean()
    df["atr_pips"] = (atr_series * pip_mult).bfill()
    
    # Time properties
    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute
    df["day_of_week"] = df["time"].dt.dayofweek
    df["date"] = df["time"].dt.date
    
    return df


def load_all_8_pairs(timeframe: str = "M15", start_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Loads all 8 pairs and optionally filters from start_date."""
    datasets = {}
    for sym in PAIRS_8:
        df = load_pair_data(sym, timeframe=timeframe)
        if start_date:
            df = df[df["time"] >= pd.to_datetime(start_date, utc=True)].reset_index(drop=True)
        datasets[sym] = df
        print(f"Loaded {sym} ({timeframe}): {len(df):,} bars from {df['time'].iloc[0].date()} to {df['time'].iloc[-1].date()}")
    return datasets


if __name__ == "__main__":
    dfs = load_all_8_pairs("M15")
    print(f"Successfully loaded all {len(dfs)} pairs.")
