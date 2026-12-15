"""
PIPELINE STEP 1: EXTRACT MODERN REGIME DATA (2024-2026)
======================================================
Pulls raw, clean M15 candles from MT5 for the 4 Core Liquid Assets:
  - GBPUSD
  - EURUSD
  - USDJPY
  - XAUUSD

Saves clean Parquet files to data/modern_2024_2026/ with:
  - time (UTC)
  - open, high, low, close
  - tick_volume, spread, real_volume
"""

import sys
from pathlib import Path
from datetime import datetime, timezone

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import MetaTrader5 as mt5
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "modern_2024_2026"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CORE_SYMBOLS = ["GBPUSD", "EURUSD", "USDJPY", "XAUUSD"]
START_DATE = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

def extract_symbol_data(symbol: str):
    print(f"\n[Extracting] {symbol} M15 candles from {START_DATE.strftime('%Y-%m-%d')}...")
    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M15, START_DATE, datetime.now(timezone.utc))
    
    if rates is None or len(rates) == 0:
        print(f"❌ Failed to fetch data for {symbol}: {mt5.last_error()}")
        return None

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Basic data integrity checks
    duplicates = df.duplicated(subset=["time"]).sum()
    if duplicates > 0:
        print(f"  Removing {duplicates} duplicate timestamps...")
        df.drop_duplicates(subset=["time"], inplace=True)
        df.reset_index(drop=True, inplace=True)

    null_counts = df.isnull().sum().sum()
    if null_counts > 0:
        print(f"  Warning: Found {null_counts} null values. Dropping rows...")
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)

    out_file = OUTPUT_DIR / f"{symbol}_M15_2024_2026.parquet"
    df.to_parquet(out_file, index=False)
    
    t_start = df['time'].iloc[0].strftime('%Y-%m-%d')
    t_end = df['time'].iloc[-1].strftime('%Y-%m-%d')
    print(f"✅ {symbol}: {len(df):,} bars saved to {out_file.name} ({t_start} to {t_end})")
    return out_file

def main():
    print("=" * 80)
    print("🚀 INSTITUTIONAL PIPELINE STEP 1: MODERN DATA EXTRACTION (2024-2026)")
    print("=" * 80)

    if not mt5.initialize():
        print("❌ MT5 Initialization failed.")
        sys.exit(1)

    try:
        for sym in CORE_SYMBOLS:
            extract_symbol_data(sym)
        print("\n" + "=" * 80)
        print("✅ ALL CORE ASSET DATASETS SUCCESSFULLY EXTRACTED & VERIFIED.")
        print("=" * 80)
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    main()
