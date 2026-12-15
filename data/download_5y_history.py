"""
MetaTrader 5 Multi-Year Historical Data Downloader (ANT_FOREX)
Paginates backwards through MT5 broker history to retrieve 5 full years of M1, M5, and M15 bars.
Standardizes pip metrics and saves clean Parquet files for institutional ML training.
"""

import os
import sys
import time
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVE_DIR = PROJECT_ROOT / "data" / "historical"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TIMEFRAME_MAP = {
    "D1": mt5.TIMEFRAME_D1,
    "H4": mt5.TIMEFRAME_H4,
    "H1": mt5.TIMEFRAME_H1,
    "M15": mt5.TIMEFRAME_M15,
    "M5": mt5.TIMEFRAME_M5,
    "M1": mt5.TIMEFRAME_M1,
}

SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD"]
CHUNK_SIZE = 50000


def get_pip_multiplier(symbol: str) -> float:
    s = symbol.upper()
    if "XAU" in s or "GOLD" in s:
        return 10.0
    return 100.0 if "JPY" in s else 10000.0


def download_symbol_timeframe(symbol: str, tf_name: str, tf_val: int, years: int = 5) -> pd.DataFrame:
    """Paginates backwards through MT5 history until reaching the target start date."""
    target_start = datetime.now(timezone.utc) - timedelta(days=years * 365)
    print(f"\n========================================================")
    print(f"[{symbol} - {tf_name}] Downloading {years} Years of History (Target: >= {target_start.strftime('%Y-%m-%d')})")
    print(f"========================================================")

    mt5.symbol_select(symbol, True)
    
    # 1. Fetch most recent chunk from current position
    initial_rates = mt5.copy_rates_from_pos(symbol, tf_val, 0, CHUNK_SIZE)
    if initial_rates is None or len(initial_rates) == 0:
        print(f"[ERROR] Failed to fetch initial data for {symbol} ({tf_name}): {mt5.last_error()}")
        return pd.DataFrame()

    all_dfs = []
    df_init = pd.DataFrame(initial_rates)
    all_dfs.append(df_init)
    
    oldest_ts = int(df_init["time"].iloc[0])
    oldest_dt = datetime.fromtimestamp(oldest_ts, tz=timezone.utc)
    print(f"  Chunk 1: {len(df_init):,} bars | Oldest: {oldest_dt.strftime('%Y-%m-%d %H:%M')}")

    chunk_idx = 2
    max_iter = 60  # safety cap

    while oldest_dt > target_start and chunk_idx <= max_iter:
        rates = mt5.copy_rates_from(symbol, tf_val, oldest_ts, CHUNK_SIZE)
        if rates is None or len(rates) == 0:
            print(f"  Reached broker history limit at {oldest_dt.strftime('%Y-%m-%d')}.")
            break

        df_chunk = pd.DataFrame(rates)
        new_oldest_ts = int(df_chunk["time"].iloc[0])
        new_oldest_dt = datetime.fromtimestamp(new_oldest_ts, tz=timezone.utc)

        # Check if broker returned identical or non-advancing data
        if new_oldest_ts >= oldest_ts:
            print(f"  No older bars returned by broker past {oldest_dt.strftime('%Y-%m-%d')}.")
            break

        all_dfs.append(df_chunk)
        oldest_ts = new_oldest_ts
        oldest_dt = new_oldest_dt
        print(f"  Chunk {chunk_idx}: {len(df_chunk):,} bars | Oldest: {oldest_dt.strftime('%Y-%m-%d %H:%M')}")
        chunk_idx += 1
        time.sleep(0.05)  # brief pause

    # Combine, deduplicate, and sort ascending
    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.drop_duplicates(subset=["time"], inplace=True)
    full_df.sort_values(by="time", ascending=True, inplace=True)
    full_df.reset_index(drop=True, inplace=True)

    # Format Datetime
    full_df["time"] = pd.to_datetime(full_df["time"], unit="s", utc=True)
    full_df.rename(columns={"tick_volume": "volume"}, inplace=True)
    full_df = full_df[["time", "open", "high", "low", "close", "volume"]].copy()

    # Engineer Pip Metrics
    pip_mult = get_pip_multiplier(symbol)
    full_df["pip_return"] = full_df["close"].diff() * pip_mult
    full_df["pip_volatility"] = (full_df["high"] - full_df["low"]) * pip_mult
    full_df["hour"] = full_df["time"].dt.hour
    full_df["day_of_week"] = full_df["time"].dt.dayofweek
    full_df.dropna(inplace=True)

    # Save to Parquet
    out_file = SAVE_DIR / f"{symbol}_{tf_name}.parquet"
    full_df.to_parquet(out_file, index=False)
    
    start_str = full_df["time"].iloc[0].strftime("%Y-%m-%d")
    end_str = full_df["time"].iloc[-1].strftime("%Y-%m-%d")
    file_size_mb = out_file.stat().st_size / (1024 * 1024)
    print(f"[SUCCESS] Saved {len(full_df):,} bars to {out_file.name} ({file_size_mb:.2f} MB)")
    print(f"   Span: {start_str} to {end_str} ({len(full_df):,} bars)\n")

    return full_df


def run_full_download(symbols=None, timeframes=None, years: int = 5):
    if not mt5.initialize():
        print(f"[ERROR] Failed to connect to MetaTrader 5: {mt5.last_error()}")
        return

    syms = symbols if symbols else SYMBOLS
    tfs = timeframes if timeframes else ["M15", "M5", "M1"]

    print(f"\n[START] Starting Multi-Year Historical Data Pipeline")
    print(f"   Symbols: {syms}")
    print(f"   Timeframes: {tfs}")
    print(f"   Target Horizon: {years} Years")

    start_t = time.time()
    for sym in syms:
        for tf in tfs:
            if tf in TIMEFRAME_MAP:
                download_symbol_timeframe(sym, tf, TIMEFRAME_MAP[tf], years=years)

    elapsed = time.time() - start_t
    mt5.shutdown()
    print(f"\n[DONE] 5-Year Data Download Complete! Total Time: {elapsed:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download 5 years of historical MT5 data")
    parser.add_argument("--symbols", type=str, default="EURUSD,GBPUSD,USDJPY,AUDUSD", help="Comma-separated symbols")
    parser.add_argument("--timeframes", type=str, default="M15,M5,M1", help="Comma-separated timeframes")
    parser.add_argument("--years", type=int, default=5, help="Number of years of history")
    args = parser.parse_args()

    symbols_list = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    tfs_list = [t.strip().upper() for t in args.timeframes.split(",") if t.strip()]

    run_full_download(symbols=symbols_list, timeframes=tfs_list, years=args.years)
