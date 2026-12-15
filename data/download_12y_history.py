"""
12-Year M15 Historical Candle Data Downloader (ANT_FOREX)
=========================================================
Downloads 12 full years (2014 to 2026, ~315,000 M15 bars per pair) of institutional-grade,
tick-aggregated candle data from Dukascopy Swiss ECN feed via dukascopy-node.

Features:
- High-speed batching (-bs 30 -bp 100)
- Automatic timestamp parsing and deduplication
- Outputs clean Parquet (.parquet) and CSV (.csv) for all 8 core pairs
- Provides a comprehensive summary audit upon completion

Usage:
  python data/download_12y_history.py --all
  python data/download_12y_history.py --symbol EURUSD
"""

import sys
import os
import subprocess
import argparse
import time
from pathlib import Path
from datetime import datetime

# UTF-8 output support
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "historical_12y"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCAD", "AUDUSD", "EURJPY", "GBPJPY", "XAUUSD"]

def download_12y_pair(symbol: str, from_year: int = 2014, to_year: int = 2026):
    norm_sym = symbol.lower().replace("/", "").replace("_", "")
    from_date = f"{from_year}-01-01"
    to_date = f"{to_year}-10-06"

    print("\n" + "=" * 80, flush=True)
    print(f"📥 DOWNLOADING 12-YEAR M15 DATA: {symbol.upper()} ({from_date} to {to_date})", flush=True)
    print("=" * 80, flush=True)

    temp_dir = OUTPUT_DIR / f"temp_{norm_sym}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # High-speed command with optimized batch size and 100ms pause
    cmd = [
        "npx", "dukascopy-node",
        "-i", norm_sym,
        "-from", from_date,
        "-to", to_date,
        "-t", "m15",
        "-p", "bid",
        "-v",
        "-f", "csv",
        "-bs", "30",
        "-bp", "100",
        "-r", "3",
        "--no-fail-after-retries",
        "-dir", str(temp_dir)
    ]

    print(f"Starting Dukascopy download stream for {symbol.upper()}...", flush=True)
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    # Locate generated CSV file
    csv_files = list(temp_dir.glob("*.csv"))
    if not csv_files:
        print(f"[ERROR] Failed to download data for {symbol}:\n{proc.stderr}\n{proc.stdout}", flush=True)
        return None

    csv_file = csv_files[0]
    raw_size_mb = csv_file.stat().st_size / (1024 * 1024)
    elapsed = time.time() - t0
    print(f"Download complete in {elapsed:.1f}s: {csv_file.name} ({raw_size_mb:.2f} MB)", flush=True)

    # Clean, convert timestamps, and save to Parquet & CSV
    print(f"Formatting {symbol.upper()} and generating compact Parquet...", flush=True)
    df = pd.read_csv(csv_file)
    
    # Dukascopy timestamp is epoch milliseconds
    df["time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[["time", "open", "high", "low", "close", "volume"]].copy()
    df.sort_values("time", inplace=True)
    df.drop_duplicates(subset=["time"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Save to Parquet and CSV
    parquet_out = OUTPUT_DIR / f"{symbol.upper()}_M15_12Y_{from_year}_{to_year}.parquet"
    csv_out = OUTPUT_DIR / f"{symbol.upper()}_M15_12Y_{from_year}_{to_year}.csv"
    
    df.to_parquet(parquet_out, index=False)
    df.to_csv(csv_out, index=False)

    # Clean up temp directory
    try:
        csv_file.unlink()
        temp_dir.rmdir()
    except Exception:
        pass

    span_start = df["time"].iloc[0].strftime("%Y-%m-%d")
    span_end = df["time"].iloc[-1].strftime("%Y-%m-%d")
    p_size_mb = parquet_out.stat().st_size / (1024 * 1024)
    c_size_mb = csv_out.stat().st_size / (1024 * 1024)

    print(f"✅ SUCCESS: {symbol.upper()} 12-Year Dataset Ready:")
    print(f"   - Bars Count: {len(df):,} M15 bars")
    print(f"   - Date Span:  {span_start} to {span_end}")
    print(f"   - Parquet:    {parquet_out.name} ({p_size_mb:.2f} MB)")
    print(f"   - CSV:        {csv_out.name} ({c_size_mb:.2f} MB)", flush=True)

    return {
        "symbol": symbol.upper(),
        "bars": len(df),
        "span": f"{span_start} to {span_end}",
        "parquet_mb": p_size_mb,
        "csv_mb": c_size_mb,
        "elapsed_sec": round(elapsed, 1)
    }

def main():
    parser = argparse.ArgumentParser(description="Download 12-Year M15 Candle Data")
    parser.add_argument("--symbol", type=str, default="", help="Single pair to download (e.g. EURUSD)")
    parser.add_argument("--all", action="store_true", help="Download all 8 core pairs")
    parser.add_argument("--from-year", type=int, default=2014, help="Starting year (default: 2014)")
    parser.add_argument("--to-year", type=int, default=2026, help="Ending year (default: 2026)")
    args = parser.parse_args()

    targets = SUPPORTED_PAIRS if (args.all or not args.symbol) else [args.symbol.upper()]

    print("\n" + "#" * 80)
    print(f"🚀 INITIATING 12-YEAR M15 DATASET DOWNLOAD ({args.from_year} - {args.to_year})")
    print(f"Target Pairs ({len(targets)}): {', '.join(targets)}")
    print(f"Output Directory: {OUTPUT_DIR.resolve()}")
    print("#" * 80 + "\n", flush=True)

    summary_records = []
    total_t0 = time.time()

    for idx, sym in enumerate(targets, 1):
        print(f"\n>>> Processing Pair [{idx}/{len(targets)}]: {sym} ...", flush=True)
        rec = download_12y_pair(sym, args.from_year, args.to_year)
        if rec:
            summary_records.append(rec)

    total_time = time.time() - total_t0
    print("\n" + "=" * 80)
    print("📊 12-YEAR HISTORICAL DATA DOWNLOAD SUMMARY")
    print("=" * 80)
    if summary_records:
        df_sum = pd.DataFrame(summary_records)
        print(df_sum.to_string(index=False))
        total_bars = sum(r['bars'] for r in summary_records)
        total_parquet = sum(r['parquet_mb'] for r in summary_records)
        print(f"\nTotal Bars Acquired: {total_bars:,} across {len(summary_records)} pairs")
        print(f"Total Disk Usage:    {total_parquet:.1f} MB (Parquet)")
        print(f"Total Elapsed Time:  {total_time/60:.1f} minutes")
    print("=" * 80 + "\n", flush=True)

if __name__ == "__main__":
    main()
