import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import MetaTrader5 as mt5

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVE_DIR = PROJECT_ROOT / "data" / "historical"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SYMBOL = "GBPJPY"
TIMEFRAMES = {
    "D1": (mt5.TIMEFRAME_D1, 10),      # 10 years
    "H4": (mt5.TIMEFRAME_H4, 10),      # 10 years
    "H1": (mt5.TIMEFRAME_H1, 8),       # 8 years
    "M15": (mt5.TIMEFRAME_M15, 5),     # 5 years
    "M5": (mt5.TIMEFRAME_M5, 3),       # 3 years
    "M1": (mt5.TIMEFRAME_M1, 1),       # 1 year
}

CHUNK_SIZE = 40000

def download_timeframe(tf_name, tf_val, years):
    print("=" * 70)
    target_start = datetime.now(timezone.utc) - timedelta(days=int(years * 365.25))
    print(f"Downloading GBPJPY {tf_name} (Target: >= {target_start.strftime('%Y-%m-%d')})...")
    
    now = datetime.now(timezone.utc)
    all_chunks = []
    
    cur_time = now
    chunk_idx = 1
    max_chunks = 40
    
    while chunk_idx <= max_chunks:
        rates = mt5.copy_rates_from(SYMBOL, tf_val, cur_time, CHUNK_SIZE)
        if rates is None or len(rates) == 0:
            print(f"  No more bars available at chunk {chunk_idx}.")
            break
            
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        t_oldest = df["time"].iloc[0]
        
        all_chunks.append(df)
        print(f"  Chunk {chunk_idx}: {len(df):,} bars | Oldest: {t_oldest.strftime('%Y-%m-%d %H:%M')}")
        
        if t_oldest <= target_start:
            print(f"  Reached target start date {target_start.strftime('%Y-%m-%d')}.")
            break
            
        # Check if advance is stalled
        oldest_ts = int(df["time"].iloc[0].timestamp())
        if chunk_idx > 1 and oldest_ts >= prev_ts:
            print("  No further historical bars returned by broker.")
            break
            
        prev_ts = oldest_ts
        cur_time = t_oldest
        chunk_idx += 1
        time.sleep(0.05)
        
    if not all_chunks:
        print(f"[WARNING] No data downloaded for {tf_name}")
        return
        
    full_df = pd.concat(all_chunks, ignore_index=True)
    full_df.drop_duplicates(subset=["time"], inplace=True)
    
    # Check if existing parquet exists to merge with
    pq_path = SAVE_DIR / f"GBPJPY_{tf_name}.parquet"
    if pq_path.exists():
        try:
            df_old = pd.read_parquet(pq_path)
            if "time" in df_old.columns:
                df_old["time"] = pd.to_datetime(df_old["time"], utc=True)
                full_df = pd.concat([df_old, full_df], ignore_index=True)
                full_df.drop_duplicates(subset=["time"], inplace=True)
        except Exception as e:
            print(f"  Could not merge with existing parquet: {e}")
            
    full_df.sort_values(by="time", ascending=True, inplace=True)
    full_df.reset_index(drop=True, inplace=True)
    
    if "tick_volume" in full_df.columns and "volume" not in full_df.columns:
        full_df.rename(columns={"tick_volume": "volume"}, inplace=True)
    cols = [c for c in ["time", "open", "high", "low", "close", "volume", "spread"] if c in full_df.columns]
    full_df = full_df[cols]
    
    full_df.to_parquet(pq_path, compression="snappy", index=False)
    print(f"✅ Saved {len(full_df):,} bars to {pq_path} ({full_df['time'].iloc[0]} to {full_df['time'].iloc[-1]})")

def main():
    if not mt5.initialize():
        print("Failed to initialize MT5")
        sys.exit(1)
        
    mt5.symbol_select(SYMBOL, True)
    info = mt5.symbol_info(SYMBOL)
    print(f"Connected to MT5. Symbol: {SYMBOL} | Spread: {info.spread} | Digits: {info.digits}")
    
    for tf_name, (tf_val, years) in TIMEFRAMES.items():
        download_timeframe(tf_name, tf_val, years)
        
    mt5.shutdown()
    print("\nGBPJPY Historical Data Download Complete!")

if __name__ == "__main__":
    main()
