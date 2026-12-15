"""
Test signal generation and simulation for AUDUSD, USDCAD, and EURJPY for the last week.
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
sys.path.insert(0, str(PROJECT_ROOT))

import MetaTrader5 as mt5
import pandas as pd
import numpy as np

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")
WARMUP_START = pd.Timestamp("2026-09-15 00:00:00", tz="UTC")

if not mt5.initialize():
    print("Failed to initialize MT5")
    sys.exit(1)

for sym in ["AUDUSD", "USDCAD", "EURJPY"]:
    rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
    if rates is None or len(rates) == 0:
        print(f"Error fetching {sym}")
    else:
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
        week_df = df[(df['time'] >= START_WEEK) & (df['time'] <= END_WEEK)]
        print(f"{sym}: Total bars={len(df)}, Week bars={len(week_df)}, First={week_df['time'].iloc[0]}, Last={week_df['time'].iloc[-1]}")

mt5.shutdown()
