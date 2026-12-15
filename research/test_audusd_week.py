"""
Test AUDUSD weekly simulation.
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import joblib
import pickle

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet")
df["time"] = pd.to_datetime(df["time"], utc=True)
week_df = df[(df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)].copy().reset_index(drop=True)
print(f"AUDUSD week bars: {len(week_df)} from {week_df['time'].iloc[0]} to {week_df['time'].iloc[-1]}")
print("Columns sample:", [c for c in week_df.columns if 'p_' in c or 'm1' in c or 'sm' in c or 'atr' in c][:15])
