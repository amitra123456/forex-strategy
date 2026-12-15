import sys
from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import load_candles
from analysis.simulation_engine import run_forex_simulation

print("Testing Champion Model on AUD/NZD across production simulation engine:")

for dr in ["Last 1 Year", "Full History (4 Years)"]:
    df = load_candles(symbol="AUDNZD", timeframe_str="M15", date_range=dr)
    trades_df, eq_series, metrics = run_forex_simulation(
        df=df,
        symbol="AUDNZD",
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=1.8,
        tp_atr_mult=2.2,
        sl_pips=15.0,
        tp_pips=30.0,
        max_hold_bars=16,
        filter_chop=False,
        filter_smc=False,
        session_allowed=[(0, 24)],
        spread_pips=1.2,
        lot_size=0.20,
        engine_mode="LightGBM ML Conviction",
        enable_breakeven=False,
        enable_trailing=False,
        use_meta_model=False,
        use_model3_gate=False,
        long_thresh=0.55,
        short_thresh=0.45,
        timeframe="M15",
        enable_midpoint_check=False,
        block_rollover=True,
        long_slope_mode="Off",
        short_slope_mode="Off"
    )
    print(f"\n================ {dr} ================")
    print(f"Candles: {len(df):,}")
    print(f"Total Trades: {metrics.get('trades', 0):,}")
    print(f"Win Rate: {metrics.get('win_rate_pct', 0):.2f}%")
    print(f"Profit Factor: {metrics.get('profit_factor', 0):.2f}")
    print(f"Total Pips: {metrics.get('total_pips', 0):+,.1f}")
    print(f"Net Return %: {metrics.get('net_return_pct', 0):.2f}%")
    print(f"Max DD %: {metrics.get('max_dd_pct', 0):.2f}%")
    if trades_df is not None and len(trades_df) > 0:
        print("Exit Reasons:")
        print(trades_df["reason"].value_counts().to_string())
