import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import load_candles
from analysis.simulation_engine import run_forex_simulation, compute_ml_probabilities
from research.audnzd_alpha_redesign.evaluator import fast_audnzd_simulation

df = load_candles(symbol="AUDNZD", timeframe_str="M15", date_range="Last 1 Year")
probs = compute_ml_probabilities(df, symbol="AUDNZD", timeframe="M15")

print(f"Candles: {len(df)}")
print(f"Probabilities: len={len(probs)}, min={probs.min():.3f}, max={probs.max():.3f}")

# 1. Fast Simulation
fast_res = fast_audnzd_simulation(
    df=df,
    probs=probs,
    long_thresh=0.55,
    short_thresh=0.45,
    tp_atr_mult=2.2,
    sl_atr_mult=1.8,
    max_hold_bars=16,
    spread_pips=1.2,
    lot_size=0.20,
    block_rollover=True
)
print("\n--- FAST AUDNZD SIMULATION ---")
for k, v in fast_res.items():
    print(f"  {k}: {v}")

# 2. Production Simulation
prod_trades, _, prod_metrics = run_forex_simulation(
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
print("\n--- PRODUCTION SIMULATION ---")
for k in ["trades", "win_rate_pct", "profit_factor", "total_pips", "net_return_pct", "max_dd_pct"]:
    print(f"  {k}: {prod_metrics.get(k)}")

print("\nProduction trades head(5):")
print(prod_trades[["entry_time", "direction", "entry_price", "exit_price", "pips", "reason", "bars_held"]].head(5))
