"""
Monthly Comparative Backtest: Baseline vs. Genetic Algorithm Champion for EUR/USD M15
Analyzes month-by-month performance across the last 12 to 24 months.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation

# 1. Load Data (Last 12 Months & Full History)
df = load_candles("EURUSD", timeframe_str="M15", date_range="1 Year")
if len(df) < 5000:
    df = load_candles("EURUSD", timeframe_str="M15", date_range="All History").tail(25000).copy()

df["time"] = pd.to_datetime(df["time"], utc=True)
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Loaded {len(df):,} candles from {df['time'].min().strftime('%Y-%m-%d')} to {df['time'].max().strftime('%Y-%m-%d')}")

# Current Baseline Parameters from DB
base_db = get_pair_parameters("EURUSD")
baseline_params = dict(
    df=df,
    symbol="EURUSD",
    target_mode=base_db.get("target_mode", "Dynamic ATR Multipliers"),
    sl_atr_mult=float(base_db.get("sl_atr_mult", 1.5)),
    tp_atr_mult=float(base_db.get("tp_atr_mult", 3.0)),
    sl_pips=float(base_db.get("sl_pips", 15.0)),
    tp_pips=float(base_db.get("tp_pips", 30.0)),
    max_hold_bars=int(base_db.get("max_hold_bars", 12)),
    filter_chop=bool(base_db.get("filter_chop", True)),
    filter_smc=bool(base_db.get("filter_smc", False)),
    spread_pips=0.8,
    lot_size=0.20,
    capital=100000.0,
    engine_mode="LightGBM ML Conviction",
    long_thresh=float(base_db.get("long_thresh", 0.53)),
    short_thresh=float(base_db.get("short_thresh", 0.47)),
    enable_breakeven=bool(base_db.get("enable_breakeven", True)),
    breakeven_trigger_pips=float(base_db.get("breakeven_trigger_pips", 10.0)),
    use_meta_model=True,
    meta_threshold=float(base_db.get("meta_threshold", 0.08)),
    use_model3_gate=True,
    model3_threshold=float(base_db.get("model3_threshold", 0.50)),
    timeframe="M15"
)

# Genetic Algorithm Champion Parameters (Balanced Mode - Decoupled Architecture)
ga_balanced_params = dict(
    df=df,
    symbol="EURUSD",
    target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=3.99,
    tp_atr_mult=6.00,
    sl_pips=18.0,
    tp_pips=36.0,
    max_hold_bars=23,
    filter_chop=True,
    filter_smc=False,
    spread_pips=0.8,
    lot_size=0.20,
    capital=100000.0,
    engine_mode="LightGBM ML Conviction",
    long_thresh=0.631,
    short_thresh=0.363,
    enable_breakeven=False,
    breakeven_trigger_pips=9.2,
    use_meta_model=True,
    meta_threshold=0.435,
    use_model3_gate=True,
    model3_threshold=0.476,
    timeframe="M15"
)

# Sniper GA Champion Parameters (Ultra-Conservative Mode)
ga_sniper_params = dict(
    df=df,
    symbol="EURUSD",
    target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=3.10,
    tp_atr_mult=3.00,
    sl_pips=18.0,
    tp_pips=36.0,
    max_hold_bars=6,
    filter_chop=True,
    filter_smc=False,
    spread_pips=0.8,
    lot_size=0.20,
    capital=100000.0,
    engine_mode="LightGBM ML Conviction",
    long_thresh=0.643,
    short_thresh=0.477,
    enable_breakeven=True,
    breakeven_trigger_pips=7.5,
    use_meta_model=True,
    meta_threshold=0.459,
    use_model3_gate=True,
    model3_threshold=0.583,
    timeframe="M15"
)

# 2. Run Simulations
print("\nRunning Baseline Simulation...")
t_base, eq_base, m_base = run_forex_simulation(**baseline_params)

print("Running Balanced GA Simulation...")
t_bal, eq_bal, m_bal = run_forex_simulation(**ga_balanced_params)

print("Running Sniper GA Simulation...")
t_snp, eq_snp, m_snp = run_forex_simulation(**ga_sniper_params)

# 3. Process Monthly Breakdown
def get_monthly_stats(trades_df):
    if trades_df.empty:
        return {}
    tdf = trades_df.copy()
    tdf["month"] = pd.to_datetime(tdf["entry_time"], utc=True).dt.to_period("M").astype(str)
    
    monthly = {}
    for month, group in tdf.groupby("month"):
        n_trades = len(group)
        wins = (group["pips"] > 0).sum()
        wr = (wins / n_trades * 100.0) if n_trades > 0 else 0.0
        gross_w = group.loc[group["pips"] > 0, "pips"].sum()
        gross_l = abs(group.loc[group["pips"] <= 0, "pips"].sum())
        pf = (gross_w / gross_l) if gross_l > 0 else (25.0 if gross_w > 0 else 0.0)
        net_pips = group["pips"].sum()
        net_pnl = group["pnl"].sum()
        
        monthly[month] = {
            "trades": n_trades,
            "wins": wins,
            "win_rate": wr,
            "pf": pf,
            "pips": net_pips,
            "pnl": net_pnl
        }
    return monthly

base_monthly = get_monthly_stats(t_base)
bal_monthly = get_monthly_stats(t_bal)
snp_monthly = get_monthly_stats(t_snp)

all_months = sorted(list(set(list(base_monthly.keys()) + list(bal_monthly.keys()))))

print("\n" + "=" * 125)
print(f"📊 MONTH-BY-MONTH COMPARISON: EUR/USD M15 (BASELINE vs. BALANCED GA CHAMPION)")
print("=" * 125)
header = (
    f"{'Month':<10} | "
    f"{'Base Tr':<8} {'Base WR':<9} {'Base PF':<8} {'Base Pips':<11} | "
    f"{'Bal Tr':<7} {'Bal WR':<9} {'Bal PF':<8} {'Bal Pips':<11} | "
    f"{'Delta Pips':<11} {'Status'}"
)
print(header)
print("-" * 125)

total_base_trades = 0
total_base_pips = 0.0
total_bal_trades = 0
total_bal_pips = 0.0

for m in all_months:
    b = base_monthly.get(m, {"trades": 0, "win_rate": 0.0, "pf": 0.0, "pips": 0.0})
    g = bal_monthly.get(m, {"trades": 0, "win_rate": 0.0, "pf": 0.0, "pips": 0.0})
    
    total_base_trades += b["trades"]
    total_base_pips += b["pips"]
    total_bal_trades += g["trades"]
    total_bal_pips += g["pips"]
    
    delta_pips = g["pips"] - b["pips"]
    status = "GA Ahead" if delta_pips >= 0 else "Base Ahead"
    if g["trades"] == 0 and b["trades"] == 0:
        status = "No Activity"
    elif g["win_rate"] == 100.0:
        status = "⭐ 100% Win Month"

    row = (
        f"{m:<10} | "
        f"{b['trades']:<8d} {b['win_rate']:6.1f}%   {b['pf']:6.2f}  {b['pips']:+8.1f}p    | "
        f"{g['trades']:<7d} {g['win_rate']:6.1f}%   {g['pf']:6.2f}  {g['pips']:+8.1f}p    | "
        f"{delta_pips:+9.1f}p   {status}"
    )
    print(row)

print("=" * 125)
print(f"{'TOTAL':<10} | {total_base_trades:<8d} {m_base['win_rate_pct']:6.1f}%   {m_base['profit_factor']:6.2f}  {total_base_pips:+8.1f}p    | {total_bal_trades:<7d} {m_bal['win_rate_pct']:6.1f}%   {m_bal['profit_factor']:6.2f}  {total_bal_pips:+8.1f}p    | {total_bal_pips - total_base_pips:+9.1f}p")
print("=" * 125)

print("\n" + "=" * 80)
print("🏆 THREE-WAY BENCHMARK SUMMARY (1-YEAR EUR/USD M15)")
print("=" * 80)
print(f"{'Strategy Architecture':<30} | {'Trades':<8} | {'Win Rate':<10} | {'Profit Factor':<14} | {'Total Pips'}")
print("-" * 80)
print(f"{'1. Production Baseline':<30} | {total_base_trades:<8d} | {m_base['win_rate_pct']:6.2f}%    | {m_base['profit_factor']:6.2f}         | {total_base_pips:+9.1f}p")
print(f"{'2. Balanced GA Champion':<30} | {total_bal_trades:<8d} | {m_bal['win_rate_pct']:6.2f}%    | {m_bal['profit_factor']:6.2f}         | {total_bal_pips:+9.1f}p")
print(f"{'3. Sniper GA Champion':<30} | {len(t_snp):<8d} | {m_snp['win_rate_pct']:6.2f}%    | {m_snp['profit_factor']:6.2f}         | {m_snp['total_pips']:+9.1f}p")
print("=" * 80 + "\n")

