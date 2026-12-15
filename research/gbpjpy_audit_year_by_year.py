import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
from research.gbpjpy_pure_systems_audit import (
    load_data, simulate_pure_trades, generate_london_breakout_signals, generate_asymmetric_session_signals
)

df = load_data()
df["year"] = df["time"].dt.year

sig1 = generate_london_breakout_signals(df, min_range_pips=20.0, max_range_pips=70.0, buffer_pips=3.0)
sig3 = generate_asymmetric_session_signals(df, bb_std=2.5, donchian_window=16)

print("="*85)
print("📅 YEAR-BY-YEAR STABILITY AUDIT: CANDIDATE 1 (LONDON ORB 1.8x/2.2x)")
print("="*85)
for yr in sorted(df["year"].unique()):
    mask = (df["year"] == yr).values
    df_yr = df[mask].reset_index(drop=True)
    s1_yr = sig1[mask]
    res = simulate_pure_trades(df_yr, s1_yr, sl_atr_mult=1.8, tp_atr_mult=2.2, max_hold_bars=12)
    t = res["trades"]
    w = res["win_rate"]
    pf = res["profit_factor"]
    pips = res["total_pips"]
    dd = res["max_dd_pips"]
    print(f"Year {yr}: Trades: {t:>3} | Win Rate: {w:>5.1f}% | PF: {pf:>5.2f} | Pips: {pips:>8.1f}p | Max DD: {dd:>5.1f}p")

print("\n" + "="*85)
print("📅 YEAR-BY-YEAR STABILITY AUDIT: CANDIDATE 3 (ASYMMETRIC DUAL-SESSION)")
print("="*85)
for yr in sorted(df["year"].unique()):
    mask = (df["year"] == yr).values
    df_yr = df[mask].reset_index(drop=True)
    s3_yr = sig3[mask]
    res = simulate_pure_trades(df_yr, s3_yr, sl_atr_mult=1.0, tp_atr_mult=1.2, max_hold_bars=10)
    t = res["trades"]
    w = res["win_rate"]
    pf = res["profit_factor"]
    pips = res["total_pips"]
    dd = res["max_dd_pips"]
    print(f"Year {yr}: Trades: {t:>4} | Win Rate: {w:>5.1f}% | PF: {pf:>5.2f} | Pips: {pips:>9.1f}p | Max DD: {dd:>5.1f}p")
print("="*85 + "\n")
