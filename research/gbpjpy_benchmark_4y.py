import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from research.gbpjpy_pure_systems_audit import (
    load_data, simulate_pure_trades, generate_london_breakout_signals, generate_asymmetric_session_signals
)

df = load_data()
print("Full Dataset:", len(df), "bars from", df["time"].iloc[0], "to", df["time"].iloc[-1])

# Candidate 1: London ORB (1.8x SL / 2.2x TP)
sig1 = generate_london_breakout_signals(df, min_range_pips=20.0, max_range_pips=70.0, buffer_pips=3.0)
res1 = simulate_pure_trades(df, sig1, sl_atr_mult=1.8, tp_atr_mult=2.2, max_hold_bars=12)

# Candidate 2: London ORB (1.0x SL / 1.2x TP)
sig2 = generate_london_breakout_signals(df, min_range_pips=20.0, max_range_pips=70.0, buffer_pips=0.0)
res2 = simulate_pure_trades(df, sig2, sl_atr_mult=1.0, tp_atr_mult=1.2, max_hold_bars=12)

# Candidate 3: Asymmetric Dual-Session (BB Fade + Donchian Trend)
sig3 = generate_asymmetric_session_signals(df, bb_std=2.5, donchian_window=16)
res3 = simulate_pure_trades(df, sig3, sl_atr_mult=1.0, tp_atr_mult=1.2, max_hold_bars=10)

# Candidate 4: Combined Dragon Engine (Tokyo Fade + London ORB Breakout)
# In Tokyo (1-6 UTC), use BB fade. In London (7-10 UTC), use London ORB!
sig4 = np.zeros(len(df), dtype=int)
# Extract Tokyo fade only from sig3
for i in range(len(df)):
    if 1 <= df["hour"].iloc[i] <= 6:
        sig4[i] = sig3[i]
    elif 7 <= df["hour"].iloc[i] <= 10:
        sig4[i] = sig1[i]
res4 = simulate_pure_trades(df, sig4, sl_atr_mult=1.2, tp_atr_mult=1.5, max_hold_bars=10)

print("\n" + "="*100)
print("📊 4-YEAR FULL HISTORICAL BENCHMARK (99,974 M15 BARS / ~4.0 YEARS):")
print("="*100)
print(f"{'System / Candidate':<32} | {'Trades':<7} | {'Win %':<7} | {'PF':<6} | {'Total Pips':<12} | {'Max DD':<9}")
print("-" * 100)
print(f"{'1. London ORB (1.8x/2.2x ATR)':<32} | {res1['trades']:<7} | {res1['win_rate']:>5.1f}% | {res1['profit_factor']:>5.2f} | {res1['total_pips']:>10.1f}p | {res1['max_dd_pips']:>7.1f}p")
print(f"{'2. London ORB (1.0x/1.2x ATR)':<32} | {res2['trades']:<7} | {res2['win_rate']:>5.1f}% | {res2['profit_factor']:>5.2f} | {res2['total_pips']:>10.1f}p | {res2['max_dd_pips']:>7.1f}p")
print(f"{'3. Asymmetric Dual-Session':<32} | {res3['trades']:<7} | {res3['win_rate']:>5.1f}% | {res3['profit_factor']:>5.2f} | {res3['total_pips']:>10.1f}p | {res3['max_dd_pips']:>7.1f}p")
print(f"{'4. Tokyo Fade + London ORB':<32} | {res4['trades']:<7} | {res4['win_rate']:>5.1f}% | {res4['profit_factor']:>5.2f} | {res4['total_pips']:>10.1f}p | {res4['max_dd_pips']:>7.1f}p")
print("="*100 + "\n")
