"""
Sweep higher ATR multipliers for USD/CAD SM1 to match structural swing geometry
"""
import pandas as pd
import numpy as np
from research.test_sm1_dynamic_atr import simulate_sm1_dynamic_atr

df = pd.read_parquet('data/processed/usdcad_model_ready_features.parquet')
df['time'] = pd.to_datetime(df['time'], utc=True)
df.sort_values('time', inplace=True)
df.reset_index(drop=True, inplace=True)

opens = df['open'].values
highs = df['high'].values
lows = df['low'].values
closes = df['close'].values
atrs = df['atr_15'].values

l_sw = (df['is_long_sweep'] == 1).values
s_sw = (df['is_short_sweep'] == 1).values
p_sm1 = df['p_sm1'].values
p_m3 = df['p_m3'].values
p_h4 = df['p_h4'].values
session = (~df['is_asia']) & (~df['is_blackout']) & (~df['is_ny_deadzone_18utc'])

cur_c = df['close'].values
cur_o = df['open'].values
m15_green = (cur_c > cur_o)
m15_red = (cur_c < cur_o)

idea1_b = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session
idea1_s = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session

sig = np.zeros(len(df), dtype=int)
sig[idea1_b] = 1
sig[idea1_s] = -1

test_mask = (df['split_set'] == 'TEST_30').values

print("=== SWEEPING HIGHER ATR MULTIPLIERS ON OUT-OF-SAMPLE (1.22Y) ===")
# Testing SL from 2.5 to 3.5, TP from 3.0 to 4.5
test_configs = [
    ("Fixed 14.0p / 17.5p", True, 14.0, 17.5, 0.0, 0.0),
    ("Dynamic ATR 2.5x / 3.125x (1:1.25)", False, 0.0, 0.0, 2.5, 3.125),
    ("Dynamic ATR 2.8x / 3.5x (1:1.25)", False, 0.0, 0.0, 2.8, 3.5),
    ("Dynamic ATR 3.0x / 3.75x (1:1.25)", False, 0.0, 0.0, 3.0, 3.75),
    ("Dynamic ATR 3.2x / 4.0x (1:1.25)", False, 0.0, 0.0, 3.2, 4.0),
    ("Dynamic ATR 3.5x / 4.375x (1:1.25)", False, 0.0, 0.0, 3.5, 4.375),
    ("Dynamic ATR 2.5x / 3.75x (1:1.50)", False, 0.0, 0.0, 2.5, 3.75),
    ("Dynamic ATR 3.0x / 4.5x (1:1.50)", False, 0.0, 0.0, 3.0, 4.5),
]

for name, is_f, f_sl, f_tp, d_sl, d_tp in test_configs:
    res = simulate_sm1_dynamic_atr(
        opens[test_mask], highs[test_mask], lows[test_mask], closes[test_mask], atrs[test_mask], sig[test_mask],
        entry_delay=2, sl_atr_mult=d_sl, tp_atr_mult=d_tp,
        use_fixed_pips=is_f, fixed_sl_pips=f_sl, fixed_tp_pips=f_tp,
        max_hold_bars=32
    )
    print(f"{name:35s}: Trades {res['trades']} | WR {res['wr']}% | PF {res['pf']} | Net {res['net_r']:+.2f}R | DD -{res['max_dd_r']}R | AvgSL {res['avg_sl']}p | AvgTP {res['avg_tp']}p")

print("\n=== SWEEPING HIGHER ATR MULTIPLIERS ON FULL 4.5Y HISTORY ===")
for name, is_f, f_sl, f_tp, d_sl, d_tp in test_configs:
    res = simulate_sm1_dynamic_atr(
        opens, highs, lows, closes, atrs, sig,
        entry_delay=2, sl_atr_mult=d_sl, tp_atr_mult=d_tp,
        use_fixed_pips=is_f, fixed_sl_pips=f_sl, fixed_tp_pips=f_tp,
        max_hold_bars=32
    )
    print(f"{name:35s}: Trades {res['trades']} | WR {res['wr']}% | PF {res['pf']} | Net {res['net_r']:+.2f}R | DD -{res['max_dd_r']}R | AvgSL {res['avg_sl']}p | AvgTP {res['avg_tp']}p")
