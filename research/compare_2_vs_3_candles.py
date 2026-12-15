import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import research.test_delay_entry_ideas as tde

df = pd.read_parquet('data/processed/usdcad_model_ready_features.parquet')
df['time'] = pd.to_datetime(df['time'], utc=True)
df.sort_values('time', inplace=True)
df.reset_index(drop=True, inplace=True)

opens = df['open'].values
highs = df['high'].values
lows = df['low'].values
closes = df['close'].values
atrs = df['atr_15'].values
times = df['time'].values

test_mask = (df['split_set'] == 'TEST_30').values
train_mask = (df['split_set'] == 'TRAIN_70').values

l_sw = (df['is_long_sweep'] == 1).values
s_sw = (df['is_short_sweep'] == 1).values
p_sm1 = df['p_sm1'].values
p_m3 = df['p_m3'].values
p_h4 = df['p_h4'].values
oil_tw = df['oil_tailwind'].values
session = (~df['is_asia']) & (~df['is_blackout']) & (~df['is_ny_deadzone_18utc'])

cur_c = df['close'].values
cur_o = df['open'].values
m15_green = (cur_c > cur_o)
m15_red = (cur_c < cur_o)

idea1_b = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session
idea1_s = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session

idea2_b = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & (oil_tw >= 0.0) & m15_green & session
idea2_s = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & (oil_tw >= 0.001) & m15_red & session

configs = [
    ('Idea 1 (H4 Tide + M15 Turn)', idea1_b, idea1_s),
    ('Idea 2 (H4 Tide + Oil + M15 Turn)', idea2_b, idea2_s)
]

for name, b_sig, s_sig in configs:
    sig = np.zeros(len(df), dtype=int)
    sig[b_sig] = 1
    sig[s_sig] = -1
    
    print("\n" + "=" * 90)
    print(f"STRATEGY: {name.upper()}")
    print("=" * 90)
    
    res2 = tde.simulate_delayed_entry(opens, highs, lows, closes, atrs, sig, entry_delay=2, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    res3 = tde.simulate_delayed_entry(opens, highs, lows, closes, atrs, sig, entry_delay=3, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    
    # In-Sample & Out-of-Sample
    sub_is = df[train_mask].copy().reset_index(drop=True)
    sig_is = np.zeros(len(sub_is), dtype=int)
    sig_is[b_sig[train_mask]] = 1
    sig_is[s_sig[train_mask]] = -1
    res2_is = tde.simulate_delayed_entry(sub_is['open'].values, sub_is['high'].values, sub_is['low'].values, sub_is['close'].values, sub_is['atr_15'].values, sig_is, entry_delay=2, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    res3_is = tde.simulate_delayed_entry(sub_is['open'].values, sub_is['high'].values, sub_is['low'].values, sub_is['close'].values, sub_is['atr_15'].values, sig_is, entry_delay=3, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    
    sub_oos = df[test_mask].copy().reset_index(drop=True)
    sig_oos = np.zeros(len(sub_oos), dtype=int)
    sig_oos[b_sig[test_mask]] = 1
    sig_oos[s_sig[test_mask]] = -1
    res2_oos = tde.simulate_delayed_entry(sub_oos['open'].values, sub_oos['high'].values, sub_oos['low'].values, sub_oos['close'].values, sub_oos['atr_15'].values, sig_oos, entry_delay=2, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    res3_oos = tde.simulate_delayed_entry(sub_oos['open'].values, sub_oos['high'].values, sub_oos['low'].values, sub_oos['close'].values, sub_oos['atr_15'].values, sig_oos, entry_delay=3, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    
    tdf2 = res2['df']
    tdf3 = res3['df']
    
    tp2 = (tdf2['exit_reason'] == 'TP').sum()
    sl2 = (tdf2['exit_reason'] == 'SL').sum()
    mh2 = (tdf2['exit_reason'] == 'MAX_HOLD').sum()
    
    tp3 = (tdf3['exit_reason'] == 'TP').sum()
    sl3 = (tdf3['exit_reason'] == 'SL').sum()
    mh3 = (tdf3['exit_reason'] == 'MAX_HOLD').sum()
    
    l2 = tdf2[tdf2['side'] == 1]
    s2 = tdf2[tdf2['side'] == -1]
    l3 = tdf3[tdf3['side'] == 1]
    s3 = tdf3[tdf3['side'] == -1]
    
    exp_r2 = res2['net_r'] / res2['trades'] if res2['trades'] > 0 else 0
    exp_r3 = res3['net_r'] / res3['trades'] if res3['trades'] > 0 else 0
    
    metrics = [
        ("Metric Category", "2 Candles Delay (Bar i+2)", "3 Candles Delay (Bar i+3)"),
        ("-" * 35, "-" * 25, "-" * 25),
        ("Execution Bar", "Open of Bar i+2", "Open of Bar i+3"),
        ("Follow-Through Confirmation", "1 Full M15 Candle (15 min)", "2 Full M15 Candles (30 min)"),
        ("All Data: Total Trades", f"{res2['trades']}", f"{res3['trades']}"),
        ("All Data: Win Rate", f"{res2['wr']}%", f"{res3['wr']}%"),
        ("All Data: Profit Factor", f"{res2['pf']}", f"{res3['pf']}"),
        ("All Data: Net Return (R)", f"{res2['net_r']:+.2f} R", f"{res3['net_r']:+.2f} R"),
        ("All Data: Net Return (Pips)", f"{res2['net_pips']:+.1f} pips", f"{res3['net_pips']:+.1f} pips"),
        ("All Data: Max Drawdown", f"-{res2['max_dd']} R", f"-{res3['max_dd']} R"),
        ("All Data: Expectancy per Trade", f"{exp_r2:+.3f} R (+{exp_r2*14.0:.1f}p)", f"{exp_r3:+.3f} R (+{exp_r3*14.0:.1f}p)"),
        ("Take-Profit Fill Rate", f"{tp2}/{res2['trades']} ({tp2/res2['trades']*100:.1f}%)", f"{tp3}/{res3['trades']} ({tp3/res3['trades']*100:.1f}%)"),
        ("Stop-Loss Hit Rate", f"{sl2}/{res2['trades']} ({sl2/res2['trades']*100:.1f}%)", f"{sl3}/{res3['trades']} ({sl3/res3['trades']*100:.1f}%)"),
        ("Max-Hold Expiry Rate", f"{mh2}/{res2['trades']} ({mh2/res2['trades']*100:.1f}%)", f"{mh3}/{res3['trades']} ({mh3/res3['trades']*100:.1f}%)"),
        ("Long Trades (Count / WR)", f"{len(l2)} ({l2['win'].mean()*100:.1f}%)", f"{len(l3)} ({l3['win'].mean()*100:.1f}%)"),
        ("Short Trades (Count / WR)", f"{len(s2)} ({s2['win'].mean()*100:.1f}%)", f"{len(s3)} ({s3['win'].mean()*100:.1f}%)"),
        ("Average Duration", f"{tdf2['bars_held'].mean()*15/60:.1f} hours ({tdf2['bars_held'].mean():.1f} bars)", f"{tdf3['bars_held'].mean()*15/60:.1f} hours ({tdf3['bars_held'].mean():.1f} bars)"),
        ("-" * 35, "-" * 25, "-" * 25),
        ("In-Sample (2.85Y): Trades", f"{res2_is['trades']}", f"{res3_is['trades']}"),
        ("In-Sample: Win Rate", f"{res2_is['wr']}%", f"{res3_is['wr']}%"),
        ("In-Sample: Profit Factor", f"{res2_is['pf']}", f"{res3_is['pf']}"),
        ("In-Sample: Net Return (R)", f"{res2_is['net_r']:+.2f} R", f"{res3_is['net_r']:+.2f} R"),
        ("In-Sample: Max Drawdown", f"-{res2_is['max_dd']} R", f"-{res3_is['max_dd']} R"),
        ("-" * 35, "-" * 25, "-" * 25),
        ("Out-of-Sample (1.22Y): Trades", f"{res2_oos['trades']}", f"{res3_oos['trades']}"),
        ("Out-of-Sample: Win Rate", f"{res2_oos['wr']}%", f"{res3_oos['wr']}%"),
        ("Out-of-Sample: Profit Factor", f"{res2_oos['pf']}", f"{res3_oos['pf']}"),
        ("Out-of-Sample: Net Return (R)", f"{res2_oos['net_r']:+.2f} R", f"{res3_oos['net_r']:+.2f} R"),
        ("Out-of-Sample: Net Return (Pips)", f"{res2_oos['net_pips']:+.1f} pips", f"{res3_oos['net_pips']:+.1f} pips"),
        ("Out-of-Sample: Max Drawdown", f"-{res2_oos['max_dd']} R", f"-{res3_oos['max_dd']} R")
    ]
    
    for row in metrics:
        print(f"{row[0]:<35} | {row[1]:<28} | {row[2]:<28}")
        
    print("\n--- YEAR-BY-YEAR CONSISTENCY BREAKDOWN ---")
    print(f"{'Year':<8} | {'2 Candles (Trades/WR/PF/Net R/DD)':<35} | {'3 Candles (Trades/WR/PF/Net R/DD)':<35}")
    print("-" * 85)
    for yr in sorted(df['time'].dt.year.unique()):
        mask = (df['time'].dt.year == yr).values
        sub = df[mask].copy().reset_index(drop=True)
        sub_sig = sig[mask]
        r2_yr = tde.simulate_delayed_entry(sub['open'].values, sub['high'].values, sub['low'].values, sub['close'].values, sub['atr_15'].values, sub_sig, entry_delay=2, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
        r3_yr = tde.simulate_delayed_entry(sub['open'].values, sub['high'].values, sub['low'].values, sub['close'].values, sub['atr_15'].values, sub_sig, entry_delay=3, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
        s2 = f"{r2_yr['trades']} tr | {r2_yr['wr']}% | {r2_yr['pf']} PF | {r2_yr['net_r']:+.2f}R | -{r2_yr['max_dd']}R"
        s3 = f"{r3_yr['trades']} tr | {r3_yr['wr']}% | {r3_yr['pf']} PF | {r3_yr['net_r']:+.2f}R | -{r3_yr['max_dd']}R"
        print(f"{yr:<8} | {s2:<35} | {s3:<35}")

