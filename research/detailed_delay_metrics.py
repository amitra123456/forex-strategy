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

print("=" * 100)
for name, b_sig, s_sig in configs:
    sig = np.zeros(len(df), dtype=int)
    sig[b_sig] = 1
    sig[s_sig] = -1
    for delay in [1, 2, 3]:
        res = tde.simulate_delayed_entry(opens, highs, lows, closes, atrs, sig, entry_delay=delay, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
        tdf = res['df']
        tp_cnt = (tdf['exit_reason'] == 'TP').sum()
        sl_cnt = (tdf['exit_reason'] == 'SL').sum()
        mh_cnt = (tdf['exit_reason'] == 'MAX_HOLD').sum()
        avg_hold = tdf['bars_held'].mean() * 15 / 60
        long_sub = tdf[tdf['side'] == 1]
        short_sub = tdf[tdf['side'] == -1]
        long_wr = round(long_sub['win'].mean() * 100, 1) if len(long_sub) > 0 else 0.0
        short_wr = round(short_sub['win'].mean() * 100, 1) if len(short_sub) > 0 else 0.0
        print(f"\n>>> {name} | Delay: {delay} Candle(s) (Bar i+{delay})")
        print(f"  All: Trades={len(tdf)} | WR={res['wr']}% | PF={res['pf']} | Net R={res['net_r']:+.2f}R | Net Pips={res['net_pips']:+.1f}p | Max DD=-{res['max_dd']}R")
        print(f"  Exits: TP={tp_cnt} ({tp_cnt/len(tdf)*100:.1f}%), SL={sl_cnt} ({sl_cnt/len(tdf)*100:.1f}%), MaxHold={mh_cnt} ({mh_cnt/len(tdf)*100:.1f}%)")
        print(f"  Longs: {len(long_sub)} (WR {long_wr}%) | Shorts: {len(short_sub)} (WR {short_wr}%) | Avg Duration: {avg_hold:.1f}h")
print("=" * 100)
