import pandas as pd
import numpy as np
import sys
sys.path.append('15m_system')
from features.common.targets import calculate_triple_barrier_gate_targets

# We need the full df with future bars to calculate triple barrier correctly.
# Actually, the parquet file doesn't have the future raw prices (High/Low) to do the path simulation.
# But wait, gbpusd_m1m3_matrix.parquet DOES have High, Low, Close!
df = pd.read_parquet('15m_system/data/gbpusd_m1m3_matrix.parquet').sort_index()
df6 = df[df.index >= df.index[-1] - pd.DateOffset(months=6)].copy()

m1 = 0.38
m3 = 0.30
cost_limit = 0.20
cost_ratio = df6['sim_spread'] / (df6['atr_15'] * 2.5)
p_df = df6[cost_ratio <= cost_limit].copy()

vl = (p_df['m1_prob_up'] >= m1) & (p_df['gate_success_prob'] >= m3)
vs = (p_df['m1_prob_dn'] >= m1) & (p_df['gate_success_prob'] >= m3)
ny_chop = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)
asia_chop = (p_df['session'] == 'Asia') & (p_df['london_break_state'] == 0)
comp = (p_df['asian_range_z'] < 0) & (p_df['london_break_state'] == 0)
lf = (p_df['london_break_state'] == 0) & (p_df['fvg_up'] != 1)
sf = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)

vl = vl & ~ny_chop & ~asia_chop & ~comp & ~lf
vs = vs & ~ny_chop & ~asia_chop & ~comp & ~sf

p_df['ui_trade'] = 0
p_df.loc[vl, 'ui_trade'] = 1
p_df.loc[vs, 'ui_trade'] = -1
ex = p_df[p_df['ui_trade'] != 0].copy()

ex['is_buy'] = ex['ui_trade'] == 1
btp = ex['is_buy'] & (ex['gate_label_long'] == 1)
stp = (~ex['is_buy']) & (ex['gate_label_short'] == 1)
is_winner = btp | stp

losers_idx = ex[~is_winner].index
print(f"Total Trades: {len(ex)}")
print(f"Original 2.5R Losers: {len(losers_idx)}")

results = []
for tp in [2.3, 2.2, 2.1, 2.0, 1.9]:
    # We need to simulate the path for each losing trade
    converted = 0
    for idx in losers_idx:
        # Get the row and the next 24 bars from the FULL df (so we don't hit bounds)
        loc = df.index.get_loc(idx)
        if loc + 24 >= len(df):
            continue
        
        trade = df.iloc[loc]
        path = df.iloc[loc+1 : loc+25]
        
        is_buy = ex.loc[idx, 'is_buy']
        atr = trade['atr_15']
        
        tp_price_long = trade['Close'] + (tp * atr)
        sl_price_long = trade['Close'] - (1.2 * atr)
        
        tp_price_short = trade['Close'] - (tp * atr)
        sl_price_short = trade['Close'] + (1.2 * atr)
        
        hit_tp = False
        hit_sl = False
        
        for _, bar in path.iterrows():
            if is_buy:
                if bar['Low'] <= sl_price_long:
                    hit_sl = True
                if bar['High'] >= tp_price_long:
                    hit_tp = True
            else:
                if bar['High'] >= sl_price_short:
                    hit_sl = True
                if bar['Low'] <= tp_price_short:
                    hit_tp = True
                    
            if hit_tp or hit_sl:
                break
                
        # If it hit TP BEFORE SL, it converts to a winner!
        if hit_tp and not hit_sl:
            converted += 1
            
    results.append({'TP': tp, 'Converted to Winners': converted, 'Remaining Losers': len(losers_idx) - converted})

for r in results:
    print(r)
