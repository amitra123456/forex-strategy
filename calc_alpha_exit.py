import pandas as pd
import numpy as np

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

results = []
for idx in losers_idx:
    loc = df.index.get_loc(idx)
    if loc + 24 >= len(df): continue
    
    trade = df.iloc[loc]
    path = df.iloc[loc+1 : loc+25]
    
    is_buy = ex.loc[idx, 'is_buy']
    atr = trade['atr_15']
    entry_price = trade['Close']
    
    sl_price = entry_price - (1.2 * atr) if is_buy else entry_price + (1.2 * atr)
    
    exit_type = 'Hit Hard SL'
    exit_pnl = -1.2
    
    for i, (_, bar) in enumerate(path.iterrows()):
        # 1. Did it hit hard SL?
        if is_buy and bar['Low'] <= sl_price:
            exit_type = 'Hit Hard SL'
            exit_pnl = -1.2
            break
        if not is_buy and bar['High'] >= sl_price:
            exit_type = 'Hit Hard SL'
            exit_pnl = -1.2
            break
            
        # 2. Did M1 drop below random walk (0.333)?
        current_m1 = bar['m1_prob_up'] if is_buy else bar['m1_prob_dn']
        if current_m1 <= 0.333:
            exit_type = 'Alpha Decay Exit'
            raw_pnl = (bar['Close'] - entry_price) if is_buy else (entry_price - bar['Close'])
            exit_pnl = raw_pnl / atr
            break

    results.append({'idx': idx, 'type': exit_type, 'pnl': exit_pnl})

res_df = pd.DataFrame(results)
print(f"Total Losers Simulated: {len(res_df)}")
print(res_df['type'].value_counts())
print(f"\nAverage PnL of Alpha Decay Exits: {res_df[res_df['type'] == 'Alpha Decay Exit']['pnl'].mean():.2f} R")

total_hard_sl_loss = len(res_df) * -1.2
actual_loss = res_df['pnl'].sum()
print(f"Total Saved by Management System: {total_hard_sl_loss - actual_loss:.2f} R")
