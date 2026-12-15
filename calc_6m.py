import pandas as pd
import numpy as np

df = pd.read_parquet('15m_system/data/gbpusd_m1m3_matrix.parquet')
df = df.sort_index()

end_date = df.index[-1]
start_date = end_date - pd.DateOffset(months=6)
df = df[df.index >= start_date].copy()

m1 = 0.50
m3 = 0.45
cost_limit = 0.20

cost_ratio = df['sim_spread'] / (df['atr_15'] * df['dynamic_tp_mult'])
base_valid = (df['session'] != 'NY_Overlap') & ~((df['asian_range_z'] < 0) & (df['london_break_state'] == 0)) & (cost_ratio <= cost_limit)

v_longs = base_valid & (df['m1_prob_up'] >= m1) & (df['gate_success_prob'] >= m3)
v_shorts = base_valid & (df['m1_prob_dn'] >= m1) & (df['gate_success_prob'] >= m3)

df['ui_trade'] = 0
df.loc[v_longs, 'ui_trade'] = 1
df.loc[v_shorts, 'ui_trade'] = -1

ex = df[df['ui_trade'] != 0].copy()

if len(ex) == 0:
    print('No trades in the last 6 months.')
else:
    ex['is_buy'] = ex['ui_trade'] == 1
    ex['pnl_r'] = 0.0
    
    buy_tp = ex['is_buy'] & (ex['gate_label_long'] == 1)
    buy_sl = ex['is_buy'] & (ex['gate_label_long'] == -1)
    ex.loc[buy_tp, 'pnl_r'] = ex.loc[buy_tp, 'dynamic_tp_mult']
    ex.loc[buy_sl, 'pnl_r'] = -1.0
    
    sell_tp = (~ex['is_buy']) & (ex['gate_label_short'] == 1)
    sell_sl = (~ex['is_buy']) & (ex['gate_label_short'] == -1)
    ex.loc[sell_tp, 'pnl_r'] = ex.loc[sell_tp, 'dynamic_tp_mult']
    ex.loc[sell_sl, 'pnl_r'] = -1.0
    
    ex['pnl_r'] -= (ex['sim_spread'] / ex['atr_15'])
    
    wins = ex[ex['pnl_r'] > 0]['pnl_r']
    losses = ex[ex['pnl_r'] < 0]['pnl_r']
    
    net = ex['pnl_r'].sum()
    wr = (len(wins) / len(ex)) * 100
    pf = abs(wins.sum() / losses.sum()) if len(losses) > 0 else 99.9
    
    print(f'Total Trades: {len(ex)}')
    print(f'Net Return: {net:+.2f}%')
    print(f'Win Rate: {wr:.1f}%')
    print(f'Profit Factor: {pf:.2f}')
    print(f'Avg Win: {wins.mean():+.2f}%')
    print(f'Avg Loss: {losses.mean():.2f}%')
    
    monthly = ex.resample('ME')['pnl_r'].sum()
    print('\nMonthly Breakdown:')
    for idx, val in monthly.items():
        if val != 0:
            print(f"{idx.strftime('%Y-%b')}: {val:+.2f}%")
