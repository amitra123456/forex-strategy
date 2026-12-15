import pandas as pd
df = pd.read_parquet('15m_system/data/gbpusd_m1m3_matrix.parquet').sort_index()

m1 = 0.38
m3 = 0.30
cost_limit = 0.20
cost_ratio = df['sim_spread'] / (df['atr_15'] * 2.5)
p_df = df[cost_ratio <= cost_limit].copy()

vl = (p_df['m1_prob_up'] >= m1) & (p_df['gate_success_prob'] >= m3)
vs = (p_df['m1_prob_dn'] >= m1) & (p_df['gate_success_prob'] >= m3)

ny_chop = (p_df['session'] == 'NY_Overlap') & (p_df['london_break_state'] == 0)
asia_chop = (p_df['session'] == 'Asia') & (p_df['london_break_state'] == 0)
comp = (p_df['asian_range_z'] < 0) & (p_df['london_break_state'] == 0)
lf = (p_df['london_break_state'] == 0) & (p_df['fvg_up'] != 1)
sf = (p_df['london_break_state'] == 0) & (p_df['fvg_dn'] != 1)

long_ext = (p_df['dist_ema_200'] > 3.0) | (p_df['rsi_14'] > 70)
short_ext = (p_df['dist_ema_200'] < -3.0) | (p_df['rsi_14'] < 30)

vl = vl & ~ny_chop & ~asia_chop & ~comp & ~lf & ~long_ext
vs = vs & ~ny_chop & ~asia_chop & ~comp & ~sf & ~short_ext

p_df['ui_trade'] = 0
p_df.loc[vl, 'ui_trade'] = 1
p_df.loc[vs, 'ui_trade'] = -1
ex = p_df[p_df['ui_trade'] != 0].copy()

ex['is_buy'] = ex['ui_trade'] == 1
ex['pnl_r'] = 0.0
btp = ex['is_buy'] & (ex['gate_label_long'] == 1)
bsl = ex['is_buy'] & (ex['gate_label_long'] == -1)
ex.loc[btp, 'pnl_r'] = 2.5
ex.loc[bsl, 'pnl_r'] = -1.2
stp = (~ex['is_buy']) & (ex['gate_label_short'] == 1)
ssl = (~ex['is_buy']) & (ex['gate_label_short'] == -1)
ex.loc[stp, 'pnl_r'] = 2.5
ex.loc[ssl, 'pnl_r'] = -1.2
ex['pnl_r'] -= (ex['sim_spread'] / (ex['atr_15'] * ex['dynamic_tp_mult']))

wins = ex[ex['pnl_r'] > 0]
losses = ex[ex['pnl_r'] < 0]
print(f"Total Trades (4 Years): {len(ex)}")
print(f"Total Net Return: {ex['pnl_r'].sum():+.2f}%")
print(f"Average Annual Return: {ex['pnl_r'].sum() / 4:+.2f}%")
print(f"Win Rate: {len(wins)/len(ex)*100:.1f}%")
print(f"Profit Factor: {abs(wins['pnl_r'].sum() / losses['pnl_r'].sum()):.2f}")
print("\nYearly Breakdown:")
for year, pnl in ex.resample('YE')['pnl_r'].sum().items():
    print(f"{year.year}: {pnl:+.2f}%")
