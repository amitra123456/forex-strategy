import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pandas as pd
import numpy as np
from research.retrain_gbpjpy_clean_oos import load_and_preprocess_data, retrain_models_strictly_in_sample, run_clean_backtest_simulation

df = load_and_preprocess_data()
df, train_mask, test_mask = retrain_models_strictly_in_sample(df)

session_valid = (df['time'].dt.hour >= 7) & (df['time'].dt.hour <= 17)

# Engine 1: M1/M3 Core Momentum & Macro Gate
sig_m1m3 = np.zeros(len(df), dtype=int)
sig_m1m3[(df['p_m1'] >= 0.60) & (df['p_m3'] >= 0.45) & session_valid] = 1
sig_m1m3[(df['p_m1'] <= 0.40) & (df['p_m3'] >= 0.45) & session_valid] = -1

res_m1m3 = run_clean_backtest_simulation(
    df, train_mask, test_mask, sig_m1m3,
    sl_pips=30.0, tp_pips=75.0, tag='M1/M3 Core'
)

# Engine 2: M15 Sniper Pullback Engine (Split Entry)
d1_s = np.where(df['p_d1'] >= 0.50, 'BULL', 'BEAR')
h4_s = np.where(df['p_h4'] >= 0.50, 'BULL', 'BEAR')
h1_s = np.where(df['p_h1'] >= 0.50, 'BULL', 'BEAR')
c1_l = (d1_s == 'BULL') & (h4_s == 'BULL') & (h1_s == 'BEAR') & (df['p_m15'].shift(1) < 0.50) & (df['p_m15'] >= 0.50)
c2_l = (d1_s == 'BULL') & (h4_s == 'BEAR') & (h1_s == 'BEAR') & (df['p_m15'].shift(1) < 0.50) & (df['p_m15'] >= 0.50)
c1_s = (d1_s == 'BEAR') & (h4_s == 'BEAR') & (h1_s == 'BULL') & (df['p_m15'].shift(1) >= 0.50) & (df['p_m15'] < 0.50)
c2_s = (d1_s == 'BEAR') & (h4_s == 'BULL') & (h1_s == 'BULL') & (df['p_m15'].shift(1) >= 0.50) & (df['p_m15'] < 0.50)

sig_sniper = np.zeros(len(df), dtype=int)
sig_sniper[(c1_l | c2_l) & session_valid & (df['p_m3'] >= 0.42)] = 1
sig_sniper[(c1_s | c2_s) & session_valid & (df['p_m3'] >= 0.42)] = -1

res_sniper = run_clean_backtest_simulation(
    df, train_mask, test_mask, sig_sniper,
    sl_pips=25.0, tp_pips=75.0, enable_split_entry=True, limit_offset_pips=20.0,
    tag='M15 Sniper'
)

t_m1m3 = res_m1m3['trades_df'].copy()
t_m1m3['engine'] = 'M1/M3 Core'

t_sniper = res_sniper['trades_df'].copy()
t_sniper['engine'] = 'M15 Sniper'

all_t = pd.concat([t_m1m3, t_sniper]).sort_values('entry_time').reset_index(drop=True)
all_oos = all_t[all_t['is_oos']].copy().reset_index(drop=True)
all_is = all_t[~all_t['is_oos']].copy().reset_index(drop=True)

def analyze_portfolio(tdf, label):
    wins = tdf[tdf['net_r'] > 0]['net_r'].sum()
    losses = abs(tdf[tdf['net_r'] < 0]['net_r'].sum())
    pf = wins / losses if losses > 0 else 99.0
    wr = (tdf['net_r'] > 0).mean() * 100
    net_r = tdf['net_r'].sum()
    net_pips = tdf['net_pips'].sum()
    cum_r = tdf['net_r'].cumsum()
    peak = cum_r.cummax()
    dd = cum_r - peak
    max_dd = abs(dd.min())
    print(f'=== {label} ===')
    print(f'Trades: {len(tdf)}')
    print(f'Win Rate: {wr:.1f}%')
    print(f'Profit Factor: {pf:.2f}')
    print(f'Net Return: {net_r:+.2f} R ({net_pips:+.1f} pips)')
    print(f'Max Drawdown: {max_dd:.2f} R')
    print(f'Return / Max DD: {net_r/max_dd:.2f}x\n')

analyze_portfolio(all_is, 'IN-SAMPLE (3 YEARS: SEPT 2022 - OCT 2025)')
analyze_portfolio(all_oos, 'TRUE OUT-OF-SAMPLE (1 YEAR: OCT 2025 - OCT 2026)')
