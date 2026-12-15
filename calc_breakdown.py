import sys; sys.path.append('15m_system')
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib

df = pd.read_csv('15m_system/data/raw/xauusd_15m_4yr.csv', index_col='Time', parse_dates=True)
df.index = df.index.tz_localize('UTC')

from features.gbpusd.swing_features import add_swing_capture_features
from features.common.price_volatility import calculate_atr
from features.common.targets import calculate_alpha_targets, calculate_triple_barrier_gate_targets
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features
from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes
from data.ingestion import merge_daily_to_15m

df['atr_15'] = calculate_atr(df)
df['sim_spread'] = df['spread'] * 0.01
df = calculate_alpha_targets(df, horizon=16, spread_col='sim_spread')
df['dynamic_tp_mult'] = 2.5
df = calculate_triple_barrier_gate_targets(df, tp_mult='dynamic_tp_mult', sl_mult=1.2, horizon=24)

df = add_time_and_session_features(df)

df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
df['rsi_14'] = 100 - (100 / (1 + gain / loss))
df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
df['volatility_ratio'] = df['atr_15'] / df['atr_4h']

df = add_structural_features(df)
df = add_asian_range_features(df, session_col='session')

if 'asian_high' in df.columns and 'asian_low' in df.columns:
    state = pd.Series(0, index=df.index)
    closed_above = df['Close'] > df['asian_high']
    closed_below = df['Close'] < df['asian_low']
    broke_above = df['High'] > df['asian_high']
    broke_below = df['Low'] < df['asian_low']
    state[closed_above] = 1
    state[closed_below] = -1
    state[broke_above & ~closed_above] = 2
    state[broke_below & ~closed_below] = -2
    if 'session' in df.columns: state[df['session'] == 'Asia'] = 0
    df['london_break_state'] = state
    
if 'session' in df.columns:
    df['session_idx'] = df['session'].astype('category').cat.codes

df = add_swing_capture_features(df)
df = add_xauusd_alpha_features(df)

df_daily = pd.read_csv('15m_system/data/raw/xauusd_macro_daily.csv', index_col='Date', parse_dates=True)
df_daily.index = pd.DatetimeIndex(df_daily.index).tz_localize('UTC')
df_daily = add_xauusd_gate_regimes(df_daily)
df = merge_daily_to_15m(df, df_daily)

m1_model = joblib.load('trading/models/live/XAUUSD_M1.pkl')
sm1_model = joblib.load('trading/models/live/XAUUSD_SM1.pkl')
m3_model = joblib.load('trading/models/live/XAUUSD_M3.pkl')
config = joblib.load('trading/models/live/XAUUSD_config.pkl')

df_clean = df.dropna(subset=['target_class', 'gate_label_long']).copy()

m1_probs = m1_model.predict(df_clean[config['m1_feats']])
sm1_probs = sm1_model.predict(df_clean[config['sm1_feats']])
m3_probs = m3_model.predict(df_clean[config['m3_feats']])

df_clean['m1_up'] = m1_probs[:, 2]
df_clean['m1_dn'] = m1_probs[:, 0]
df_clean['sm1_up'] = sm1_probs[:, 2]
df_clean['sm1_dn'] = sm1_probs[:, 0]
df_clean['m3_success'] = m3_probs

cost_limit = 0.25
cost_ratio = (df_clean['sim_spread'] * 2) / (df_clean['atr_15'] * 2.5)

ny_chop = (df_clean['session'] == 'NY_Overlap') & (df_clean['london_break_state'] == 0)
asia_chop = (df_clean['session'] == 'Asia') & (df_clean['london_break_state'] == 0)
comp = (df_clean['asian_range_z'] < 0) & (df_clean['london_break_state'] == 0)
lf = (df_clean['london_break_state'] == 0) & (df_clean['fvg_up'] != 1)
sf = (df_clean['london_break_state'] == 0) & (df_clean['fvg_dn'] != 1)
long_ext = (df_clean['dist_ema_200'] > 3.0) | (df_clean['rsi_14'] > 70)
short_ext = (df_clean['dist_ema_200'] < -3.0) | (df_clean['rsi_14'] < 30)

long_discount = (df_clean['dist_daily_vwap'] < -0.5) & (df_clean['rsi_14'] < 48)
short_discount = (df_clean['dist_daily_vwap'] > 0.5) & (df_clean['rsi_14'] > 52)

b_long_m1 = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~lf & ~long_ext
b_short_m1 = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~sf & ~short_ext

b_long_sm1 = b_long_m1 & long_discount
b_short_sm1 = b_short_m1 & short_discount

vl_m1 = (df_clean['m1_up'] >= 0.38) & (df_clean['m3_success'] >= 0.35) & b_long_m1
vs_m1 = (df_clean['m1_dn'] >= 0.38) & (df_clean['m3_success'] >= 0.35) & b_short_m1

vl_sm1 = (df_clean['sm1_up'] >= 0.33) & (df_clean['m3_success'] >= 0.28) & b_long_sm1
vs_sm1 = (df_clean['sm1_dn'] >= 0.33) & (df_clean['m3_success'] >= 0.28) & b_short_sm1

t = pd.Series(0, index=df_clean.index)
risk = pd.Series(0.0, index=df_clean.index)

t.loc[vl_sm1] = 1
risk.loc[vl_sm1] = 1.0
t.loc[vs_sm1] = -1
risk.loc[vs_sm1] = 1.0

t.loc[vl_m1] = 1
risk.loc[vl_m1] = 2.0
t.loc[vs_m1] = -1
risk.loc[vs_m1] = 2.0

ex = df_clean[t != 0].copy()
ex['is_buy'] = t[t != 0] == 1
ex['risk'] = risk[t != 0]
ex['pnl'] = 0.0

btp = ex['is_buy'] & (ex['gate_label_long'] == 1)
bsl = ex['is_buy'] & (ex['gate_label_long'] == -1)
ex.loc[btp, 'pnl'] = 2.5 * ex['risk']
ex.loc[bsl, 'pnl'] = -1.2 * ex['risk']

stp = (~ex['is_buy']) & (ex['gate_label_short'] == 1)
ssl = (~ex['is_buy']) & (ex['gate_label_short'] == -1)
ex.loc[stp, 'pnl'] = 2.5 * ex['risk']
ex.loc[ssl, 'pnl'] = -1.2 * ex['risk']

ex['pnl'] -= ((ex['sim_spread'] * 2) / (ex['atr_15'] * 2.5)) * ex['risk']

print('\n=== BREAKDOWN BY SESSION ===')
session_grp = ex.groupby('session')
for name, group in session_grp:
    if len(group) == 0: continue
    trades = len(group)
    wins = group[group['pnl'] > 0]
    losses = group[group['pnl'] < 0]
    wr = len(wins) / trades * 100
    pf = abs(wins['pnl'].sum() / losses['pnl'].sum()) if len(losses) > 0 else 99
    net = group['pnl'].sum()
    print(f"{name:12} | Trades: {trades:4} | WR: {wr:4.1f}% | PF: {pf:4.2f} | Net: {net:+7.2f} R")

print('\n=== BREAKDOWN BY TRADE DIRECTION ===')
dir_grp = ex.groupby('is_buy')
for name, group in dir_grp:
    if len(group) == 0: continue
    label = 'LONG' if name else 'SHORT'
    trades = len(group)
    wins = group[group['pnl'] > 0]
    losses = group[group['pnl'] < 0]
    wr = len(wins) / trades * 100
    pf = abs(wins['pnl'].sum() / losses['pnl'].sum()) if len(losses) > 0 else 99
    net = group['pnl'].sum()
    print(f"{label:12} | Trades: {trades:4} | WR: {wr:4.1f}% | PF: {pf:4.2f} | Net: {net:+7.2f} R")

print('\n=== BREAKDOWN BY MODEL TYPE ===')
model_grp = ex.groupby('risk')
for name, group in model_grp:
    if len(group) == 0: continue
    label = 'MOMENTUM (M1)' if name == 2.0 else 'SWING (SM1)'
    trades = len(group)
    wins = group[group['pnl'] > 0]
    losses = group[group['pnl'] < 0]
    wr = len(wins) / trades * 100
    pf = abs(wins['pnl'].sum() / losses['pnl'].sum()) if len(losses) > 0 else 99
    net = group['pnl'].sum()
    print(f"{label:13} | Trades: {trades:4} | WR: {wr:4.1f}% | PF: {pf:4.2f} | Net: {net:+7.2f} R")
