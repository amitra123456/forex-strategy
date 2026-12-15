import sys; sys.path.append('15m_system')
import pandas as pd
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

sm1_model = joblib.load('trading/models/live/XAUUSD_SM1.pkl')
m3_model = joblib.load('trading/models/live/XAUUSD_M3.pkl')
config = joblib.load('trading/models/live/XAUUSD_config.pkl')

df_clean = df.dropna(subset=['target_class', 'gate_label_long']).copy()
cutoff = df_clean.index[-1] - pd.DateOffset(months=6)
df_6m = df_clean[df_clean.index >= cutoff].copy()

sm1_probs = sm1_model.predict(df_6m[config['sm1_feats']])
m3_probs = m3_model.predict(df_6m[config['m3_feats']])

df_6m['sm1_up'] = sm1_probs[:, 2]
df_6m['sm1_dn'] = sm1_probs[:, 0]
df_6m['m3_success'] = m3_probs

cost_limit = 0.25
cost_ratio = (df_6m['sim_spread'] * 2) / (df_6m['atr_15'] * 2.5)
ny_chop = (df_6m['session'] == 'NY_Overlap') & (df_6m['london_break_state'] == 0)
asia_chop = (df_6m['session'] == 'Asia') & (df_6m['london_break_state'] == 0)
comp = (df_6m['asian_range_z'] < 0) & (df_6m['london_break_state'] == 0)
lf = (df_6m['london_break_state'] == 0) & (df_6m['fvg_up'] != 1)
sf = (df_6m['london_break_state'] == 0) & (df_6m['fvg_dn'] != 1)

print('Iterating through thresholds...')
for alpha in [0.31, 0.32, 0.33]:
    for gate in [0.15, 0.20, 0.25]:
        for vwap_dist in [0.1, 0.2, 0.3]:
            
            long_discount = (df_6m['dist_daily_vwap'] < -vwap_dist) & (df_6m['rsi_14'] < 55)
            short_discount = (df_6m['dist_daily_vwap'] > vwap_dist) & (df_6m['rsi_14'] > 45)

            b_long_sm1 = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~lf & long_discount
            b_short_sm1 = (cost_ratio <= cost_limit) & ~ny_chop & ~asia_chop & ~comp & ~sf & short_discount

            vl_sm1 = (df_6m['sm1_up'] >= alpha) & (df_6m['m3_success'] >= gate) & b_long_sm1
            vs_sm1 = (df_6m['sm1_dn'] >= alpha) & (df_6m['m3_success'] >= gate) & b_short_sm1

            t = pd.Series(0, index=df_6m.index)
            t.loc[vl_sm1] = 1
            t.loc[vs_sm1] = -1

            ex = df_6m[t != 0].copy()
            if len(ex) < 130: continue
            
            ex['is_buy'] = t[t != 0] == 1
            ex['pnl'] = 0.0

            btp = ex['is_buy'] & (ex['gate_label_long'] == 1)
            bsl = ex['is_buy'] & (ex['gate_label_long'] == -1)
            ex.loc[btp, 'pnl'] = 2.5
            ex.loc[bsl, 'pnl'] = -1.2

            stp = (~ex['is_buy']) & (ex['gate_label_short'] == 1)
            ssl = (~ex['is_buy']) & (ex['gate_label_short'] == -1)
            ex.loc[stp, 'pnl'] = 2.5
            ex.loc[ssl, 'pnl'] = -1.2
            
            wr = ex['pnl'].apply(lambda x: 1 if x>0 else 0).mean() * 100
            wins = ex[ex['pnl'] > 0]
            losses = ex[ex['pnl'] < 0]
            pf = abs(wins['pnl'].sum() / losses['pnl'].sum()) if len(losses) > 0 else 99
            net = ex['pnl'].sum()
            print(f'Alpha: {alpha:.2f} | Gate: {gate:.2f} | VWAP: {vwap_dist:.1f} ATR | Trades: {len(ex):3} | WR: {wr:.1f}% | PF: {pf:.2f} | Net: {net:+.2f} R')
