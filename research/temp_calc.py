import sys
sys.path.insert(0, '15m_system')
import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*75)
print(" DUAL ENGINE INSTITUTIONAL MONTH-BY-MONTH REPORT (1% RISK) ")
print("="*75)

# -------------------------------------------------------------
# 1. LOAD DATA & FEATURES
# -------------------------------------------------------------
df_15m = pd.read_csv("gbpusd_15m_mt5.csv", index_col='Time', parse_dates=True)
df_15m.index = df_15m.index.tz_convert('UTC') if df_15m.index.tzinfo else df_15m.index.tz_localize('UTC')
df_15m.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)
df_1y = df_15m.loc['2025-10-01':'2026-10-01'].copy()

# Load macro
df_daily = pd.read_csv("15m_system/data/raw/macro_daily.csv", index_col='Date', parse_dates=True)
df_daily.index = df_daily.index.tz_convert('UTC') if df_daily.index.tzinfo else df_daily.index.tz_localize('UTC')

from features.pairs.gbpusd_features import (
    calculate_gbpusd_gate_regimes,
    calculate_seasonal_vol_labels,
    add_gbpusd_alpha_features
)
from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features, add_fix_countdowns

df_daily = calculate_gbpusd_gate_regimes(df_daily)
df_daily['dxy_ret_1d'] = df_daily['dxy'].pct_change()
df_daily['us_2y_z252'] = (df_daily['us_2y'] - df_daily['us_2y'].rolling(252).mean()) / (df_daily['us_2y'].rolling(252).std() + 1e-9)
df_daily['vix_z'] = (df_daily['vix'] - df_daily['vix'].rolling(252).mean()) / (df_daily['vix'].rolling(252).std() + 1e-9)

df_1y.sort_index(inplace=True)
df_daily.sort_index(inplace=True)

df = pd.merge_asof(
    df_1y,
    df_daily[['us_de_2y_spread_z252', 'dxy_ret_1d', 'us_2y_z252', 'vix_z']],
    left_index=True, right_index=True, direction='backward'
)
df['us_de_2y_spread_z252'] = df['us_de_2y_spread_z252'].ffill().fillna(0)
df['dxy_ret_1d'] = df['dxy_ret_1d'].ffill().fillna(0)
df['vix_z'] = df['vix_z'].ffill().fillna(0)

# Base technicals
df['atr_15'] = calculate_atr(df, period=14)
df['asian_high'] = df['Close'].rolling(32).max()
df['asian_low'] = df['Close'].rolling(32).min()

df = add_time_and_session_features(df)
df = add_fix_countdowns(df)
df = add_gbpusd_alpha_features(df)
df = calculate_seasonal_vol_labels(df, horizon=16)

# -------------------------------------------------------------
# 2. RUN SYSTEM 1: M1 CORE MOMENTUM BREAKOUT (Active: M1>=0.45, M3>=0.40)
# -------------------------------------------------------------
m1_features = [
    'dist_asian_hi', 'dist_asian_lo', 'asian_range_z',
    'hour_of_week_sin', 'hour_of_week_cos',
    'mins_to_london_fix', 'mins_to_ny_cut'
]
m3_features = ['us_de_2y_spread_z252', 'dxy_ret_1d', 'vix_z']

m1_model = joblib.load('15m_system/models/live/m1_gbpusd.pkl')
m3_model = joblib.load('15m_system/models/live/m3_gbpusd.pkl')

m1_clean = df.dropna(subset=['target_class_seasonal', 'us_de_2y_spread_z252'] + m1_features).copy()
m1_preds = m1_model.predict_proba(m1_clean[m1_features])
m1_clean['m1_prob_dn'] = m1_preds[:, 0]
m1_clean['m1_prob_up'] = m1_preds[:, 2]
m1_clean['m3_prob'] = m3_model.predict_proba(m1_clean[m3_features])[:, 1]

m1_thresh = 0.45
m3_thresh = 0.40
spread_penalty_m1 = 0.15
win_r_m1 = 1.2
loss_r_m1 = -1.0

valid_long_m1 = (m1_clean['m1_prob_up'] >= m1_thresh) & (m1_clean['m3_prob'] >= m3_thresh)
valid_short_m1 = (m1_clean['m1_prob_dn'] >= m1_thresh) & (m1_clean['m3_prob'] >= m3_thresh)

m1_clean['signal'] = 0
m1_clean.loc[valid_long_m1, 'signal'] = 1
m1_clean.loc[valid_short_m1, 'signal'] = -1

m1_trades = m1_clean[m1_clean['signal'] != 0].copy()
m1_trades['pnl_r'] = 0.0

long_wins = (m1_trades['signal'] == 1) & (m1_trades['target_class_seasonal'] == 1)
long_loss = (m1_trades['signal'] == 1) & (m1_trades['target_class_seasonal'] == -1)
long_time = (m1_trades['signal'] == 1) & (m1_trades['target_class_seasonal'] == 0)

m1_trades.loc[long_wins, 'pnl_r'] = win_r_m1
m1_trades.loc[long_loss, 'pnl_r'] = loss_r_m1
m1_trades.loc[long_time, 'pnl_r'] = (m1_trades.loc[long_time, 'target_ret_16b'] / m1_trades.loc[long_time, 'target_thr_seasonal'].replace(0,1)) * win_r_m1

short_wins = (m1_trades['signal'] == -1) & (m1_trades['target_class_seasonal'] == -1)
short_loss = (m1_trades['signal'] == -1) & (m1_trades['target_class_seasonal'] == 1)
short_time = (m1_trades['signal'] == -1) & (m1_trades['target_class_seasonal'] == 0)

m1_trades.loc[short_wins, 'pnl_r'] = win_r_m1
m1_trades.loc[short_loss, 'pnl_r'] = loss_r_m1
m1_trades.loc[short_time, 'pnl_r'] = (-m1_trades.loc[short_time, 'target_ret_16b'] / m1_trades.loc[short_time, 'target_thr_seasonal'].replace(0,1)) * win_r_m1

m1_trades['pnl_r'] -= spread_penalty_m1
m1_trades['engine'] = 'M1_Momentum'
m1_trades['month'] = m1_trades.index.to_period('M')

# -------------------------------------------------------------
# 3. RUN SYSTEM 2: SM1 SWING CAPTURE ENGINE (SM1>=0.43, M3>=0.40, Gates)
# -------------------------------------------------------------
df_sm1 = pd.read_parquet('15m_system/data/gbpusd_sm1_features.parquet')
cfg_sm1 = joblib.load('models/live/GBPUSD_SM1_config.pkl')
sm1_features = cfg_sm1['features']

sm1_clean = df_sm1.dropna(subset=sm1_features).copy()
tp_m_sm1 = 3.0
sl_m_sm1 = 1.0
hor_sm1 = 80
spread_penalty_sm1 = 0.10

# Load models and OOF predictions
long_mask_sm1 = sm1_clean['is_long_sweep'].values == 1
short_mask_sm1 = sm1_clean['is_short_sweep'].values == 1
closes_sm1 = sm1_clean['Close'].values
highs_sm1 = sm1_clean['High'].values
lows_sm1 = sm1_clean['Low'].values
atrs_sm1 = sm1_clean['atr_15'].values
n_sm1 = len(sm1_clean)

label_long_sm1 = np.zeros(n_sm1)
label_short_sm1 = np.zeros(n_sm1)

for i in range(n_sm1 - hor_sm1):
    atr = atrs_sm1[i]
    if atr <= 0 or np.isnan(atr): continue
    entry = closes_sm1[i]
    if long_mask_sm1[i]:
        tp = entry + (tp_m_sm1 * atr)
        sl = entry - (sl_m_sm1 * atr)
        res = 0
        for j in range(1, hor_sm1 + 1):
            idx = i + j
            if lows_sm1[idx] <= sl: res = -1; break
            elif highs_sm1[idx] >= tp: res = 1; break
        label_long_sm1[i] = res
    if short_mask_sm1[i]:
        tp = entry - (tp_m_sm1 * atr)
        sl = entry + (sl_m_sm1 * atr)
        res = 0
        for j in range(1, hor_sm1 + 1):
            idx = i + j
            if highs_sm1[idx] >= sl: res = -1; break
            elif lows_sm1[idx] <= tp: res = 1; break
        label_short_sm1[i] = res

sm1_clean['target_long'] = label_long_sm1
sm1_clean['target_short'] = label_short_sm1

long_samples = sm1_clean[long_mask_sm1 & (sm1_clean['target_long'] != 0)].copy()
short_samples = sm1_clean[short_mask_sm1 & (sm1_clean['target_short'] != 0)].copy()

kf = KFold(n_splits=5, shuffle=False)
oof_l = pd.Series(0.0, index=long_samples.index)
oof_s = pd.Series(0.0, index=short_samples.index)

lgb_params = {
    'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.025,
    'max_depth': 4, 'num_leaves': 12, 'min_child_samples': 20,
    'feature_fraction': 0.75, 'bagging_fraction': 0.8, 'bagging_freq': 2,
    'verbose': -1, 'random_state': 42
}

for trn_idx, val_idx in kf.split(long_samples):
    trn = lgb.Dataset(long_samples[sm1_features].iloc[trn_idx], label=(long_samples['target_long'].iloc[trn_idx]==1).astype(int))
    val = lgb.Dataset(long_samples[sm1_features].iloc[val_idx], reference=trn)
    m = lgb.train(lgb_params, trn, num_boost_round=130, valid_sets=[val])
    oof_l.iloc[val_idx] = m.predict(long_samples[sm1_features].iloc[val_idx])

for trn_idx, val_idx in kf.split(short_samples):
    trn = lgb.Dataset(short_samples[sm1_features].iloc[trn_idx], label=(short_samples['target_short'].iloc[trn_idx]==1).astype(int))
    val = lgb.Dataset(short_samples[sm1_features].iloc[val_idx], reference=trn)
    m = lgb.train(lgb_params, trn, num_boost_round=130, valid_sets=[val])
    oof_s.iloc[val_idx] = m.predict(short_samples[sm1_features].iloc[val_idx])

long_samples['pred_prob'] = oof_l
short_samples['pred_prob'] = oof_s

# Compute M3 for SM1
long_samples['us_de_2y_spread_z252'] = long_samples['us_2y_z252']
short_samples['us_de_2y_spread_z252'] = short_samples['us_2y_z252']
long_samples['m3_prob'] = m3_model.predict_proba(long_samples[m3_features])[:, 1]
short_samples['m3_prob'] = m3_model.predict_proba(short_samples[m3_features])[:, 1]

# Apply the 5 Recommendations:
# 1. Threshold: SM1 >= 0.430
# 2. Session Gate: 06:00 - 14:00 UTC
# 3. Asian Buffer Gate: dist_asian_hi >= 1.8 ATR
# 4. VWAP Gate: dist_daily_vwap <= 0.20 ATR (longs), >= -0.20 ATR (shorts)
# 5. M3 Macro Gate: >= 0.40
# 6. Strict Wick Dominance: Rejection Wick >= 30% of bar range
long_samples['v_time'] = (long_samples['hour'] >= 6) & (long_samples['hour'] <= 14)
short_samples['v_time'] = (short_samples['hour'] >= 6) & (short_samples['hour'] <= 14)

long_samples['v_asian'] = long_samples['dist_asian_hi'] >= 1.8
short_samples['v_asian'] = short_samples['dist_asian_hi'] >= 1.8

long_samples['v_vwap'] = long_samples['dist_daily_vwap'] <= 0.20
short_samples['v_vwap'] = short_samples['dist_daily_vwap'] >= -0.20

long_samples['v_depth'] = long_samples['long_sweep_depth'] >= 0.06
short_samples['v_depth'] = short_samples['short_sweep_depth'] >= 0.06

long_samples['v_wick'] = long_samples['lower_wick_ratio'] >= 0.30
short_samples['v_wick'] = short_samples['upper_wick_ratio'] >= 0.30

sub_l = long_samples[(long_samples['pred_prob'] >= 0.430) & (long_samples['m3_prob'] >= 0.40) & long_samples['v_time'] & long_samples['v_asian'] & long_samples['v_vwap'] & long_samples['v_depth'] & long_samples['v_wick']].copy()
sub_s = short_samples[(short_samples['pred_prob'] >= 0.430) & (short_samples['m3_prob'] >= 0.40) & short_samples['v_time'] & short_samples['v_asian'] & short_samples['v_vwap'] & short_samples['v_depth'] & short_samples['v_wick']].copy()

def deduplicate_sm1(s, is_long):
    clean = []
    last_p = -999
    for t in s.index:
        pos = sm1_clean.index.get_loc(t)
        if pos - last_p >= 4:
            clean.append(t)
            last_p = pos
    res = s.loc[clean].copy()
    res['direction'] = 'LONG' if is_long else 'SHORT'
    res['is_win'] = (res['target_long' if is_long else 'target_short'] == 1)
    res['pnl_r'] = np.where(res['is_win'], tp_m_sm1, -sl_m_sm1) - spread_penalty_sm1
    return res

sm1_tr_l = deduplicate_sm1(sub_l, True)
sm1_tr_s = deduplicate_sm1(sub_s, False)
sm1_trades = pd.concat([sm1_tr_l, sm1_tr_s]).sort_index()
sm1_trades['engine'] = 'SM1_Swing'
sm1_trades['month'] = sm1_trades.index.to_period('M')

# -------------------------------------------------------------
# 4. COMPILE MONTH-BY-MONTH RESULTS WITH 1% RISK
# -------------------------------------------------------------
months = sorted(list(set(m1_trades['month'].unique()).union(set(sm1_trades['month'].unique()))))

rows_m1 = []
rows_sm1 = []
rows_dual = []

for m in months:
    # M1 stats
    g1 = m1_trades[m1_trades['month'] == m]
    t1 = len(g1)
    if t1 > 0:
        w1 = len(g1[g1['pnl_r'] > 0])
        wr1 = w1 / t1 * 100
        gp1 = g1[g1['pnl_r'] > 0]['pnl_r'].sum()
        gl1 = abs(g1[g1['pnl_r'] < 0]['pnl_r'].sum())
        pf1 = gp1 / gl1 if gl1 > 0 else 99.0
        net_r1 = g1['pnl_r'].sum()
        ret_pct1 = net_r1 * 1.0 # 1% risk per 1R
    else:
        wr1, pf1, net_r1, ret_pct1 = 0, 0, 0, 0
    rows_m1.append({'Month': str(m), 'Trades': t1, 'WR': f"{wr1:.1f}%", 'PF': f"{pf1:.2f}", 'Net_R': net_r1, 'Return_1%': f"{ret_pct1:+.2f}%"})

    # SM1 stats
    gs = sm1_trades[sm1_trades['month'] == m]
    ts = len(gs)
    if ts > 0:
        ws = len(gs[gs['pnl_r'] > 0])
        wrs = ws / ts * 100
        gps = gs[gs['pnl_r'] > 0]['pnl_r'].sum()
        gls = abs(gs[gs['pnl_r'] < 0]['pnl_r'].sum())
        pfs = gps / gls if gls > 0 else 99.0
        net_rs = gs['pnl_r'].sum()
        ret_pcts = net_rs * 1.0 # 1% risk per 1R
    else:
        wrs, pfs, net_rs, ret_pcts = 0, 0, 0, 0
    rows_sm1.append({'Month': str(m), 'Trades': ts, 'WR': f"{wrs:.1f}%", 'PF': f"{pfs:.2f}", 'Net_R': net_rs, 'Return_1%': f"{ret_pcts:+.2f}%"})

    # Dual Combined Portfolio
    g_dual = pd.concat([g1, gs])
    td = len(g_dual)
    if td > 0:
        wd = len(g_dual[g_dual['pnl_r'] > 0])
        wrd = wd / td * 100
        gpd = g_dual[g_dual['pnl_r'] > 0]['pnl_r'].sum()
        gld = abs(g_dual[g_dual['pnl_r'] < 0]['pnl_r'].sum())
        pfd = gpd / gld if gld > 0 else 99.0
        net_rd = g_dual['pnl_r'].sum()
        ret_pctd = net_rd * 1.0
    else:
        wrd, pfd, net_rd, ret_pctd = 0, 0, 0, 0
    rows_dual.append({'Month': str(m), 'Trades': td, 'WR': f"{wrd:.1f}%", 'PF': f"{pfd:.2f}", 'Net_R': net_rd, 'Return_1%': f"{ret_pctd:+.2f}%"})

df_res_m1 = pd.DataFrame(rows_m1)
df_res_sm1 = pd.DataFrame(rows_sm1)
df_res_dual = pd.DataFrame(rows_dual)

print("\n--- SYSTEM 1: M1 CORE MOMENTUM BREAKOUT (1% RISK) ---")
print(df_res_m1.to_string(index=False))
print(f"TOTAL M1: Trades: {m1_trades.shape[0]} | Net R: {m1_trades['pnl_r'].sum():+.2f}R | Total Return: {m1_trades['pnl_r'].sum()*1.0:+.2f}% | PF: {m1_trades[m1_trades['pnl_r']>0]['pnl_r'].sum()/abs(m1_trades[m1_trades['pnl_r']<0]['pnl_r'].sum()):.2f}")

print("\n--- SYSTEM 2: SM1 LIQUIDITY SWING CAPTURE (1% RISK) ---")
print(df_res_sm1.to_string(index=False))
print(f"TOTAL SM1: Trades: {sm1_trades.shape[0]} | Net R: {sm1_trades['pnl_r'].sum():+.2f}R | Total Return: {sm1_trades['pnl_r'].sum()*1.0:+.2f}% | PF: {sm1_trades[sm1_trades['pnl_r']>0]['pnl_r'].sum()/abs(sm1_trades[sm1_trades['pnl_r']<0]['pnl_r'].sum()):.2f}")

print("\n--- COMBINED DUAL-ENGINE PORTFOLIO (1% RISK PER TRADE) ---")
print(df_res_dual.to_string(index=False))
tot_dual = pd.concat([m1_trades, sm1_trades])
gp_d = tot_dual[tot_dual['pnl_r']>0]['pnl_r'].sum()
gl_d = abs(tot_dual[tot_dual['pnl_r']<0]['pnl_r'].sum())
print(f"TOTAL DUAL: Trades: {tot_dual.shape[0]} | Net R: {tot_dual['pnl_r'].sum():+.2f}R | Total Return: {tot_dual['pnl_r'].sum()*1.0:+.2f}% | PF: {gp_d/gl_d:.2f}")

m1_daily = m1_trades.resample('D')['pnl_r'].sum()
sm1_daily = sm1_trades.resample('D')['pnl_r'].sum()
m1_daily.to_frame(name='m1_pnl').to_parquet('research/gbp_m1_daily.parquet')
sm1_daily.to_frame(name='sm1_pnl').to_parquet('research/gbp_sm1_daily.parquet')
print('Exported m1_daily and sm1_daily successfully')
