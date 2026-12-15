import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print(" QUANT RESEARCH: TRACK B - RMR1 (RANGE MEAN-REVERSION IN COMPRESSED REGIMES) ")
print("="*80)

# Load 15m dataset
df = pd.read_csv("gbpusd_15m_mt5.csv", index_col='Time', parse_dates=True)
if df.index.tzinfo is None:
    df.index = df.index.tz_localize('UTC')
else:
    df.index = df.index.tz_convert('UTC')

df.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)
print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")

# 1. Volatility & Trend Indicators
hl = df['High'] - df['Low']
hc = (df['High'] - df['Close'].shift(1)).abs()
lc = (df['Low'] - df['Close'].shift(1)).abs()
tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
df['atr_15'] = tr.rolling(14).mean()
df['atr_baseline'] = df['atr_15'].rolling(96).mean()
df['atr_ratio'] = df['atr_15'] / (df['atr_baseline'] + 1e-9)

# ADX 14 for trend strength
up_move = df['High'] - df['High'].shift(1)
down_move = df['Low'].shift(1) - df['Low']
plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
tr_smooth = tr.rolling(14).mean()
plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).mean() / (tr_smooth + 1e-9))
minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).mean() / (tr_smooth + 1e-9))
dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9))
df['adx_14'] = dx.rolling(14).mean()

# 2. Central Anchors: 20-EMA and Daily Session VWAP
df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['keltner_upper'] = df['ema_20'] + (1.5 * df['atr_15'])
df['keltner_lower'] = df['ema_20'] - (1.5 * df['atr_15'])

# Bollinger Bands (20, 2.0 std)
df['bb_mid'] = df['Close'].rolling(20).mean()
df['bb_std'] = df['Close'].rolling(20).std()
df['bb_upper'] = df['bb_mid'] + (2.0 * df['bb_std'])
df['bb_lower'] = df['bb_mid'] - (2.0 * df['bb_std'])
df['bb_bandwidth'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-9)

# Candlestick anatomy
bar_range = (df['High'] - df['Low']).replace(0, 1e-9)
df['upper_wick_ratio'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / bar_range
df['lower_wick_ratio'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / bar_range
df['body_ratio'] = abs(df['Close'] - df['Open']) / bar_range

# RSI 14
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / (loss + 1e-9)
df['rsi_14'] = 100 - (100 / (1 + rs))

# Session definitions
df['utc_hour'] = df.index.hour
df['is_asia'] = (df['utc_hour'] >= 0) & (df['utc_hour'] <= 5)
df['is_ny_pm'] = (df['utc_hour'] >= 17) & (df['utc_hour'] <= 21)
df['quiet_session'] = df['is_asia'] | df['is_ny_pm']

# 3. Compression Regime Gate:
# ADX < 20 (Non-trending market) AND ATR Ratio < 0.85 (Compressed volatility)
df['is_compressed'] = (df['adx_14'] < 22) & (df['atr_ratio'] < 0.90) & df['quiet_session']

print(f"Total quiet session bars: {df['quiet_session'].sum():,}")
print(f"Total verified compressed bars: {df['is_compressed'].sum():,}")

# 4. Entry Signals:
# LONG MEAN REVERSION:
# Price pierces below Keltner Lower (or BB Lower) and forms a rejection wick (lower wick >= 0.25)
long_trigger = df['is_compressed'] & (df['Low'] <= df['keltner_lower']) & (df['Close'] > df['Low']) & (df['lower_wick_ratio'] >= 0.25) & (df['rsi_14'] <= 40)

# SHORT MEAN REVERSION:
# Price pierces above Keltner Upper (or BB Upper) and forms a rejection wick (upper wick >= 0.25)
short_trigger = df['is_compressed'] & (df['High'] >= df['keltner_upper']) & (df['Close'] < df['High']) & (df['upper_wick_ratio'] >= 0.25) & (df['rsi_14'] >= 60)

# Trade evaluation parameters:
# Target: +1.0R (return to central 20-EMA / mid-band)
# Stop: -0.8R (0.8 * ATR beyond entry)
# Max Hold: 8 bars (2 hours)
tp_mult = 1.0
sl_mult = 0.8
hor = 8
spread_cost = 0.10

df['long_signal'] = long_trigger.astype(int)
df['short_signal'] = short_trigger.astype(int)

print(f"Raw candidate triggers: Longs = {df['long_signal'].sum()}, Shorts = {df['short_signal'].sum()}")

# Evaluate forward outcomes
n_total = len(df)
long_indices = np.where(df['long_signal'] == 1)[0]
short_indices = np.where(df['short_signal'] == 1)[0]

def evaluate_signals(indices, is_long):
    results = []
    clean_idx = []
    last_p = -999
    
    for pos in indices:
        if pos - last_p < 4: # Deduplicate adjacent bars
            continue
        if pos + hor >= n_total:
            continue
            
        entry = df['Close'].iloc[pos]
        atr = df['atr_15'].iloc[pos]
        if atr <= 0 or np.isnan(atr):
            continue
            
        sub = df.iloc[pos+1 : pos+hor+1]
        
        if is_long:
            tp = entry + (tp_mult * atr)
            sl = entry - (sl_mult * atr)
            res = 0
            for h, l in zip(sub['High'].values, sub['Low'].values):
                if l <= sl: res = -1; break
                elif h >= tp: res = 1; break
            if res == 0:
                m2m = (sub['Close'].iloc[-1] - entry) / atr
                res = 1 if m2m >= 0.3 else (-1 if m2m <= -0.3 else 0)
        else:
            tp = entry - (tp_mult * atr)
            sl = entry + (sl_mult * atr)
            res = 0
            for h, l in zip(sub['High'].values, sub['Low'].values):
                if h >= sl: res = -1; break
                elif l <= tp: res = 1; break
            if res == 0:
                m2m = (entry - sub['Close'].iloc[-1]) / atr
                res = 1 if m2m >= 0.3 else (-1 if m2m <= -0.3 else 0)
                
        results.append(res)
        clean_idx.append(df.index[pos])
        last_p = pos
        
    res_df = df.loc[clean_idx].copy()
    res_df['is_win'] = (pd.Series(results, index=clean_idx) == 1)
    res_df['is_loss'] = (pd.Series(results, index=clean_idx) == -1)
    res_df['target'] = results
    return res_df

eval_longs = evaluate_signals(long_indices, True)
eval_shorts = evaluate_signals(short_indices, False)

all_rmr = pd.concat([eval_longs, eval_shorts]).sort_index()

n_t = len(all_rmr)
w = all_rmr['is_win'].sum()
l = all_rmr['is_loss'].sum()
wr = (w / n_t) * 100 if n_t > 0 else 0
gp = w * tp_mult
gl = l * sl_mult
pf = gp / gl if gl > 0 else 99.0
net_r = (w * (tp_mult - spread_cost)) - (l * (sl_mult + spread_cost))

print("\n" + "="*80)
print(f" RMR1 RULE-BASED PERFORMANCE SUMMARY (4-YEAR 15M AUDIT: 2022-2026) ")
print("="*80)
print(f"Total Trades Evaluated: {n_t}")
print(f"Wins: {w} | Losses: {l} | Scratch: {n_t - w - l}")
print(f"Win Rate: {wr:.1f}%")
print(f"Profit Factor: {pf:.2f}")
print(f"Net Return: {net_r:+.1f}R")

# Month-by-month breakdown over last 12 months
all_rmr['month'] = all_rmr.index.to_period('M')
recent_12m = all_rmr.loc['2025-10-01':'2026-10-01']

print("\n--- RMR1 RECENT 12-MONTH PERFORMANCE (1% RISK PER TRADE) ---")
print(f"{'Month':<10} | {'Trades':<8} | {'Win Rate':<10} | {'PF':<8} | {'Net Return'}")
print("-"*60)
for m, grp in recent_12m.groupby('month'):
    m_nt = len(grp)
    m_w = grp['is_win'].sum()
    m_l = grp['is_loss'].sum()
    m_wr = (m_w / m_nt) * 100 if m_nt > 0 else 0
    m_gp = m_w * tp_mult
    m_gl = m_l * sl_mult
    m_pf = m_gp / m_gl if m_gl > 0 else 99.0
    m_net = (m_w * (tp_mult - spread_cost)) - (m_l * (sl_mult + spread_cost))
    print(f"{str(m):<10} | {m_nt:8d} | {m_wr:8.1f}% | {m_pf:8.2f} | {m_net:+6.1f}%")

print("\nFinished Track B (RMR1) Discovery.")
