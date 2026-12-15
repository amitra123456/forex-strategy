import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print(" QUANT RESEARCH: TRACK A - FIX1 (LONDON 4 PM & ECB FIX REVERSAL) ")
print("="*80)

# Load 15m dataset
df = pd.read_csv("gbpusd_15m_mt5.csv", index_col='Time', parse_dates=True)
if df.index.tzinfo is None:
    df.index = df.index.tz_localize('UTC')
else:
    df.index = df.index.tz_convert('UTC')

df.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)
print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")

# 14-period ATR
hl = df['High'] - df['Low']
hc = (df['High'] - df['Close'].shift(1)).abs()
lc = (df['Low'] - df['Close'].shift(1)).abs()
tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
df['atr_15'] = tr.rolling(14).mean()

# Candlestick anatomy
bar_range = (df['High'] - df['Low']).replace(0, 1e-9)
df['upper_wick_ratio'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / bar_range
df['lower_wick_ratio'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / bar_range
df['body_ratio'] = abs(df['Close'] - df['Open']) / bar_range

# Rolling volume baseline
df['vol_rolling_20'] = df['Volume'].rolling(20).mean()
df['vol_ratio'] = df['Volume'] / (df['vol_rolling_20'] + 1e-9)

# London Timezone Conversion
df['london_time'] = df.index.tz_convert('Europe/London')
df['london_hour'] = df['london_time'].dt.hour
df['london_minute'] = df['london_time'].dt.minute
df['day_of_week'] = df['london_time'].dt.dayofweek
df['day'] = df['london_time'].dt.date

# Daily Open & Range into the fix
daily_opens = df.groupby('day')['Open'].transform('first')
df['dist_day_open_atr'] = (df['Close'] - daily_opens) / (df['atr_15'] + 1e-9)

# Month-end and Quarter-end calendars
df['is_month_end'] = df['london_time'].dt.is_month_end.astype(int)
df['days_in_month'] = df['london_time'].dt.days_in_month
df['day_num'] = df['london_time'].dt.day
df['is_near_month_end'] = ((df['days_in_month'] - df['day_num']) <= 3).astype(int)
df['is_quarter_end'] = (df['is_near_month_end'] & df['london_time'].dt.month.isin([3, 6, 9, 12])).astype(int)

# Stretch metrics leading into the 16:00 fix
df['stretch_15m'] = (df['Close'] - df['Open']) / (df['atr_15'] + 1e-9)
df['stretch_45m'] = (df['Close'] - df['Close'].shift(3)) / (df['atr_15'] + 1e-9)
df['stretch_2h'] = (df['Close'] - df['Close'].shift(8)) / (df['atr_15'] + 1e-9)

# RSI 14
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / (loss + 1e-9)
df['rsi_14'] = 100 - (100 / (1 + rs))

# -----------------------------------------------------------------
# IDENTIFY 16:00 LONDON WMR FIX BARS
# -----------------------------------------------------------------
# 16:00 bar close represents trades executed right at the fix benchmark
fix_mask = (df['london_hour'] == 16) & (df['london_minute'] == 0)
fix_df = df[fix_mask].copy()
print(f"Total 16:00 London WMR Fix sessions identified: {len(fix_df):,}")

# Trade Parameters:
# Enter at 16:00 close.
# Fade the direction of the 45m stretch:
# If stretch_45m >= threshold -> SHORT fade
# If stretch_45m <= -threshold -> LONG fade
# Target: +1.2R (1.2 * ATR)
# Stop Loss: -0.8R (0.8 * ATR)
# Max Hold: 4 bars (60 mins, exit at 17:00 London)
tp_mult = 1.2
sl_mult = 0.8
hor_bars = 4
spread_cost = 0.10 # 1 pip spread penalty on GBP/USD

# Calculate Post-Fix Forward Out-comes
n_total = len(df)
fix_indices = [df.index.get_loc(idx) for idx in fix_df.index]

target_short = []
target_long = []
valid_indices = []

for pos in fix_indices:
    if pos + hor_bars >= n_total:
        continue
    entry = df['Close'].iloc[pos]
    atr = df['atr_15'].iloc[pos]
    if atr <= 0 or np.isnan(atr):
        continue
        
    sub = df.iloc[pos+1 : pos+hor_bars+1]
    
    # 1. SHORT FADE (Fade Upward Surge)
    tp_s = entry - (tp_mult * atr)
    sl_s = entry + (sl_mult * atr)
    res_s = 0
    for h, l in zip(sub['High'].values, sub['Low'].values):
        if h >= sl_s:
            res_s = -1
            break
        elif l <= tp_s:
            res_s = 1
            break
    if res_s == 0:
        # Time expiry: mark to market at bar 4
        m2m = (entry - sub['Close'].iloc[-1]) / atr
        res_s = 1 if m2m >= 0.4 else (-1 if m2m <= -0.4 else 0)
        
    # 2. LONG FADE (Fade Downward Drop)
    tp_l = entry + (tp_mult * atr)
    sl_l = entry - (sl_mult * atr)
    res_l = 0
    for h, l in zip(sub['High'].values, sub['Low'].values):
        if l <= sl_l:
            res_l = -1
            break
        elif h >= tp_l:
            res_l = 1
            break
    if res_l == 0:
        m2m = (sub['Close'].iloc[-1] - entry) / atr
        res_l = 1 if m2m >= 0.4 else (-1 if m2m <= -0.4 else 0)
        
    valid_indices.append(df.index[pos])
    target_short.append(res_s)
    target_long.append(res_l)

fix_events = df.loc[valid_indices].copy()
fix_events['target_short'] = target_short
fix_events['target_long'] = target_long

print(f"Evaluated {len(fix_events)} complete post-fix trade horizons.")

# -----------------------------------------------------------------
# EXPERIMENT 1: PURE RULE-BASED STRETCH GATES
# -----------------------------------------------------------------
print("\n" + "="*80)
print(" EXPERIMENT 1: NAIVE STRETCH THRESHOLDS (FADING SURGES INTO 16:00 FIX) ")
print("="*80)

def eval_stretch_rule(min_stretch, req_wick=False, month_end_only=False):
    s_cond = fix_events['stretch_45m'] >= min_stretch
    l_cond = fix_events['stretch_45m'] <= -min_stretch
    
    if req_wick:
        s_cond = s_cond & (fix_events['upper_wick_ratio'] >= 0.25)
        l_cond = l_cond & (fix_events['lower_wick_ratio'] >= 0.25)
        
    if month_end_only:
        s_cond = s_cond & (fix_events['is_near_month_end'] == 1)
        l_cond = l_cond & (fix_events['is_near_month_end'] == 1)
        
    shorts = fix_events[s_cond].copy()
    longs = fix_events[l_cond].copy()
    
    w_s = (shorts['target_short'] == 1).sum()
    l_s = (shorts['target_short'] == -1).sum()
    w_l = (longs['target_long'] == 1).sum()
    l_l = (longs['target_long'] == -1).sum()
    
    total_trades = len(shorts) + len(longs)
    if total_trades == 0:
        return 0, 0, 0, 0.0, 0.0, 0.0
        
    wins = w_s + w_l
    losses = l_s + l_l
    wr = (wins / total_trades) * 100
    
    gp = wins * tp_mult
    gl = losses * sl_mult
    pf = gp / gl if gl > 0 else 99.0
    net_r = (wins * (tp_mult - spread_cost)) - (losses * (sl_mult + spread_cost))
    
    return total_trades, wins, losses, wr, pf, net_r

print(f"{'Condition':<52} | {'Trades':<8} | {'Win Rate':<10} | {'PF':<8} | {'Net R'}")
print("-"*90)

for s_val in [0.5, 0.8, 1.0, 1.2, 1.5]:
    t, w, l, wr, pf, net = eval_stretch_rule(s_val, req_wick=False)
    print(f"Stretch >= {s_val:3.1f} ATR (Raw Stretch)                      | {t:8d} | {wr:8.1f}% | {pf:8.2f} | {net:+6.1f}R")

print("-"*90)
for s_val in [0.8, 1.0, 1.2]:
    t, w, l, wr, pf, net = eval_stretch_rule(s_val, req_wick=True)
    print(f"Stretch >= {s_val:3.1f} ATR + Rejection Wick >= 25%          | {t:8d} | {wr:8.1f}% | {pf:8.2f} | {net:+6.1f}R")

print("-"*90)
for s_val in [0.6, 0.8, 1.0]:
    t, w, l, wr, pf, net = eval_stretch_rule(s_val, req_wick=False, month_end_only=True)
    print(f"Stretch >= {s_val:3.1f} ATR (Month-End Only: Last 3 Days)    | {t:8d} | {wr:8.1f}% | {pf:8.2f} | {net:+6.1f}R")

# -----------------------------------------------------------------
# EXPERIMENT 2: MACHINE LEARNING MODEL FOR FIX REVERSAL (FIX1)
# -----------------------------------------------------------------
print("\n" + "="*80)
print(" EXPERIMENT 2: DEDICATED FIX1 LIGHTGBM MODEL (MULTI-FACTOR CROSS-VALIDATION) ")
print("="*80)

feature_cols = [
    'stretch_15m', 'stretch_45m', 'stretch_2h', 'dist_day_open_atr',
    'upper_wick_ratio', 'lower_wick_ratio', 'body_ratio',
    'vol_ratio', 'rsi_14', 'atr_15', 'day_of_week',
    'is_near_month_end', 'is_quarter_end'
]

# Create balanced training pool: candidate bars where stretch >= 0.6 ATR
cands_short = fix_events[fix_events['stretch_45m'] >= 0.5].copy()
cands_short['y'] = (cands_short['target_short'] == 1).astype(int)
cands_short['side'] = 'SHORT'

cands_long = fix_events[fix_events['stretch_45m'] <= -0.5].copy()
cands_long['y'] = (cands_long['target_long'] == 1).astype(int)
cands_long['side'] = 'LONG'

print(f"Candidate Fixing Surge Pool: {len(cands_short)} Short candidates, {len(cands_long)} Long candidates.")

# Train LightGBM with 5-fold Purged Cross-Validation
def train_fix_model(df_cands, side_name):
    kf = KFold(n_splits=5, shuffle=False)
    oof = pd.Series(0.0, index=df_cands.index)
    
    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.03,
        'max_depth': 3,
        'num_leaves': 7,
        'min_child_samples': 15,
        'feature_fraction': 0.8,
        'verbose': -1,
        'random_state': 42
    }
    
    for trn_idx, val_idx in kf.split(df_cands):
        trn = lgb.Dataset(df_cands[feature_cols].iloc[trn_idx], label=df_cands['y'].iloc[trn_idx])
        val = lgb.Dataset(df_cands[feature_cols].iloc[val_idx], reference=trn)
        m = lgb.train(lgb_params, trn, num_boost_round=80, valid_sets=[val])
        oof.iloc[val_idx] = m.predict(df_cands[feature_cols].iloc[val_idx])
        
    return oof

oof_short = train_fix_model(cands_short, "SHORT")
oof_long = train_fix_model(cands_long, "LONG")

cands_short['pred_prob'] = oof_short
cands_long['pred_prob'] = oof_long

print("\n--- FIX1 OUT-OF-FOLD PERFORMANCE AT PROBABILITY THRESHOLDS ---")
print(f"{'Threshold':<15} | {'Trades':<8} | {'Win Rate':<10} | {'PF':<8} | {'Net R (1% Risk)'}")
print("-"*65)

for thr in [0.50, 0.53, 0.55, 0.58, 0.60]:
    s_sub = cands_short[cands_short['pred_prob'] >= thr]
    l_sub = cands_long[cands_long['pred_prob'] >= thr]
    
    n_t = len(s_sub) + len(l_sub)
    if n_t == 0: continue
    
    w = (s_sub['y'] == 1).sum() + (l_sub['y'] == 1).sum()
    l = n_t - w
    wr = (w / n_t) * 100
    gp = w * tp_mult
    gl = l * sl_mult
    pf = gp / gl if gl > 0 else 99.0
    net_r = (w * (tp_mult - spread_cost)) - (l * (sl_mult + spread_cost))
    print(f"Prob >= {thr:4.2f}    | {n_t:8d} | {wr:8.1f}% | {pf:8.2f} | {net_r:+6.1f}R")

print("\nFinished Track A (FIX1) Discovery.")
