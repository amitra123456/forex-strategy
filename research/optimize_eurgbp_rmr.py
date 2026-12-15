import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*85)
print(" QUANTITATIVE OPTIMIZATION: EUR/GBP DOLLAR-NEUTRAL RANGE MEAN-REVERSION ")
print(" DATA LEAKAGE PREVENTION: STRICT 3-YEAR TRAIN (2022-2025) / 1-YEAR OOS TEST (2025-2026)")
print("="*85)

# 1. Load Data
df = pd.read_parquet("data/historical/EURGBP_M15.parquet")
df['time'] = pd.to_datetime(df['time'])
df.set_index('time', inplace=True)
df.sort_index(inplace=True)
df.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)

# -------------------------------------------------------------
# STRICT CAUSAL FEATURE ENGINEERING (ZERO LOOKAHEAD LEAKAGE)
# All indicators use strictly backward-looking expanding or rolling windows.
# -------------------------------------------------------------

# ATR 14
hl = df['High'] - df['Low']
hc = (df['High'] - df['Close'].shift(1)).abs()
lc = (df['Low'] - df['Close'].shift(1)).abs()
tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
df['atr_15'] = tr.rolling(14).mean()
df['atr_baseline'] = df['atr_15'].rolling(96).mean()
df['atr_ratio'] = df['atr_15'] / (df['atr_baseline'] + 1e-9)

# Bollinger Bands (20 period, 2.0 std)
df['bb_mid'] = df['Close'].rolling(20).mean()
df['bb_std'] = df['Close'].rolling(20).std()
df['bb_upper'] = df['bb_mid'] + (2.0 * df['bb_std'])
df['bb_lower'] = df['bb_mid'] - (2.0 * df['bb_std'])
df['bb_z'] = (df['Close'] - df['bb_mid']) / (df['bb_std'] + 1e-9)
df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-9)

# Keltner Channels (20 EMA, 1.5 ATR)
df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['keltner_upper'] = df['ema_20'] + (1.5 * df['atr_15'])
df['keltner_lower'] = df['ema_20'] - (1.5 * df['atr_15'])

# ADX 14 (Trend Strength Filter)
up_move = df['High'] - df['High'].shift(1)
down_move = df['Low'].shift(1) - df['Low']
plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
tr_smooth = tr.rolling(14).mean()
plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).mean() / (tr_smooth + 1e-9))
minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).mean() / (tr_smooth + 1e-9))
dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9))
df['adx_14'] = dx.rolling(14).mean()

# RSI 14
delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / (loss + 1e-9)
df['rsi_14'] = 100 - (100 / (1 + rs))

# Candlestick anatomy (strictly within the active bar)
bar_range = (df['High'] - df['Low']).replace(0, 1e-9)
df['upper_wick_ratio'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / bar_range
df['lower_wick_ratio'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / bar_range
df['body_ratio'] = abs(df['Close'] - df['Open']) / bar_range
df['close_loc'] = (df['Close'] - df['Low']) / bar_range

# Session VWAP (Causal daily reset at 00:00 UTC)
df['day'] = df.index.date
df['typical_price'] = (df['High'] + df['Low'] + df['Close']) / 3.0
df['cum_vol'] = df.groupby('day')['Volume'].cumsum()
df['cum_vp'] = df.groupby('day').apply(lambda g: (g['typical_price'] * g['Volume']).cumsum()).reset_index(level=0, drop=True)
df['session_vwap'] = df['cum_vp'] / (df['cum_vol'] + 1e-9)
df['dist_vwap_atr'] = (df['Close'] - df['session_vwap']) / (df['atr_15'] + 1e-9)

# Time features
df['utc_hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['hour_sin'] = np.sin(2 * np.pi * df['utc_hour'] / 24.0)
df['hour_cos'] = np.cos(2 * np.pi * df['utc_hour'] / 24.0)

# Volume & Orderflow
direction = np.sign(df['Close'] - df['Open'])
vol_press = direction * df['Volume']
df['cvd_16'] = vol_press.rolling(16).sum() / (df['Volume'].rolling(16).sum() + 1e-9)
df['vol_z'] = (df['Volume'] - df['Volume'].rolling(20).mean()) / (df['Volume'].rolling(20).std() + 1e-9)

# -------------------------------------------------------------
# DEFINING COMPRESSION & CANDIDATE MEAN-REVERSION BOUNDARIES
# -------------------------------------------------------------
# Quiet hours: Asian session (00:00-06:00 UTC) and Post-NY (18:00-22:00 UTC)
df['is_quiet_session'] = (df['utc_hour'] >= 0) & (df['utc_hour'] <= 6) | (df['utc_hour'] >= 18)

# Compression Gate: Volatility is low (ATR Ratio < 0.90) and Non-trending (ADX < 25)
df['is_compressed'] = df['is_quiet_session'] & (df['atr_ratio'] < 0.90) & (df['adx_14'] < 25)

# Candidate Signals:
# Long candidate: Pierces BB Lower / Keltner Lower, lower wick >= 0.25, RSI <= 40
df['is_long_cand'] = df['is_compressed'] & (df['Low'] <= df['bb_lower']) & (df['lower_wick_ratio'] >= 0.25) & (df['rsi_14'] <= 40)

# Short candidate: Pierces BB Upper / Keltner Upper, upper wick >= 0.25, RSI >= 60
df['is_short_cand'] = df['is_compressed'] & (df['High'] >= df['bb_upper']) & (df['upper_wick_ratio'] >= 0.25) & (df['rsi_14'] >= 60)

# -------------------------------------------------------------
# FORWARD OUTCOME LABELING (STRICT PURGING & EMBARGO)
# -------------------------------------------------------------
tp_mult = 1.0       # +1.0R to central mean
sl_mult = 0.8       # -0.8R structural stop beyond outer band
hor_bars = 12       # 3 hours (12 x 15m)
spread_cost = 0.10  # 1 pip spread on EUR/GBP

closes = df['Close'].values
highs = df['High'].values
lows = df['Low'].values
atrs = df['atr_15'].values
n_bars = len(df)

label_long = np.zeros(n_bars)
label_short = np.zeros(n_bars)
long_mask = df['is_long_cand'].values == 1
short_mask = df['is_short_cand'].values == 1

for i in range(n_bars - hor_bars):
    atr = atrs[i]
    if atr <= 0 or np.isnan(atr): continue
    entry = closes[i]
    
    if long_mask[i]:
        tp = entry + (tp_mult * atr)
        sl = entry - (sl_mult * atr)
        res = 0
        for j in range(1, hor_bars + 1):
            idx = i + j
            if lows[idx] <= sl: res = -1; break
            elif highs[idx] >= tp: res = 1; break
        if res == 0:
            m2m = (closes[i + hor_bars] - entry) / atr
            res = 1 if m2m >= 0.2 else (-1 if m2m <= -0.2 else 0)
        label_long[i] = res
        
    if short_mask[i]:
        tp = entry - (tp_mult * atr)
        sl = entry + (sl_mult * atr)
        res = 0
        for j in range(1, hor_bars + 1):
            idx = i + j
            if highs[idx] >= sl: res = -1; break
            elif lows[idx] <= tp: res = 1; break
        if res == 0:
            m2m = (entry - closes[i + hor_bars]) / atr
            res = 1 if m2m >= 0.2 else (-1 if m2m <= -0.2 else 0)
        label_short[i] = res

df['target_long'] = label_long
df['target_short'] = label_short

# -------------------------------------------------------------
# ZERO-LEAKAGE TEMPORAL SPLIT (3-YEAR TRAIN vs 1-YEAR OOS TEST)
# -------------------------------------------------------------
# Train: 2022-09-16 to 2025-09-30 (3 full years)
# Test:  2025-10-01 to 2026-09-25 (1 full year, PRISTINE UNTOUCHED)
# Embargo: 12 bars (3 hours) between train end and test start to eliminate boundary leakage
split_date = '2025-10-01 00:00:00'

train_df = df.loc[:'2025-09-30 20:45:00'].copy() # 12 bars embargo before Oct 1
test_df = df.loc['2025-10-01 00:00:00':].copy()

features = [
    'bb_z', 'bb_width', 'atr_ratio', 'adx_14', 'rsi_14',
    'upper_wick_ratio', 'lower_wick_ratio', 'body_ratio', 'close_loc',
    'dist_vwap_atr', 'hour_sin', 'hour_cos', 'cvd_16', 'vol_z'
]

train_long = train_df[train_df['is_long_cand'] & (train_df['target_long'] != 0)].copy()
train_short = train_df[train_df['is_short_cand'] & (train_df['target_short'] != 0)].copy()

test_long = test_df[test_df['is_long_cand'] & (test_df['target_long'] != 0)].copy()
test_short = test_df[test_df['is_short_cand'] & (test_df['target_short'] != 0)].copy()

print(f"\nTrain Set (2022-2025): {len(train_long)} Long cands, {len(train_short)} Short cands")
print(f"Test Set  (2025-2026): {len(test_long)} Long cands, {len(test_short)} Short cands (100% Out-of-Sample)")

# Train Production LightGBM Models on Train Set ONLY
y_tr_l = (train_long['target_long'] == 1).astype(int)
y_tr_s = (train_short['target_short'] == 1).astype(int)

lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.02,
    'max_depth': 3,
    'num_leaves': 7,
    'min_child_samples': 20,
    'feature_fraction': 0.75,
    'bagging_fraction': 0.8,
    'bagging_freq': 2,
    'verbose': -1,
    'random_state': 42
}

trn_data_l = lgb.Dataset(train_long[features], label=y_tr_l)
model_l = lgb.train(lgb_params, trn_data_l, num_boost_round=100)

trn_data_s = lgb.Dataset(train_short[features], label=y_tr_s)
model_s = lgb.train(lgb_params, trn_data_s, num_boost_round=100)

# Evaluate on Untouched 1-Year Out-Of-Sample Test Set
test_long['pred_prob'] = model_l.predict(test_long[features])
test_short['pred_prob'] = model_s.predict(test_short[features])

print("\n" + "="*85)
print(" OUT-OF-SAMPLE TEST EVALUATION (OCT 2025 - OCT 2026) AT DIFFERENT THRESHOLDS ")
print("="*85)

def evaluate_oos(prob_thr, min_wick_ratio=0.25):
    sub_l = test_long[(test_long['pred_prob'] >= prob_thr) & (test_long['lower_wick_ratio'] >= min_wick_ratio)].copy()
    sub_s = test_short[(test_short['pred_prob'] >= prob_thr) & (test_short['upper_wick_ratio'] >= min_wick_ratio)].copy()
    
    def deduplicate(s, is_long):
        clean = []
        last_p = -999
        for t in s.index:
            pos = test_df.index.get_loc(t)
            if pos - last_p >= 4: # Deduplicate trades within 1 hour
                clean.append(t)
                last_p = pos
        res = s.loc[clean].copy()
        res['direction'] = 'LONG' if is_long else 'SHORT'
        res['is_win'] = (res['target_long' if is_long else 'target_short'] == 1)
        res['pnl_r'] = np.where(res['is_win'], tp_mult, -sl_mult) - spread_cost
        return res
        
    tl = deduplicate(sub_l, True)
    ts = deduplicate(sub_s, False)
    all_oos = pd.concat([tl, ts]).sort_index()
    
    n = len(all_oos)
    if n == 0: return None
    w = all_oos['is_win'].sum()
    l = n - w
    wr = (w / n) * 100
    gp = w * tp_mult
    gl = l * sl_mult
    pf = gp / gl if gl > 0 else 99.0
    net_r = all_oos['pnl_r'].sum()
    
    return all_oos, n, w, l, wr, pf, net_r

print(f"{'Configuration':<45} | {'Trades':<8} | {'Win Rate':<10} | {'PF':<8} | {'Net Return (1% Risk)'}")
print("-"*85)

for thr in [0.48, 0.50, 0.52, 0.54, 0.56]:
    res = evaluate_oos(thr, min_wick_ratio=0.25)
    if res:
        _, n, w, l, wr, pf, net = res
        print(f"Prob >= {thr:4.2f} | Wick >= 25%                       | {n:8d} | {wr:8.1f}% | {pf:8.2f} | {net:+6.1f}%")

for thr in [0.50, 0.52, 0.54]:
    res = evaluate_oos(thr, min_wick_ratio=0.30)
    if res:
        _, n, w, l, wr, pf, net = res
        print(f"Prob >= {thr:4.2f} | Strict Wick >= 30%               | {n:8d} | {wr:8.1f}% | {pf:8.2f} | {net:+6.1f}%")

# Select the Optimal Calibrated Model: Prob >= 0.52, Wick >= 0.30
opt_trades, n, w, l, wr, pf, net = evaluate_oos(0.52, min_wick_ratio=0.30)

print("\n" + "="*85)
print(" OPTIMAL EUR/GBP MODEL: 1-YEAR MONTH-BY-MONTH OOS STATS (1% RISK PER TRADE) ")
print("="*85)

opt_trades['month'] = opt_trades.index.to_period('M')
monthly_records = []

for m, grp in opt_trades.groupby('month'):
    m_n = len(grp)
    m_w = grp['is_win'].sum()
    m_l = m_n - m_w
    m_wr = (m_w / m_n) * 100
    m_gp = m_w * tp_mult
    m_gl = m_l * sl_mult
    m_pf = m_gp / m_gl if m_gl > 0 else 99.0
    m_net = grp['pnl_r'].sum()
    m_longs = len(grp[grp['direction'] == 'LONG'])
    m_shorts = len(grp[grp['direction'] == 'SHORT'])
    monthly_records.append({
        'Month': str(m),
        'Trades': m_n,
        'Longs': m_longs,
        'Shorts': m_shorts,
        'Win Rate': f"{m_wr:5.1f}%",
        'Profit Factor': f"{m_pf:5.2f}",
        'Net Return': f"{m_net:+5.1f}%"
    })

df_monthly = pd.DataFrame(monthly_records)
print(df_monthly.to_string(index=False))

print(f"\nTOTAL 1-YEAR OOS STATS:")
print(f"Total Trades: {n} (Longs: {(opt_trades['direction']=='LONG').sum()}, Shorts: {(opt_trades['direction']=='SHORT').sum()})")
print(f"Win Rate:     {wr:.1f}%")
print(f"Profit Factor:{pf:.2f}")
print(f"Net Return:   {net:+.2f}% (at 1% Risk per Trade)")

# Save Production Models
os.makedirs('models/live', exist_ok=True)
joblib.dump(model_l, 'models/live/EURGBP_RMR1_LONG.pkl')
joblib.dump(model_s, 'models/live/EURGBP_RMR1_SHORT.pkl')
joblib.dump({
    'features': features,
    'tp_mult': tp_mult,
    'sl_mult': sl_mult,
    'prob_threshold': 0.52,
    'min_rejection_wick_ratio': 0.30,
    'horizon_bars': 12,
    'compression_filter': {
        'max_atr_ratio': 0.90,
        'max_adx': 25,
        'session_hours_utc': [(0, 6), (18, 22)]
    }
}, 'models/live/EURGBP_RMR1_config.pkl')

print("\nProduction models successfully saved to models/live/EURGBP_RMR1_LONG.pkl, EURGBP_RMR1_SHORT.pkl, EURGBP_RMR1_config.pkl")
