import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 1. LOAD DATA & CALCULATE INDICATORS
df = pd.read_parquet('data/GBPUSD_M1.parquet')

# Daily VWAP Calculation
df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
df['vol_price'] = df['typical_price'] * df['tick_volume']
df['date'] = df['time'].dt.date
df['cum_vol_price'] = df.groupby('date')['vol_price'].cumsum()
df['cum_vol'] = df.groupby('date')['tick_volume'].cumsum()
df['vwap'] = df['cum_vol_price'] / df['cum_vol']

# Feature Engineering
df['ma20'] = df['close'].ewm(span=20, adjust=False).mean()
high_low = df['high'] - df['low']
high_close = np.abs(df['high'] - df['close'].shift())
low_close = np.abs(df['low'] - df['close'].shift())
tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean() * 10000

delta = df['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['rsi'] = 100 - (100 / (1 + rs))

# Distance features
df['dist_to_vwap'] = (df['close'] - df['vwap']) * 10000
df['max_dist_30'] = df['dist_to_vwap'].rolling(30).max()
df['min_dist_30'] = df['dist_to_vwap'].rolling(30).min()

df['body_size'] = np.abs(df['close'] - df['open']) * 10000
df['hour'] = df['time'].dt.hour
df['tick_vol'] = df['tick_volume']

# 2. SIGNAL LOGIC (London & NY only: 07:00 to 16:00 UTC)
df['session_valid'] = ((df['hour'] >= 7) & (df['hour'] <= 16)).astype(int)

df['signal'] = 0
# Long: 20 EMA > VWAP. Trend was at least +8 pips away from VWAP recently. Price drops, touches VWAP (Low <= VWAP), but rejects (Close > VWAP).
long_cond = (df['session_valid'] == 1) & (df['ma20'] > df['vwap']) & (df['max_dist_30'] > 8.0) & (df['low'] <= df['vwap']) & (df['close'] > df['vwap'])
df.loc[long_cond, 'signal'] = 1

# Short: 20 EMA < VWAP. Trend was at least -8 pips away from VWAP recently. Price rises, touches VWAP (High >= VWAP), but rejects (Close < VWAP).
short_cond = (df['session_valid'] == 1) & (df['ma20'] < df['vwap']) & (df['min_dist_30'] < -8.0) & (df['high'] >= df['vwap']) & (df['close'] < df['vwap'])
df.loc[short_cond, 'signal'] = -1

# Extract Base Trades
base_trades = []
arr_open = df['open'].values
arr_high = df['high'].values
arr_low = df['low'].values
arr_sig = df['signal'].values
hold_bars = 120

for i in range(30, len(df) - hold_bars):
    if arr_sig[i] != 0:
        base_trades.append({
            'idx': i,
            'pos_type': arr_sig[i],
            'atr': df['atr'].iloc[i],
            'body_size': df['body_size'].iloc[i],
            'rsi': df['rsi'].iloc[i],
            'hour': df['hour'].iloc[i],
            'tick_vol': df['tick_vol'].iloc[i],
            'dist_ma20_vwap': (df['ma20'].iloc[i] - df['vwap'].iloc[i]) * 10000
        })

# 3. CHRONOLOGICAL SPLIT (70% Train, 30% Test)
split_idx = int(len(base_trades) * 0.7)
train_base = base_trades[:split_idx]
test_base = base_trades[split_idx:]

print(f"Base Signals Extracted | Train Set: {len(train_base)} | Test Set: {len(test_base)}")

# 4. SL / TP OPTIMIZATION ON TRAIN SET ONLY
def simulate_trades(trades_list, sl_pips, tp_pips, spread_pips=0.6): # GBPUSD spread ~0.6
    resolved = []
    trade_end_idx = 0
    for t in trades_list:
        i = t['idx']
        if i <= trade_end_idx: continue
        
        pos_type = t['pos_type']
        entry_price = arr_open[i+1]
        
        if pos_type == 1:
            entry_price += (spread_pips / 10000.0)
            sl = entry_price - (sl_pips / 10000.0)
            tp = entry_price + (tp_pips / 10000.0)
        else:
            entry_price -= (spread_pips / 10000.0)
            sl = entry_price + (sl_pips / 10000.0)
            tp = entry_price - (tp_pips / 10000.0)
            
        pnl = 0
        end_j = i + hold_bars
        for j in range(i+1, i+hold_bars):
            curr_h = arr_high[j]
            curr_l = arr_low[j]
            if pos_type == 1:
                if curr_l <= sl: pnl = -sl_pips; end_j = j; break
                elif curr_h >= tp: pnl = tp_pips; end_j = j; break
            else:
                if curr_h >= sl: pnl = -sl_pips; end_j = j; break
                elif curr_l <= tp: pnl = tp_pips; end_j = j; break
                
        if pnl == 0:
            close_price = arr_open[i+hold_bars]
            pnl = (close_price - entry_price) * 10000.0 if pos_type == 1 else (entry_price - close_price) * 10000.0
            
        res = t.copy()
        res['actual_pnl'] = pnl
        res['target'] = 1 if pnl > 0 else 0
        resolved.append(res)
        trade_end_idx = end_j
        
    return pd.DataFrame(resolved)

best_sl = 0
best_tp = 0
best_train_pnl = -9999

print("\n--- Optimizing SL/TP on TRAIN SET ---")
for sl in [8.0, 10.0, 12.0, 15.0]:
    for tp in [4.0, 6.0, 8.0, 10.0]:
        df_train_sim = simulate_trades(train_base, sl, tp)
        if len(df_train_sim) == 0: continue
        wr = df_train_sim['target'].mean()
        pnl = df_train_sim['actual_pnl'].sum()
        if pnl > best_train_pnl:
            best_train_pnl = pnl
            best_sl = sl
            best_tp = tp

print(f"Optimal Parameters Found (Train Set): SL={best_sl}, TP={best_tp} (Train PnL: {best_train_pnl:.1f})")

# 5. TRAIN ML MODEL ON OPTIMAL PARAMETERS
df_train_final = simulate_trades(train_base, best_sl, best_tp)
X_train = df_train_final[['pos_type', 'atr', 'body_size', 'rsi', 'hour', 'tick_vol', 'dist_ma20_vwap']]
y_train = df_train_final['target']

model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

# 6. OOS EVALUATION (ZERO LEAKAGE)
df_test = simulate_trades(test_base, best_sl, best_tp)
X_test = df_test[['pos_type', 'atr', 'body_size', 'rsi', 'hour', 'tick_vol', 'dist_ma20_vwap']]
y_test = df_test['target']
pnl_test = df_test['actual_pnl']

print("\n--- BASELINE OOS PERFORMANCE (NO ML) ---")
print(f"Trades Taken: {len(df_test)}")
print(f"Win Rate: {y_test.mean():.1%}")
print(f"Net PnL: {pnl_test.sum():.1f} pips")

print("\n--- XGBOOST FILTERED OOS PERFORMANCE ---")
y_pred_proba = model.predict_proba(X_test)[:, 1]

for threshold in [0.50, 0.55, 0.60]:
    accepted = (y_pred_proba >= threshold)
    if accepted.sum() > 0:
        filt_pnl = pnl_test[accepted]
        wr = y_test[accepted].mean()
        pnl_curve = filt_pnl.cumsum()
        max_dd = (np.maximum.accumulate(pnl_curve) - pnl_curve).max()
        print(f"Threshold {threshold:.2f} -> Trades: {accepted.sum()} | Win Rate: {wr:.1%} | Net PnL: {filt_pnl.sum():.1f} pips | Max DD: {max_dd:.1f}")

