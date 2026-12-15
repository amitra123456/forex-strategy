import pandas as pd
import numpy as np
import xgboost as xgb

df = pd.read_parquet('data/EURUSD_M1.parquet')

# We need the ml_df logic from before
def build_dataset_with_pnl(df, tp_pips=3.0, sl_pips=15.0, spread_pips=0.4, hold_bars=120):
    df['ma'] = df['close'].rolling(20).mean()
    df['std'] = df['close'].rolling(20).std()
    df['upper'] = df['ma'] + (2.0 * df['std'])
    df['lower'] = df['ma'] - (2.0 * df['std'])
    df['bb_width'] = (df['upper'] - df['lower']) * 10000
    df['dist_to_ma'] = (df['close'] - df['ma']) * 10000
    
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean() * 10000
    
    df['body_size'] = np.abs(df['close'] - df['open']) * 10000
    df['wick_upper'] = (df['high'] - df[['open', 'close']].max(axis=1)) * 10000
    df['wick_lower'] = (df[['open', 'close']].min(axis=1) - df['low']) * 10000
    
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    df['hour'] = df['time'].dt.hour
    df['session_valid'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df['session_valid'] = np.where(df['hour'] == 21, 0, df['session_valid'])
    
    df['signal'] = 0
    df.loc[(df['low'] < df['lower']) & (df['close'] > df['lower']) & (df['session_valid'] == 1), 'signal'] = 1
    df.loc[(df['high'] > df['upper']) & (df['close'] < df['upper']) & (df['session_valid'] == 1), 'signal'] = -1
    
    dataset = []
    in_trade = False
    
    arr_open = df['open'].values
    arr_high = df['high'].values
    arr_low = df['low'].values
    arr_sig = df['signal'].values
    
    for i in range(20, len(df) - hold_bars):
        if not in_trade and arr_sig[i] != 0:
            pos_type = arr_sig[i]
            entry_price = arr_open[i+1]
            features = {
                'pos_type': pos_type,
                'bb_width': df['bb_width'].iloc[i],
                'dist_to_ma': df['dist_to_ma'].iloc[i],
                'atr': df['atr'].iloc[i],
                'body_size': df['body_size'].iloc[i],
                'wick_upper': df['wick_upper'].iloc[i],
                'wick_lower': df['wick_lower'].iloc[i],
                'rsi': df['rsi'].iloc[i],
                'hour': df['hour'].iloc[i]
            }
            
            if pos_type == 1:
                entry_price += (spread_pips / 10000.0)
                sl = entry_price - (sl_pips / 10000.0)
                tp = entry_price + (tp_pips / 10000.0)
            else:
                entry_price -= (spread_pips / 10000.0)
                sl = entry_price + (sl_pips / 10000.0)
                tp = entry_price - (tp_pips / 10000.0)
                
            in_trade = True
            
            pnl = 0
            target_hit = 0
            for j in range(i+1, min(i+hold_bars, len(df))): 
                curr_h = arr_high[j]
                curr_l = arr_low[j]
                
                if pos_type == 1:
                    if curr_l <= sl: pnl = -sl_pips; in_trade = False; break
                    elif curr_h >= tp: pnl = tp_pips; target_hit = 1; in_trade = False; break
                else:
                    if curr_h >= sl: pnl = -sl_pips; in_trade = False; break
                    elif curr_l <= tp: pnl = tp_pips; target_hit = 1; in_trade = False; break
            
            if in_trade:
                close_price = arr_open[i+hold_bars]
                if pos_type == 1: pnl = (close_price - entry_price) * 10000.0
                else: pnl = (entry_price - close_price) * 10000.0
                in_trade = False
                
            features['target'] = target_hit
            features['actual_pnl'] = pnl
            dataset.append(features)
    return pd.DataFrame(dataset)

ml_df = build_dataset_with_pnl(df).dropna()

split_idx = int(len(ml_df) * 0.7)
train_df = ml_df.iloc[:split_idx]
test_df = ml_df.iloc[split_idx:]

X_train = train_df.drop(columns=['target', 'actual_pnl'])
y_train = train_df['target']
X_test = test_df.drop(columns=['target', 'actual_pnl'])
y_test = test_df['target']

model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

y_pred_proba = model.predict_proba(X_test)[:, 1]

# Filter accepted trades
threshold = 0.58
accepted = (y_pred_proba >= threshold)

accepted_df = X_test[accepted].copy()
accepted_df['target'] = y_test[accepted]
accepted_df['actual_pnl'] = test_df['actual_pnl'][accepted]

wins = accepted_df[accepted_df['target'] == 1]
losses = accepted_df[accepted_df['target'] == 0]

print(f"Accepted Wins: {len(wins)}")
print(f"Accepted Losses: {len(losses)}")
print("\n--- Feature Medians Comparison (Wins vs Losses) ---")
for col in X_train.columns:
    if col == 'pos_type': continue
    w_med = wins[col].median()
    l_med = losses[col].median()
    print(f"{col:>12}: Win={w_med:.3f} | Loss={l_med:.3f}")

print("\n--- Distribution of Losses by Hour ---")
print(losses['hour'].value_counts().sort_index())

print("\n--- Deep Dive into Extreme Losses ---")
extreme_losses = losses[losses['actual_pnl'] <= -15.0]
print(f"Total Full 15-pip Stop Outs: {len(extreme_losses)} (out of {len(losses)} total losses)")
if len(extreme_losses) > 0:
    for col in ['atr', 'bb_width', 'body_size', 'hour']:
        w_med = wins[col].median()
        el_med = extreme_losses[col].median()
        print(f"Extreme Loss {col}: {el_med:.3f} (Win Median: {w_med:.3f})")

