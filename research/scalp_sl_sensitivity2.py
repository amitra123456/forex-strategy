import pandas as pd
import numpy as np
import xgboost as xgb
import joblib

df = pd.read_parquet('data/EURUSD_M1.parquet')
xgb_model = joblib.load('models/research/scalper_xgb_final.pkl')

def evaluate_sl(df, sl_pips):
    tp_pips = 3.0
    spread_pips = 0.4
    hold_bars = 120
    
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
    
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    df['hour'] = df['time'].dt.hour
    
    df['session_valid'] = ((df['hour'] >= 22) | (df['hour'] <= 4)).astype(int)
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
            if df['body_size'].iloc[i] < 0.3: continue
            if df['bb_width'].iloc[i] > 3.8 and df['atr'].iloc[i] < 0.75: continue

            pos_type = arr_sig[i]
            entry_price = arr_open[i+1]
            # Must match the EXACT training features column order
            features = {
                'pos_type': pos_type,
                'bb_width': df['bb_width'].iloc[i],
                'dist_to_ma': df['dist_to_ma'].iloc[i],
                'atr': df['atr'].iloc[i],
                'body_size': df['body_size'].iloc[i],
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
            for j in range(i+1, min(i+hold_bars, len(df))): 
                curr_h = arr_high[j]
                curr_l = arr_low[j]
                if pos_type == 1:
                    if curr_l <= sl: pnl = -sl_pips; in_trade = False; break
                    elif curr_h >= tp: pnl = tp_pips; in_trade = False; break
                else:
                    if curr_h >= sl: pnl = -sl_pips; in_trade = False; break
                    elif curr_l <= tp: pnl = tp_pips; in_trade = False; break
            
            if in_trade:
                close_price = arr_open[i+hold_bars]
                if pos_type == 1: pnl = (close_price - entry_price) * 10000.0
                else: pnl = (entry_price - close_price) * 10000.0
                in_trade = False
                
            features['actual_pnl'] = pnl
            features['target'] = 1 if pnl > 0 else 0
            dataset.append(features)
            
    ml_df = pd.DataFrame(dataset).dropna()
    split_idx = int(len(ml_df) * 0.7)
    test_df = ml_df.iloc[split_idx:]
    
    # IMPORTANT: Ensure exact column matching for XGBoost predict
    X_test = test_df[['pos_type', 'bb_width', 'dist_to_ma', 'atr', 'body_size', 'rsi', 'hour']]
    pnl_test = test_df['actual_pnl']
    y_test = test_df['target']
    
    y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
    accepted = (y_pred_proba >= 0.58)
    
    filtered_pnl = pnl_test[accepted]
    filtered_win_rate = y_test[accepted].mean()
    pnl_curve = filtered_pnl.cumsum()
    max_dd = (np.maximum.accumulate(pnl_curve) - pnl_curve).max() if len(pnl_curve) > 0 else 0
    
    print(f"--- SL: {sl_pips} Pips ---")
    print(f"Trades Taken: {accepted.sum()} (out of {len(test_df)})")
    print(f"Win Rate: {filtered_win_rate:.1%}")
    print(f"Net PnL: {filtered_pnl.sum():.1f} pips")
    print(f"Max Drawdown: {max_dd:.1f} pips\n")

print("EVALUATING SL SENSITIVITY ON FINAL OOS DATASET...")
for sl in [13.0, 10.0, 9.0]:
    evaluate_sl(df, sl)
