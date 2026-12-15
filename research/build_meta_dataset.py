import pandas as pd
import numpy as np

def build_dataset(df, tp_pips=3.0, sl_pips=15.0, spread_pips=0.4, hold_bars=120):
    # Core indicators
    df['ma'] = df['close'].rolling(20).mean()
    df['std'] = df['close'].rolling(20).std()
    df['upper'] = df['ma'] + (2.0 * df['std'])
    df['lower'] = df['ma'] - (2.0 * df['std'])
    
    # Features for ML
    df['bb_width'] = (df['upper'] - df['lower']) * 10000
    df['dist_to_ma'] = (df['close'] - df['ma']) * 10000
    
    # ATR
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean() * 10000
    
    # Microstructure features
    df['body_size'] = np.abs(df['close'] - df['open']) * 10000
    df['wick_upper'] = (df['high'] - df[['open', 'close']].max(axis=1)) * 10000
    df['wick_lower'] = (df[['open', 'close']].min(axis=1) - df['low']) * 10000
    df['returns_1m'] = df['close'].pct_change()
    
    # RSI approximation (simple)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Session
    df['hour'] = df['time'].dt.hour
    df['session_valid'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df['session_valid'] = np.where(df['hour'] == 21, 0, df['session_valid'])
    
    # Signals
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
            
            # Record Features exactly at the close of candle i (before entry at i+1 open)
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
            target_hit = 0 # 0 for loss, 1 for win
            
            for j in range(i+1, min(i+hold_bars, len(df))): 
                curr_h = arr_high[j]
                curr_l = arr_low[j]
                
                if pos_type == 1:
                    if curr_l <= sl:
                        in_trade = False; break
                    elif curr_h >= tp:
                        target_hit = 1; in_trade = False; break
                else:
                    if curr_h >= sl:
                        in_trade = False; break
                    elif curr_l <= tp:
                        target_hit = 1; in_trade = False; break
            
            if in_trade:
                # Timed out = Loss
                in_trade = False
                
            features['target'] = target_hit
            dataset.append(features)

    return pd.DataFrame(dataset)

df = pd.read_parquet('data/EURUSD_M1.parquet')
ml_df = build_dataset(df)
ml_df.to_csv('data/scalp_ml_dataset.csv', index=False)
print(f"Dataset generated: {len(ml_df)} rows")
