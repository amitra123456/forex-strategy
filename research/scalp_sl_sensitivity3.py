import pandas as pd
import numpy as np
import xgboost as xgb

df_raw = pd.read_parquet('data/EURUSD_M1.parquet')

def evaluate_all_sls():
    tp_pips = 3.0
    spread_pips = 0.4
    hold_bars = 120
    
    # Pre-calculate base features
    df = df_raw.copy()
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
    
    # Extract base signal indices (these don't change with SL)
    base_trades = []
    in_trade = False
    arr_open = df['open'].values
    arr_high = df['high'].values
    arr_low = df['low'].values
    arr_sig = df['signal'].values
    
    for i in range(20, len(df) - hold_bars):
        if not in_trade and arr_sig[i] != 0:
            if df['body_size'].iloc[i] < 0.3: continue
            if df['bb_width'].iloc[i] > 3.8 and df['atr'].iloc[i] < 0.75: continue
            base_trades.append({
                'idx': i,
                'pos_type': arr_sig[i],
                'bb_width': df['bb_width'].iloc[i],
                'dist_to_ma': df['dist_to_ma'].iloc[i],
                'atr': df['atr'].iloc[i],
                'body_size': df['body_size'].iloc[i],
                'rsi': df['rsi'].iloc[i],
                'hour': df['hour'].iloc[i]
            })
            # Skip forward to prevent overlapping simulation issues
            # Actually our previous loop didn't skip 'i' properly if we pre-extract.
            # We must just extract them sequentially
            
    # Function to resolve a trade given an SL
    def resolve_trades(sl_pips):
        resolved = []
        in_trade = False
        trade_end_idx = 0
        for trade in base_trades:
            i = trade['idx']
            if i <= trade_end_idx:
                continue # Skip if we are currently in a trade
                
            pos_type = trade['pos_type']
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
                # Time exit
                close_price = arr_open[i+hold_bars]
                if pos_type == 1: pnl = (close_price - entry_price) * 10000.0
                else: pnl = (entry_price - close_price) * 10000.0
                
            res = trade.copy()
            res['actual_pnl'] = pnl
            res['target'] = 1 if pnl > 0 else 0
            resolved.append(res)
            trade_end_idx = end_j
            
        return pd.DataFrame(resolved).dropna()

    # 1. Train model strictly on 15-pip SL (70% Split) to mimic our exact deployed state
    df_15 = resolve_trades(15.0)
    split_idx = int(len(df_15) * 0.7)
    train_df_15 = df_15.iloc[:split_idx]
    
    X_train = train_df_15[['pos_type', 'bb_width', 'dist_to_ma', 'atr', 'body_size', 'rsi', 'hour']]
    y_train = train_df_15['target']
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)

    # 2. Evaluate different SLs on the exact same OOS block with the trained model
    for sl_pips in [15.0, 13.0, 10.0, 9.0]:
        df_sl = resolve_trades(sl_pips)
        test_df = df_sl.iloc[split_idx:]
        
        X_test = test_df[['pos_type', 'bb_width', 'dist_to_ma', 'atr', 'body_size', 'rsi', 'hour']]
        y_test = test_df['target']
        pnl_test = test_df['actual_pnl']
        
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        accepted = (y_pred_proba >= 0.58)
        
        filtered_pnl = pnl_test[accepted]
        filtered_win_rate = y_test[accepted].mean() if accepted.sum() > 0 else 0
        pnl_curve = filtered_pnl.cumsum()
        max_dd = (np.maximum.accumulate(pnl_curve) - pnl_curve).max() if len(pnl_curve) > 0 else 0
        
        print(f"--- SL: {sl_pips} Pips ---")
        print(f"Trades Taken: {accepted.sum()} (out of {len(test_df)})")
        print(f"Win Rate: {filtered_win_rate:.1%}")
        print(f"Net PnL: {filtered_pnl.sum():.1f} pips")
        print(f"Max Drawdown: {max_dd:.1f} pips\n")

evaluate_all_sls()
