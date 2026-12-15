import pandas as pd
import numpy as np

def simulate_asian_scalp(df, tp_pips=3.0, sl_pips=15.0, spread_pips=0.4, hold_bars=120):
    df['ma'] = df['close'].rolling(20).mean()
    df['std'] = df['close'].rolling(20).std()
    df['upper'] = df['ma'] + (2.0 * df['std'])
    df['lower'] = df['ma'] - (2.0 * df['std'])
    
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean() * 10000
    
    df['hour'] = df['time'].dt.hour
    df['session_valid'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
    df['session_valid'] = np.where(df['hour'] == 21, 0, df['session_valid'])
    
    df['signal'] = 0
    df.loc[(df['low'] < df['lower']) & (df['close'] > df['lower']) & (df['session_valid'] == 1), 'signal'] = 1
    df.loc[(df['high'] > df['upper']) & (df['close'] < df['upper']) & (df['session_valid'] == 1), 'signal'] = -1
    
    trades = []
    in_trade = False
    
    arr_open = df['open'].values
    arr_high = df['high'].values
    arr_low = df['low'].values
    arr_sig = df['signal'].values
    
    for i in range(20, len(df) - hold_bars):
        if not in_trade and arr_sig[i] != 0:
            pos_type = arr_sig[i]
            entry_price = arr_open[i+1]
            if pos_type == 1:
                entry_price += (spread_pips / 10000.0)
                sl = entry_price - (sl_pips / 10000.0)
                tp = entry_price + (tp_pips / 10000.0)
            else:
                entry_price -= (spread_pips / 10000.0)
                sl = entry_price + (sl_pips / 10000.0)
                tp = entry_price - (tp_pips / 10000.0)
                
            in_trade = True
            
            for j in range(i+1, min(i+hold_bars, len(df))): 
                curr_h = arr_high[j]
                curr_l = arr_low[j]
                
                if pos_type == 1:
                    if curr_l <= sl:
                        trades.append({'res': 'SL', 'pnl': -sl_pips})
                        in_trade = False; break
                    elif curr_h >= tp:
                        trades.append({'res': 'TP', 'pnl': tp_pips})
                        in_trade = False; break
                else:
                    if curr_h >= sl:
                        trades.append({'res': 'SL', 'pnl': -sl_pips})
                        in_trade = False; break
                    elif curr_l <= tp:
                        trades.append({'res': 'TP', 'pnl': tp_pips})
                        in_trade = False; break
            
            if in_trade:
                close_price = arr_open[i+hold_bars]
                if pos_type == 1:
                    pnl = (close_price - entry_price) * 10000.0
                else:
                    pnl = (entry_price - close_price) * 10000.0
                trades.append({'res': 'TIME', 'pnl': pnl})
                in_trade = False

    return trades

df = pd.read_parquet('data/EURUSD_M1.parquet')
trades = simulate_asian_scalp(df, tp_pips=3.0, sl_pips=15.0, spread_pips=0.4, hold_bars=120)
res = pd.DataFrame(trades)
print(f"Total Trades: {len(res)}")
if len(res) > 0:
    print(f"Win Rate: {len(res[res['pnl'] > 0]) / len(res):.1%}")
    print(f"Total PnL: {res['pnl'].sum():.1f}")
