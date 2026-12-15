import pandas as pd
import numpy as np

def calculate_atr(df, period=14):
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def simulate_scalp(df, tp_pips=5.0, sl_pips=7.0, spread_pips=0.4):
    df['ema_fast'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_slow'] = df['close'].ewm(span=21, adjust=False).mean()
    df['atr'] = calculate_atr(df, period=14) * 10000 
    
    # Session filter: London to NY close (07:00 to 16:00 UTC roughly, assuming NY is UTC-4 and starts at 12:00 UTC)
    # Actually, London open is 07:00 UTC. NY close is 21:00 UTC. Let's use 07:00 to 16:00 UTC (London + NY overlap)
    df['hour'] = df['time'].dt.hour
    df['session_valid'] = ((df['hour'] >= 7) & (df['hour'] <= 16)).astype(int)
    
    df['trend'] = 0
    df.loc[df['ema_fast'] > df['ema_slow'], 'trend'] = 1
    df.loc[df['ema_fast'] < df['ema_slow'], 'trend'] = -1
    
    df['pullback'] = 0
    df.loc[(df['trend'] == 1) & (df['close'] < df['open']), 'pullback'] = 1
    df.loc[(df['trend'] == -1) & (df['close'] > df['open']), 'pullback'] = -1
    
    # More strict condition: Need ATR > 1.5 (high volatility)
    df['signal'] = 0
    bull_cond = (df['pullback'] == 1) & (df['atr'] > 1.2) & (df['trend'].shift(1) == 1) & (df['session_valid'] == 1)
    df.loc[bull_cond, 'signal'] = 1
    bear_cond = (df['pullback'] == -1) & (df['atr'] > 1.2) & (df['trend'].shift(1) == -1) & (df['session_valid'] == 1)
    df.loc[bear_cond, 'signal'] = -1
    
    trades = []
    in_trade = False
    
    arr_open = df['open'].values
    arr_high = df['high'].values
    arr_low = df['low'].values
    arr_sig = df['signal'].values
    
    for i in range(len(df) - 30):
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
            
            for j in range(i+1, min(i+30, len(df))): # Max 30 mins
                curr_h = arr_high[j]
                curr_l = arr_low[j]
                
                if pos_type == 1:
                    if curr_l <= sl:
                        trades.append({'res': 'SL', 'pnl': -sl_pips, 'dur': j-i})
                        in_trade = False; break
                    elif curr_h >= tp:
                        trades.append({'res': 'TP', 'pnl': tp_pips, 'dur': j-i})
                        in_trade = False; break
                else:
                    if curr_h >= sl:
                        trades.append({'res': 'SL', 'pnl': -sl_pips, 'dur': j-i})
                        in_trade = False; break
                    elif curr_l <= tp:
                        trades.append({'res': 'TP', 'pnl': tp_pips, 'dur': j-i})
                        in_trade = False; break
            
            if in_trade:
                close_price = arr_open[i+30]
                if pos_type == 1:
                    pnl = (close_price - entry_price) * 10000.0
                else:
                    pnl = (entry_price - close_price) * 10000.0
                trades.append({'res': 'TIME', 'pnl': pnl, 'dur': 30})
                in_trade = False

    return trades

df = pd.read_parquet('data/EURUSD_M1.parquet')
trades = simulate_scalp(df, tp_pips=5.0, sl_pips=7.0, spread_pips=0.4)
res = pd.DataFrame(trades)
print(f"Total Trades: {len(res)}")
if len(res) > 0:
    print(f"Win Rate: {len(res[res['pnl'] > 0]) / len(res):.1%}")
    print(f"Total PnL: {res['pnl'].sum():.1f}")
    print(f"Avg PnL per trade: {res['pnl'].mean():.2f}")
