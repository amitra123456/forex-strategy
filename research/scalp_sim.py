import pandas as pd
import numpy as np

def calculate_atr(df, period=14):
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def simulate_scalp(df, tp_pips=4.0, sl_pips=4.0, spread_pips=0.5):
    # Calculate features
    df['ema_fast'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema_slow'] = df['close'].ewm(span=21, adjust=False).mean()
    df['atr'] = calculate_atr(df, period=14) * 10000 # in pips
    
    # Define Trend
    df['trend'] = 0
    df.loc[df['ema_fast'] > df['ema_slow'], 'trend'] = 1
    df.loc[df['ema_fast'] < df['ema_slow'], 'trend'] = -1
    
    # Micro pullback
    df['pullback'] = 0
    df.loc[(df['trend'] == 1) & (df['close'] < df['open']), 'pullback'] = 1
    df.loc[(df['trend'] == -1) & (df['close'] > df['open']), 'pullback'] = -1
    
    # Signal: Valid pullback + ATR > 1.0 pips + previous candle was trend
    df['signal'] = 0
    # Bull signal
    bull_cond = (df['pullback'] == 1) & (df['atr'] > 1.0) & (df['trend'].shift(1) == 1)
    df.loc[bull_cond, 'signal'] = 1
    # Bear signal
    bear_cond = (df['pullback'] == -1) & (df['atr'] > 1.0) & (df['trend'].shift(1) == -1)
    df.loc[bear_cond, 'signal'] = -1
    
    trades = []
    
    in_trade = False
    entry_price = 0.0
    pos_type = 0
    
    arr_open = df['open'].values
    arr_high = df['high'].values
    arr_low = df['low'].values
    arr_sig = df['signal'].values
    arr_time = df['time'].values
    
    for i in range(len(df) - 60):
        if not in_trade and arr_sig[i] != 0:
            pos_type = arr_sig[i]
            # Enter at next candle open
            entry_price = arr_open[i+1]
            if pos_type == 1:
                entry_price += (spread_pips / 10000.0) # pay spread on buy
                sl = entry_price - (sl_pips / 10000.0)
                tp = entry_price + (tp_pips / 10000.0)
            else:
                entry_price -= (spread_pips / 10000.0) # pay spread on sell
                sl = entry_price + (sl_pips / 10000.0)
                tp = entry_price - (tp_pips / 10000.0)
                
            in_trade = True
            
            for j in range(i+1, min(i+60, len(df))): # max hold 60 mins
                curr_h = arr_high[j]
                curr_l = arr_low[j]
                
                # Intra-candle resolution logic: If both hit, worst case occurs first (assume SL hit before TP if both in same candle for conservative test)
                if pos_type == 1:
                    if curr_l <= sl:
                        trades.append({'res': 'SL', 'pnl': -sl_pips, 'dur': j-i})
                        in_trade = False
                        break
                    elif curr_h >= tp:
                        trades.append({'res': 'TP', 'pnl': tp_pips, 'dur': j-i})
                        in_trade = False
                        break
                else:
                    if curr_h >= sl:
                        trades.append({'res': 'SL', 'pnl': -sl_pips, 'dur': j-i})
                        in_trade = False
                        break
                    elif curr_l <= tp:
                        trades.append({'res': 'TP', 'pnl': tp_pips, 'dur': j-i})
                        in_trade = False
                        break
            
            # Time exit if still in trade
            if in_trade:
                close_price = arr_open[i+60]
                if pos_type == 1:
                    pnl = (close_price - entry_price) * 10000.0
                else:
                    pnl = (entry_price - close_price) * 10000.0
                trades.append({'res': 'TIME', 'pnl': pnl, 'dur': 60})
                in_trade = False

    return trades

df = pd.read_parquet('data/EURUSD_M1.parquet')
trades = simulate_scalp(df, tp_pips=4.0, sl_pips=4.0, spread_pips=0.5)

if len(trades) > 0:
    res = pd.DataFrame(trades)
    print(f"Total Trades: {len(res)}")
    print(f"Win Rate: {len(res[res['pnl'] > 0]) / len(res):.1%}")
    print(f"Total PnL (pips): {res['pnl'].sum():.1f}")
    print(f"Avg PnL per trade: {res['pnl'].mean():.2f}")
    print(f"Avg Duration (mins): {res['dur'].mean():.1f}")
else:
    print("No trades")
