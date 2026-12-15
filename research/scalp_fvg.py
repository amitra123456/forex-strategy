import pandas as pd
import numpy as np

def simulate_fvg_scalp(df, tp_pips=5.0, sl_pips=5.0, spread_pips=0.4):
    # FVG definition
    # Bullish FVG: low[i] > high[i-2]
    # Bearish FVG: high[i] < low[i-2]
    
    df['fvg_bull'] = (df['low'] > df['high'].shift(2)) & (df['close'].shift(1) > df['open'].shift(1))
    df['fvg_bear'] = (df['high'] < df['low'].shift(2)) & (df['close'].shift(1) < df['open'].shift(1))
    
    # Session filter
    df['hour'] = df['time'].dt.hour
    df['session_valid'] = ((df['hour'] >= 7) & (df['hour'] <= 16)).astype(int)
    
    trades = []
    in_trade = False
    
    arr_open = df['open'].values
    arr_high = df['high'].values
    arr_low = df['low'].values
    arr_close = df['close'].values
    arr_bull = df['fvg_bull'].values
    arr_bear = df['fvg_bear'].values
    arr_sess = df['session_valid'].values
    
    for i in range(2, len(df) - 30):
        if not in_trade and arr_sess[i] == 1:
            # We look for a recent FVG (within last 5 candles) that is now being mitigated
            # Simplification: if we have a bullish FVG form, we place a limit order at the FVG top (high[i-2])
            pass
            
    # Let's simplify: 
    # Signal: Bull FVG formed at i-1. Candle i touches the FVG top (low of i <= high of i-3). We buy immediately at FVG top.
    
    # Better approach: Vectorize the FVG detection
    # If FVG formed at i, FVG Top = high[i-2].
    # We enter long if subsequent candle touches FVG Top.
    
    for i in range(3, len(df) - 30):
        if not in_trade and arr_sess[i] == 1:
            # Check if Bullish FVG formed at i-1
            if arr_bull[i-1]:
                fvg_top = arr_high[i-3]
                fvg_bottom = arr_low[i-1]
                # If current candle touches fvg_top
                if arr_low[i] <= fvg_top:
                    entry_price = fvg_top + (spread_pips / 10000.0)
                    sl = entry_price - (sl_pips / 10000.0)
                    tp = entry_price + (tp_pips / 10000.0)
                    in_trade = True
                    pos_type = 1
            elif arr_bear[i-1]:
                fvg_bottom = arr_low[i-3]
                if arr_high[i] >= fvg_bottom:
                    entry_price = fvg_bottom - (spread_pips / 10000.0)
                    sl = entry_price + (sl_pips / 10000.0)
                    tp = entry_price - (tp_pips / 10000.0)
                    in_trade = True
                    pos_type = -1
                    
            if in_trade:
                for j in range(i+1, min(i+30, len(df))):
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
                    trades.append({'res': 'TIME', 'pnl': 0}) # rough approx
                    in_trade = False

    return trades

df = pd.read_parquet('data/EURUSD_M1.parquet')
trades = simulate_fvg_scalp(df, tp_pips=5.0, sl_pips=7.0, spread_pips=0.4)
res = pd.DataFrame(trades)
print(f"Total FVG Trades: {len(res)}")
if len(res) > 0:
    print(f"Win Rate: {len(res[res['pnl'] > 0]) / len(res):.1%}")
    print(f"Total PnL: {res['pnl'].sum():.1f}")
