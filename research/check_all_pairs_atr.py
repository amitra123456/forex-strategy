import MetaTrader5 as mt5
import pandas as pd
import numpy as np

pairs = ['EURUSD', 'GBPUSD', 'USDJPY', 'GBPJPY', 'XAUUSD', 'AUDUSD', 'USDCAD']
if mt5.initialize():
    print(f"{'PAIR':<8} | {'MEAN ATR':<10} | {'MEDIAN ATR':<10} | {'NY MEAN':<10} | {'PIP MULT':<10}")
    print("-" * 60)
    for p in pairs:
        rates = mt5.copy_rates_from_pos(p, mt5.TIMEFRAME_M15, 0, 5000)
        if rates is not None and len(rates) > 0:
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            tr = np.maximum(df['high'] - df['low'], 
                            np.maximum(abs(df['high'] - df['close'].shift(1)), 
                                       abs(df['low'] - df['close'].shift(1))))
            mult = 100.0 if ('JPY' in p or 'XAU' in p) else 10000.0
            atr_pips = tr.rolling(14).mean() * mult
            df['hour'] = df['time'].dt.hour
            ny_atr = atr_pips[(df['hour'] >= 12) & (df['hour'] <= 18)]
            print(f"{p:<8} | {atr_pips.mean():.2f}p     | {atr_pips.median():.2f}p       | {ny_atr.mean():.2f}p    | {mult:<10}")
    mt5.shutdown()
else:
    print('MT5 failed')
