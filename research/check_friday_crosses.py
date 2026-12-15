import MetaTrader5 as mt5
import pandas as pd

if mt5.initialize():
    for sym in ['GBPJPY', 'USDJPY', 'GBPUSD']:
        rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M15, pd.Timestamp('2026-10-02 00:00:00', tz='UTC'), pd.Timestamp('2026-10-02 23:59:59', tz='UTC'))
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
        op = df['open'].iloc[0]
        lo = df['low'].min()
        hi = df['high'].max()
        cl = df['close'].iloc[-1]
        print(f"{sym:7s} on Oct 02: Open={op:.4f} | Low={lo:.4f} | High={hi:.4f} | Close={cl:.4f} | Range={(hi-lo):.4f}")
