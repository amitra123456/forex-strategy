import MetaTrader5 as mt5
import pandas as pd
import numpy as np

if mt5.initialize():
    rates = mt5.copy_rates_from_pos('USDCAD', mt5.TIMEFRAME_M15, 0, 10000)
    if rates is not None and len(rates) > 0:
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        tr = np.maximum(df['high'] - df['low'], 
                        np.maximum(abs(df['high'] - df['close'].shift(1)), 
                                   abs(df['low'] - df['close'].shift(1))))
        df['atr_14'] = tr.rolling(14).mean() * 10000
        print('=== USDCAD M15 ATR (10,000 bars / ~7 months) ===')
        print(f"Latest Bar ATR(14): {df['atr_14'].iloc[-1]:.2f} pips")
        print(f"Mean ATR(14):       {df['atr_14'].mean():.2f} pips")
        print(f"Median ATR(14):     {df['atr_14'].median():.2f} pips")
        print(f"10th Percentile:    {df['atr_14'].quantile(0.10):.2f} pips (Quiet Asian Session)")
        print(f"25th Percentile:    {df['atr_14'].quantile(0.25):.2f} pips (London Pre-Open)")
        print(f"75th Percentile:    {df['atr_14'].quantile(0.75):.2f} pips (Active NY Overlap)")
        print(f"90th Percentile:    {df['atr_14'].quantile(0.90):.2f} pips (Peak Volatility / High Momentum)")
        
        df['hour'] = df['time'].dt.hour
        ny_df = df[(df['hour'] >= 12) & (df['hour'] <= 18)]
        print('\n=== USDCAD M15 ATR in Active NY Window (12:00-18:00 UTC) ===')
        print(f"Mean NY Window ATR:   {ny_df['atr_14'].mean():.2f} pips")
        print(f"Median NY Window ATR: {ny_df['atr_14'].median():.2f} pips")
        print(f"25th Percentile NY:   {ny_df['atr_14'].quantile(0.25):.2f} pips")
        print(f"75th Percentile NY:   {ny_df['atr_14'].quantile(0.75):.2f} pips")
        print(f"90th Percentile NY:   {ny_df['atr_14'].quantile(0.90):.2f} pips")
    mt5.shutdown()
else:
    print('MT5 init failed')
