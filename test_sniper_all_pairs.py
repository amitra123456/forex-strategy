import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import pickle
import joblib

mt5.initialize()

pairs = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD', 'EURJPY', 'GBPJPY', 'XAUUSD']
start_date = datetime(2026, 9, 1, tzinfo=timezone.utc)
end_date = datetime.now(timezone.utc)

print("=== M15 SNIPER BACKTEST (SEP 2026 - OCT 2026) ===")

for sym in pairs:
    rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M15, start_date, end_date)
    if rates is None or len(rates) == 0:
        continue
    df = pd.DataFrame(rates)
    df['close'] = df['close']
    
    # 1. Structural Turn Trigger (M15 Reversal)
    df['ema20'] = df['close'].rolling(20).mean()
    df['prev_close'] = df['close'].shift(1)
    df['prev_ema20'] = df['ema20'].shift(1)
    
    # Simple MTF Proxy Alignment (H1, H4) using M15 multiples
    df['sma80'] = df['close'].rolling(80).mean() # H1 proxy
    df['sma320'] = df['close'].rolling(320).mean() # H4 proxy
    
    # MTF Structural Bull = close > sma80 and sma80 > sma320
    df['h1_bull'] = df['close'] > df['sma80']
    df['h4_bull'] = df['sma80'] > df['sma320']
    
    df['h1_bear'] = df['close'] < df['sma80']
    df['h4_bear'] = df['sma80'] < df['sma320']
    
    df['signal'] = 0
    # BUY Trigger: MTF Bullish + M15 structural flip up
    df.loc[(df['h1_bull'] & df['h4_bull']) & (df['prev_close'] <= df['prev_ema20']) & (df['close'] > df['ema20']), 'signal'] = 1
    
    # SELL Trigger: MTF Bearish + M15 structural flip down
    df.loc[(df['h1_bear'] & df['h4_bear']) & (df['prev_close'] >= df['prev_ema20']) & (df['close'] < df['ema20']), 'signal'] = -1
    
    df['ret_32'] = df['close'].shift(-32) - df['close'] # 8 hour hold proxy
    pip_mult = 100 if 'JPY' in sym else 100000
    df['pnl'] = df['signal'] * df['ret_32'] * pip_mult
    
    trades = df[df['signal'] != 0].copy()
    
    # Filter 2: Volatility deadzones (skip 14-15 UTC and late NY)
    trades['hour'] = pd.to_datetime(trades['time'], unit='s').dt.hour
    trades = trades[(trades['hour'] >= 6) & (trades['hour'] <= 16)]
    
    if len(trades) > 0:
        win_rate = len(trades[trades['pnl'] > 0]) / len(trades) * 100
        print(f"{sym}: Trades: {len(trades):3d} | Win Rate: {win_rate:5.1f}% | Net PnL: {trades['pnl'].sum():6.2f}")
    else:
        print(f"{sym}: No trades triggered.")

mt5.shutdown()
