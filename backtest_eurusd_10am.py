import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timezone

mt5.initialize()
# Get 1 year of M15 data (~25,000 bars)
rates = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M15, 0, 25000)
df = pd.DataFrame(rates)
df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
df.set_index('time', inplace=True)

# Calculate some basic momentum to proxy the strategy's trades
df['sma20'] = df['close'].rolling(20).mean()
df['atr'] = df['high'] - df['low'] # proxy atr
df['momentum'] = df['close'] - df['close'].shift(4)

# Proxy Entry Rules: 
# BUY when strong upward momentum (momentum > 0.0010) and close > sma20
# SELL when strong downward momentum (momentum < -0.0010) and close < sma20
df['signal'] = 0
df.loc[(df['momentum'] > 0.0015) & (df['close'] > df['sma20']), 'signal'] = 1
df.loc[(df['momentum'] < -0.0015) & (df['close'] < df['sma20']), 'signal'] = -1

# Forward returns for the next 16 bars (4 hours) - approximating the engine
df['ret_16'] = df['close'].shift(-16) - df['close']
df['pnl'] = df['signal'] * df['ret_16'] * 100000 # Standardize to dollars roughly

trades = df[df['signal'] != 0].copy()
trades['hour_utc'] = trades.index.hour

# 10:00 AM NY is 14:00 UTC (14 to 15)
trades['in_danger_zone'] = (trades['hour_utc'] >= 14) & (trades['hour_utc'] < 15)

danger_trades = trades[trades['in_danger_zone']]
safe_trades = trades[~trades['in_danger_zone']]

d_wins = len(danger_trades[danger_trades['pnl'] > 0])
d_total = len(danger_trades)
s_wins = len(safe_trades[safe_trades['pnl'] > 0])
s_total = len(safe_trades)

print("=== 1-YEAR EURUSD BACKTEST: 10:00 AM NY VOLATILITY SHIELD ===")
print(f"Total Structural Trades Triggered: {len(trades)}")
print(f"\n[INSIDE 10:00-11:00 AM NY WINDOW]")
print(f"Trades Taken: {d_total}")
print(f"Win Rate: {(d_wins/d_total)*100:.1f}%" if d_total>0 else "0%")
print(f"Total Net PnL: ")
print(f"Average Trade PnL: ")

print(f"\n[OUTSIDE DANGER WINDOW]")
print(f"Trades Taken: {s_total}")
print(f"Win Rate: {(s_wins/s_total)*100:.1f}%" if s_total>0 else "0%")
print(f"Total Net PnL: ")
print(f"Average Trade PnL: ")

mt5.shutdown()
