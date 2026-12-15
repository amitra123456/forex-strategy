with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

# Revert my previous dumb casing patch first
content = content.replace("df['high']", "df['High']")
content = content.replace("df['low']", "df['Low']")
content = content.replace("df['close']", "df['Close']")
content = content.replace("df['open']", "df['Open']")

# Now explicitly rename columns coming from MT5
new_logic = '''    df = fetch_candles(symbol, timeframe=mt5.TIMEFRAME_M15, count=400)
    if df.empty:
        return None

    # Conform MT5 lowercase columns to uppercase for feature engine
    rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'Volume', 'real_volume': 'Real_Volume', 'time': 'Time'}
    df.rename(columns=rename_map, inplace=True)
'''

content = content.replace('    df = fetch_candles(symbol, timeframe=mt5.TIMEFRAME_M15, count=400)\n    if df.empty:\n        return None\n', new_logic)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
