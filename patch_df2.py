with open('trading/xauusd_bot.py', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    new_lines.append(line)
    if 'df = fetch_candles(symbol, timeframe=mt5.TIMEFRAME_M15, count=400)' in line:
        new_lines.append("    rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'Volume', 'real_volume': 'Real_Volume', 'time': 'Time'}\n")
        new_lines.append("    df.rename(columns=rename_map, inplace=True)\n")

with open('trading/xauusd_bot.py', 'w') as f:
    f.writelines(new_lines)
