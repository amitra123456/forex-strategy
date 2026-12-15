with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

# Replace my old bad logic with the exact correct logic
bad_logic = "    rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'Volume', 'real_volume': 'Real_Volume', 'time': 'Time'}\n    df.rename(columns=rename_map, inplace=True)\n    df['Time'] = __import__('pandas').to_datetime(df['Time'], unit='s')\n    df.set_index('Time', inplace=True)"

good_logic = "    rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume', 'time': 'Time'}\n    df.rename(columns=rename_map, inplace=True)\n    df.set_index('Time', inplace=True)"

content = content.replace(bad_logic, good_logic)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
