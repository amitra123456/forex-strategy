with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

content = content.replace("    df.rename(columns=rename_map, inplace=True)\n", "    df.rename(columns=rename_map, inplace=True)\n    df['Time'] = __import__('pandas').to_datetime(df['Time'], unit='s')\n    df.set_index('Time', inplace=True)\n")

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
