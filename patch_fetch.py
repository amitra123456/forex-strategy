with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

content = content.replace("fetch_candles(symbol, timeframe, n=250)", "fetch_candles(symbol, timeframe, count=250)")

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
