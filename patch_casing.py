with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

content = content.replace("df['High']", "df['high']")
content = content.replace("df['Low']", "df['low']")
content = content.replace("df['Close']", "df['close']")
content = content.replace("df['Open']", "df['open']")

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
