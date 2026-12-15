with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

import re
content = re.sub(r"df\['close'\]", "df['Close']", content)
content = re.sub(r"df\['open'\]", "df['Open']", content)
content = re.sub(r"df\['high'\]", "df['High']", content)
content = re.sub(r"df\['low'\]", "df['Low']", content)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
