with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

content = content.replace(
    'print(f"Loop Error: {e}")',
    'import traceback; traceback.print_exc()'
)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
