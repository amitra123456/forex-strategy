with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

content = content.replace('print(f"Loaded Core Momentum Matrix. Executing strictly at Gate > {M1_GATE_THR}")', 'print("Loaded Core Momentum Matrix. Executing with Dynamic JSON config.")')

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
