file_path = 'trading/xauusd_bot.py'
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

old_logic = '''        tick_size = sym_info.trade_tick_size
        tick_value = sym_info.trade_tick_value
        if tick_size <= 0 or tick_value <= 0:
            dollar_per_point_per_lot = 100.0
        else:
            dollar_per_point_per_lot = (1.0 / tick_size) * tick_value'''

new_logic = '''        # BROKER FIX: The broker is misreporting tick_value as 0.1 for Gold.
        # This causes the bot to assume a 10oz micro-contract instead of a 100oz standard contract,
        # multiplying the intended risk by exactly 10x.
        # We bypass the broken MT5 API feed and hardcode the  point value.
        dollar_per_point_per_lot = 100.0'''

if old_logic in content:
    content = content.replace(old_logic, new_logic)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print("SUCCESS: XAUUSD 10x Risk Bug Patched!")
else:
    print("FAILED: Could not find exact block to replace.")
