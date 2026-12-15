import glob

bots = ['trading/audusd_bot.py', 'trading/usdcad_bot.py', 'trading/gbpjpy_bot.py', 'trading/eurjpy_bot.py', 'trading/xauusd_bot.py']

old_logic = '''                    # Rolling Alpha Conviction Exit (elapsed >= 4 bars)
                    if elapsed_bars >= 4:
                        latest = df.iloc[-1]
                        p_m1 = latest["p_m1"]
                        is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                        if (is_buy and p_m1 < 0.42) or (not is_buy and p_m1 > 0.58):
                            log(f"?? ROLLING ALPHA HEALTH EXIT: Position #{p.ticket} M1 conviction flipped to {p_m1:.3f} against {('BUY' if is_buy else 'SELL')}. Closing at market.")
                            close_mt5_position(p.ticket, SYMBOL)
                            continue'''

new_logic = '''                    # NEW HARD ALPHA CUT LOSS LOGIC (elapsed >= 1 bar / 15m)
                    if elapsed_bars >= 1 and p.profit < 0:
                        latest = df.iloc[-1]
                        p_m1 = latest["p_m1"]
                        is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                        if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                            log(f"[M1 ALPHA CUT LOSS] Ticket #{p.ticket} bleeding at 15m mark. M1 conviction collapsed ({p_m1:.3f}). Decoupling from composite to amputate bleeding trade early.")
                            close_mt5_position(p.ticket, SYMBOL)
                            continue'''

for bot in bots:
    try:
        with open(bot, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if old_logic in content:
            content = content.replace(old_logic, new_logic, 1)
            with open(bot, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"Patched M1/M3 engine in {bot}")
        else:
            print(f"Could not match exact block in {bot}")
    except Exception as e:
        print(f"Error on {bot}: {e}")
