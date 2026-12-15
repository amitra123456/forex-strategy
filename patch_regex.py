import re
import glob

bots = ['trading/audusd_bot.py', 'trading/usdcad_bot.py', 'trading/gbpjpy_bot.py', 'trading/eurjpy_bot.py', 'trading/xauusd_bot.py']

new_logic = '''
                    # NEW HARD ALPHA CUT LOSS LOGIC (elapsed >= 1 bar / 15m)
                    if elapsed_bars >= 1 and p.profit < 0:
                        try:
                            latest = df.iloc[-1]
                            p_m1 = latest.get("p_m1", 0.50)
                            is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                            if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                                log(f"[M1 ALPHA CUT LOSS] Ticket #{p.ticket} bleeding at 15m mark. M1 conviction collapsed ({p_m1:.3f}). Amputating trade early.")
                                close_mt5_position(p.ticket, SYMBOL)
                                continue
                        except Exception:
                            pass
'''

for bot in bots:
    try:
        with open(bot, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # We find the M1/M3 MAGIC block and inject our new logic immediately after elapsed_bars >= 16 check
        pattern = r"(if p\.magic == MAGIC_M1M3:\s*\n\s*if elapsed_bars >= \d+:\s*\n[^\n]+\n[^\n]+\n[^\n]+\n)"
        
        if re.search(pattern, content) and "M1 ALPHA CUT LOSS" not in content:
            content = re.sub(pattern, r"\1" + new_logic, content, count=1)
            with open(bot, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"Regex Patched M1/M3 in {bot}")
        else:
            print(f"Skipped {bot} - already patched or regex failed")
    except Exception as e:
        print(f"Error on {bot}: {e}")
