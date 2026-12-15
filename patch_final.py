import glob
bots = glob.glob('trading/*_bot.py')
bots = [b for b in bots if b not in ['trading\\eurusd_bot.py', 'trading\\usdjpy_bot.py']]

old_str = 'latest_p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50'

new_str = '''latest_p_m1 = float(p_m1_arr[-1]) if len(p_m1_arr) > 0 else 0.50
                
                # NEW HARD ALPHA CUT LOSS LOGIC (DECOUPLED FROM HISTORICAL/M3)
                if float_r < 0 and bars_held >= 1: # After 1 bar grace period (15 min)
                    if (is_buy and latest_p_m1 < 0.40) or ((not is_buy) and latest_p_m1 > 0.60):
                        log(f"[M1 ALPHA CUT LOSS] Ticket #{pos.ticket} at {float_r:.2f}R. Pure M1 conviction collapsed ({latest_p_m1:.1%}). Decoupling from composite to amputate bleeding trade early.")
                        close_mt5_position(pos.ticket)
                        self.active_tickets["M1_M3"] = None
                        return'''

for bot in bots:
    with open(bot, 'r', encoding='utf-8') as f:
        content = f.read()
    if old_str in content and "ALPHA CUT LOSS" not in content:
        content = content.replace(old_str, new_str, 1)
        with open(bot, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Patched {bot}")
