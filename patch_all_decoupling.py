import os
import glob

bots = glob.glob('trading/*_bot.py')
bots.remove('trading\\eurusd_bot.py')  # Already patched

new_logic = '''
                # NEW HARD ALPHA CUT LOSS LOGIC (DECOUPLED FROM HISTORICAL/M3)
                if float_r < 0 and bars_held >= 1: # After 1 bar grace period (15 min)
                    if (is_buy and latest_p_m1 < 0.40) or ((not is_buy) and latest_p_m1 > 0.60):
                        log(f"[M1 ALPHA CUT LOSS] Ticket #{pos.ticket} at {float_r:.2f}R. Pure M1 conviction collapsed ({latest_p_m1:.1%}). Decoupling from composite to amputate bleeding trade early.")
                        close_mt5_position(pos.ticket)
                        continue
                        
                tier2_exit = False'''

patched_count = 0
for bot in bots:
    with open(bot, 'r', encoding='utf-8') as f:
        content = f.read()
    
    if "ALPHA CUT LOSS" not in content and 'tier2_exit = False' in content:
        content = content.replace('tier2_exit = False', new_logic, 1)
        with open(bot, 'w', encoding='utf-8') as f:
            f.write(content)
        patched_count += 1
        print(f"Patched: {bot}")

print(f"\nSuccessfully deployed decoupling patch to {patched_count} execution bots.")
