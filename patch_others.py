import glob

bots = glob.glob('trading/*_bot.py')
bots = [b for b in bots if b != 'trading\\eurusd_bot.py']

old_str = 'if cfg.get("ENABLE_ALPHA_EXIT", True) and float_r >= float(cfg.get("ALPHA_EXIT_MIN_R", 0.8)):'

new_str = '''p_m1_curr = float(self.m1_dict["model"].predict_proba(row[self.m1_dict["feature_cols"]].values.reshape(1, -1))[0, 1])
            
            # NEW HARD ALPHA CUT LOSS LOGIC (DECOUPLED FROM HISTORICAL/M3)
            if float_r < 0 and bars_held >= 1:
                if (is_buy and p_m1_curr < 0.40) or ((not is_buy) and p_m1_curr > 0.60):
                    log(f"[M1 ALPHA CUT LOSS] Ticket #{pos.ticket} at {float_r:.2f}R. Pure M1 conviction collapsed ({p_m1_curr:.1%}). Decoupling from composite to amputate bleeding trade early.")
                    close_mt5_position(pos.ticket)
                    self.active_tickets["M1_M3"] = None
                    return
                    
            if cfg.get("ENABLE_ALPHA_EXIT", True) and float_r >= float(cfg.get("ALPHA_EXIT_MIN_R", 0.8)):'''

for bot in bots:
    with open(bot, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # We must remove the original p_m1_curr calculation inside the if-block to prevent double calculation
    content = content.replace('p_m1_curr = float(self.m1_dict["model"].predict_proba(row[self.m1_dict["feature_cols"]].values.reshape(1, -1))[0, 1])', '')
    
    if old_str in content:
        content = content.replace(old_str, new_str)
        with open(bot, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Patched {bot}")
