file_path = 'trading/xauusd_bot.py'
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

old_logic = '''                    # Rolling Alpha Conviction Exit (for SNIPER: elapsed >= 4 bars / 1 hour)
                    if eng_name == "SNIPER" and bars_held >= 4 and eng_cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True):'''

new_logic = '''                    # NEW HARD ALPHA CUT LOSS LOGIC (M1_M3: elapsed >= 1 bar / 15m)
                    if eng_name == "M1_M3" and bars_held >= 1 and p.profit < 0:
                        if df_live is not None and len(df_live) > 0:
                            try:
                                feat_df, _ = build_primary_features(df_live.reset_index().rename(columns={"Time": "time", "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}), SYMBOL)
                                p_m1 = float(self.m1_lgbm["model"].predict(feat_df[self.m1_lgbm["feature_cols"]].fillna(0.0).iloc[[-1]])[0])
                                is_buy = (p.type == mt5.ORDER_TYPE_BUY)
                                if (is_buy and p_m1 < 0.40) or (not is_buy and p_m1 > 0.60):
                                    log(f"[M1 ALPHA CUT LOSS] Ticket #{p.ticket} bleeding at 15m mark. M1 conviction collapsed ({p_m1:.3f}). Amputating trade early.")
                                    close_mt5_position(p.ticket, SYMBOL)
                                    self.cooldowns[eng_name] = activate_cooldown(SYMBOL, eng_name, cooldown_sec)
                                    self.active_tickets[eng_name] = None
                                    continue
                            except Exception:
                                pass

                    # Rolling Alpha Conviction Exit (for SNIPER: elapsed >= 4 bars / 1 hour)
                    if eng_name == "SNIPER" and bars_held >= 4 and eng_cfg.get("ENABLE_ROLLING_ALPHA_EXIT", True):'''

if old_logic in content:
    content = content.replace(old_logic, new_logic, 1)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print("Patched XAUUSD!")
else:
    print("Could not find block in XAUUSD")
