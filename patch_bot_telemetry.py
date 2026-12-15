with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

new_logic = '''            # Live Status Print
            status_text = "IDLE (Watching)"
            if blocked_long and blocked_short:
                status_text = "BLOCKED (Structural or EMA Limit)"
            elif cost_ratio > cost_limit:
                status_text = "BLOCKED (Spread > 25% of Target)"
            elif (m1_up >= M1_ALPHA_THR or sm1_up >= SM1_ALPHA_THR) and (m3_success < M1_GATE_THR):
                status_text = "VETOED (M3 Macro Gate Blocked Breakout)"
                
            print(f"[XAUUSD] | M1 UP:{m1_up:.3f} | SM1 UP:{sm1_up:.3f} | M3 GATE:{m3_success:.3f} | {status_text}", flush=True)

            try:
                import json
                with open('trading/telemetry_XAUUSD.json', 'w') as tf:
                    json.dump({
                        'M1_Signal': round(max(m1_up, m1_dn), 3),
                        'M1_Dir': 'BUY' if m1_up > m1_dn else 'SELL',
                        'SM1_Signal': round(max(sm1_up, sm1_dn), 3),
                        'SM1_Dir': 'BUY' if sm1_up > sm1_dn else 'SELL',
                        'M3_Gate': round(m3_success, 3),
                        'Risk_Models': 'M1 + SM1 + M3',
                        'Current_Session': session,
                        'Spread': round(cost_ratio * 100, 1),
                        'Bot_State': status_text
                    }, tf)
            except:
                pass'''

old_logic = '''            # Live Status Print
            status = "IDLE (Watching)"
            if blocked_long and blocked_short:
                status = "BLOCKED (Structural or EMA Limit)"
            elif cost_ratio > cost_limit:
                status = "BLOCKED (Spread > 25% of Target)"
            elif (m1_up >= M1_ALPHA_THR or sm1_up >= SM1_ALPHA_THR) and (m3_success < M1_GATE_THR):
                status = "VETOED (M3 Macro Gate Blocked Breakout)"
                
            print(f"[XAUUSD] | M1 UP:{m1_up:.3f} | SM1 UP:{sm1_up:.3f} | M3 GATE:{m3_success:.3f} | {status}", flush=True)'''

content = content.replace(old_logic, new_logic)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
