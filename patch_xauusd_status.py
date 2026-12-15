with open('trading/xauusd_bot.py', 'r') as f:
    content = f.read()

new_logic = '''            # Live Status Print
            status = "IDLE (Watching)"
            if blocked_long and blocked_short:
                status = "BLOCKED (Structural or EMA Limit)"
            elif cost_ratio > cost_limit:
                status = "BLOCKED (Spread > 25% of Target)"
            elif (m1_up >= M1_ALPHA_THR or sm1_up >= SM1_ALPHA_THR) and (m3_success < M1_GATE_THR):
                status = "VETOED (M3 Macro Gate Blocked Breakout)"
                
            print(f"[XAUUSD] | M1 UP:{m1_up:.3f} | SM1 UP:{sm1_up:.3f} | M3 GATE:{m3_success:.3f} | {status}", flush=True)

            trade_dir = None'''

content = content.replace('            trade_dir = None', new_logic)

with open('trading/xauusd_bot.py', 'w') as f:
    f.write(content)
