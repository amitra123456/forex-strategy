import re

with open('trading/execution_loop.py', 'r', encoding='utf-8') as f:
    content = f.read()

# execution_loop.py evaluates probabilities using m3_pass, p_m1, sig_dir
# It doesn't have sm1 natively.
new_logic = '''            # Dump telemetry for GBPUSD
            try:
                import json
                b_state = "IDLE (Watching)"
                if not m3_pass:
                    b_state = "VETOED (M3 Cross-Asset Contradiction)"
                elif cost_ratio > cost_limit:
                    b_state = "BLOCKED (Spread > 25% Target)"
                    
                with open('trading/telemetry_GBPUSD.json', 'w') as tf:
                    json.dump({
                        'M1_Signal': round(p_m1, 3) if 'p_m1' in locals() else 0.0,
                        'M1_Dir': 'BUY' if sig_dir == 1 else 'SELL',
                        'SM1_Signal': 0.0,
                        'SM1_Dir': 'N/A (Legacy Engine)',
                        'M3_Gate': round(m3_p, 3) if 'm3_p' in locals() else 0.0,
                        'Risk_Models': 'M1 + M3',
                        'Current_Session': sess,
                        'Spread': round(cost_ratio * 100, 1) if 'cost_ratio' in locals() else 0.0,
                        'Bot_State': b_state
                    }, tf)
            except:
                pass
                
            # Execute Trade Phase'''

content = content.replace('            # Execute Trade Phase', new_logic)

with open('trading/execution_loop.py', 'w', encoding='utf-8') as f:
    f.write(content)
