import os, glob, re

bot_files = glob.glob('trading/*_bot.py')

guard_logic = """
        # [NEW] NY Afternoon Deadzone Block (16:00 - 19:00 UTC)
        if 16 <= now_utc.hour < 19:
            return
            
        # [NEW] Mean-Reversion Guard (Block if distance from M15 EMA50 > 0.8 ATR)
        if len(bars) > 50:
            import numpy as np
            last_c = float(bars['close'].iloc[-1])
            ema50 = float(bars['close'].ewm(span=50).mean().iloc[-1])
            tr = np.maximum(bars['high'] - bars['low'], np.maximum(abs(bars['high'] - bars['close'].shift()), abs(bars['low'] - bars['close'].shift())))
            atr14 = float(tr.rolling(14).mean().iloc[-1])
            dist_atr = abs(last_c - ema50) / (atr14 + 1e-9)
            if dist_atr > 0.8:
                return
"""

for bf in bot_files:
    if 'xauusd_bot.py' in bf:
        continue # Already patched
        
    with open(bf, 'r', encoding='utf-8') as f:
        content = f.read()
        
    pattern = r'(def evaluate_eei.*?if not cfg\.get\(\"ENABLED\", (?:True|False)\):\n\s*return)'
    
    if re.search(pattern, content, flags=re.DOTALL):
        if "NY Afternoon Deadzone" not in content:
            new_content = re.sub(pattern, r'\1\n' + guard_logic, content, flags=re.DOTALL)
            with open(bf, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"Patched {bf}")
        else:
            print(f"Already patched {bf}")
    else:
        print(f"Could not find injection point in {bf}")

