import re
with open('trading/eurjpy_bot.py', 'r', encoding='utf-8') as f:
    content = f.read()

guard_logic = """
        # [NEW] NY Afternoon Deadzone Block (16:00 - 19:00 UTC)
        if 16 <= now_utc.hour < 19:
            return
            
        # [NEW] Mean-Reversion Guard (Block if distance from M15 EMA50 > 0.8 ATR)
        if len(df) > 50:
            import numpy as np
            last_c = float(df['close'].iloc[-1])
            ema50 = float(df['close'].ewm(span=50).mean().iloc[-1])
            tr = np.maximum(df['high'] - df['low'], np.maximum(abs(df['high'] - df['close'].shift()), abs(df['low'] - df['close'].shift())))
            atr14 = float(tr.rolling(14).mean().iloc[-1])
            dist_atr = abs(last_c - ema50) / (atr14 + 1e-9)
            if dist_atr > 0.8:
                return
"""

pattern = r'(def evaluate_eei.*?\"\"\")'

if "NY Afternoon Deadzone Block" not in content:
    content = re.sub(pattern, r'\1\n' + guard_logic, content, flags=re.DOTALL)
    with open('trading/eurjpy_bot.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Patched EURJPY")
