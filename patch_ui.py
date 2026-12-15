with open('app_dual_engine.py', 'r', encoding='utf-8') as f:
    content = f.read()

old_block = '''            elif "SNIPER" in ek:
                row_cls = "diag-row-sniper"
                pill_cls = "pill-sniper"
                strat_title = "System 2: M15 Sniper Pullback"
                strat_icon = "🎯"
                accent_color = "#c084fc"
            else:'''

new_block = '''            elif "SNIPER" in ek:
                row_cls = "diag-row-sniper"
                pill_cls = "pill-sniper"
                strat_title = "System 2: M15 Sniper Pullback"
                strat_icon = "🎯"
                accent_color = "#c084fc"
            elif "EEI" in ek:
                row_cls = "diag-row-sm1"
                pill_cls = "pill-m1"
                strat_title = "System 4: EEI Early Ignition"
                strat_icon = "🔥"
                accent_color = "#f59e0b"
            else:'''

# The original might have ?? instead of emoji because of encoding.
# Let's just find "elif \"SNIPER\" in ek:" and use regex or split.

import re

# Match the elif "SNIPER" block
pattern = r'(elif \"SNIPER\" in ek:.*?accent_color = \"#c084fc\"\n)(\s*else:)'
if re.search(pattern, content, flags=re.DOTALL):
    inject = r'\1            elif "EEI" in ek:\n                row_cls = "diag-row-sm1"\n                pill_cls = "pill-m1"\n                strat_title = "System 4: EEI Early Ignition"\n                strat_icon = "🔥"\n                accent_color = "#f59e0b"\n\2'
    content = re.sub(pattern, inject, content, flags=re.DOTALL)
    with open('app_dual_engine.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Patched rendering loop 1!")

# There is a second place where it renders "System 3"!
# strat_title = "SM1 Swing Alpha" if ek == "SM1" else "SM1/SM3 Swing Expansion"
pattern2 = r'(elif ek == \"SM1\":.*?strat_title = \"SM1 Swing Alpha\".*?)\n(\s*else:\n\s*strat_key_id = f\"strat_box_sm1_\{pair\}\"\n\s*pill_cls = \"pill-sm1\"\n\s*strat_badge = \"System 3\"\n\s*strat_title = \"SM1/SM3 Swing Expansion\".*?)'
# It might be easier to just manually edit it or use a simple replace.

