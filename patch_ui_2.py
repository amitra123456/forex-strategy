import re

with open('app_dual_engine.py', 'r', encoding='utf-8') as f:
    content = f.read()

pattern = r'(elif ek == \"M15_SNIPER\":.*?strat_icon = \".*?\"\n)(\s*else:)'
inject = r'\1                          elif ek == "EEI":\n                              strat_key_id = f"strat_box_sm1_{pair}"\n                              pill_cls = "pill-m1"\n                              strat_badge = "System 4"\n                              strat_title = "EEI Early Ignition"\n                              strat_icon = "🔥"\n\2'

if re.search(pattern, content, flags=re.DOTALL):
    content = re.sub(pattern, inject, content, flags=re.DOTALL)
    with open('app_dual_engine.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Patched rendering loop 2!")
else:
    print("Could not find pattern")

