import re

with open('trading/master_watchdog.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace all occurrences of 8-space indentation in that block with 4-space indentation
pattern = r'(    log_file = open\(\'trading/live_engine\.log\'.*?\n)        creationflags = 0x08000000(.*?cwd=os\.path\.abspath\(.*?\),)'
replacement = r'\1    creationflags = 0x08000000\2'

content = re.sub(pattern, replacement, content, flags=re.DOTALL)
# Actually, the easiest way is just to rewrite the function cleanly using string replacement.
