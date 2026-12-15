import re

with open('trading/execution_loop.py', 'r', encoding='utf-8') as f:
    content = f.read()

new_dict = '''FOREX_PAIRS = {
    "GBPUSD": {"spread_buffer": 1.0, "tick_size": 0.00001, "pip_mult": 10000.0}
}'''

content = re.sub(r'FOREX_PAIRS\s*=\s*\{.*?\n\}', new_dict, content, flags=re.DOTALL)

with open('trading/execution_loop.py', 'w', encoding='utf-8') as f:
    f.write(content)
