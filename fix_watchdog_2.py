import re

with open('trading/master_watchdog.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Let's use regex to find the block and replace it with proper 8-space indentation
pattern = r'(\s*)creationflags = 0x08000000.*?\)'
replacement = '''\\1creationflags = 0x08000000
\\1process = subprocess.Popen(
\\1    [sys.executable] + (bot_config['script'] if isinstance(bot_config['script'], list) else [bot_config['script']]),
\\1    stdout=log_file,
\\1    stderr=subprocess.STDOUT,
\\1    cwd=os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
\\1    env=env,
\\1    creationflags=creationflags
\\1)'''

content = re.sub(pattern, replacement, content, flags=re.DOTALL)

with open('trading/master_watchdog.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("Indentation fixed.")
