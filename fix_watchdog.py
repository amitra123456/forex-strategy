import re

with open('trading/master_watchdog.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Look for subprocess.Popen(
#     [sys.executable] + ...
#     cwd=...,
#     env=env
# )

replacement = """    creationflags = 0x08000000 # CREATE_NO_WINDOW
    process = subprocess.Popen(
        [sys.executable] + (bot_config['script'] if isinstance(bot_config['script'], list) else [bot_config['script']]),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
        env=env,
        creationflags=creationflags
    )"""

# We'll just replace the entire Popen block.
# We can match it using regex.
pattern = r'process = subprocess\.Popen\(\s*\[sys\.executable\].*?env=env\s*\)'

if re.search(pattern, content, flags=re.DOTALL):
    content = re.sub(pattern, replacement, content, flags=re.DOTALL)
    with open('trading/master_watchdog.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Patched master_watchdog.py to use CREATE_NO_WINDOW")
else:
    print("Could not find Popen block in master_watchdog.py")
