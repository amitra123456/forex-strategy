import re

with open('trading/master_watchdog.py', 'r', encoding='utf-8') as f:
    content = f.read()

# We will just replace everything from "def start_bot(bot_config):" to the end of the function.
# The next function is "def main():"
parts = content.split('def main():')

fixed_func = '''def start_bot(bot_config):
    log(f"Starting {bot_config['name']} ({bot_config['script']})...")
    
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    log_file = open('trading/live_engine.log', 'a', encoding='utf-8', errors='replace')
    
    creationflags = 0x08000000
    process = subprocess.Popen(
        [sys.executable] + (bot_config['script'] if isinstance(bot_config['script'], list) else [bot_config['script']]),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=os.path.abspath(os.path.dirname(os.path.dirname(__file__))),
        env=env,
        creationflags=creationflags
    )
    bot_config['process'] = process
    log(f"{bot_config['name']} started with PID {process.pid}.")

'''

# Actually, we need to make sure we replace the old def start_bot
old_start_bot_pattern = r'def start_bot\(bot_config\):.*?def main\(\):'
if re.search(old_start_bot_pattern, content, flags=re.DOTALL):
    content = re.sub(old_start_bot_pattern, fixed_func + 'def main():', content, flags=re.DOTALL)
    with open('trading/master_watchdog.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Fixed absolutely completely.")

