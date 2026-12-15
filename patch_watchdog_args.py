with open('trading/master_watchdog.py', 'r') as f:
    content = f.read()

# Replace the script string with a list containing arguments for subprocess
content = content.replace('{"name": "GBPUSD_Engine", "script": "trading/execution_loop.py", "process": None}', '{"name": "GBPUSD_Engine", "script": ["trading/execution_loop.py", "--symbols", "GBPUSD"], "process": None}')

# Fix the subprocess call to handle lists
content = content.replace('subprocess.Popen([sys.executable, bot[\'script\']],', 'subprocess.Popen([sys.executable] + (bot[\'script\'] if isinstance(bot[\'script\'], list) else [bot[\'script\']]),')

with open('trading/master_watchdog.py', 'w') as f:
    f.write(content)
