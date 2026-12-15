with open('trading/master_watchdog.py', 'r') as f:
    content = f.read()

import re
content = re.sub(r'subprocess\.Popen\(\s*\[sys\.executable,\s*bot_config\[\'script\'\]\],', 'subprocess.Popen([sys.executable] + (bot_config[\'script\'] if isinstance(bot_config[\'script\'], list) else [bot_config[\'script\']]),', content)

content = re.sub(r'subprocess\.Popen\(\s*\[sys\.executable,\s*bot\[\'script\'\]\],', 'subprocess.Popen([sys.executable] + (bot[\'script\'] if isinstance(bot[\'script\'], list) else [bot[\'script\']]),', content)


with open('trading/master_watchdog.py', 'w') as f:
    f.write(content)
