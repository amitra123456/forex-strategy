import os
with open('trading/master_watchdog.py', 'r') as f:
    content = f.read()

content = content.replace('cwd=os.path.abspath(os.path.dirname(os.path.dirname(__file__)))', 'cwd=os.path.abspath(os.path.dirname(os.path.dirname(__file__))), env=dict(os.environ, PYTHONUNBUFFERED="1")')

with open('trading/master_watchdog.py', 'w') as f:
    f.write(content)
