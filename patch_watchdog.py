import os
with open('trading/master_watchdog.py', 'r') as f:
    content = f.read()

content = content.replace("stdout=sys.stdout,", "stdout=open('trading/live_engine.log', 'a'),")
content = content.replace("stderr=sys.stderr,", "stderr=subprocess.STDOUT,")

with open('trading/master_watchdog.py', 'w') as f:
    f.write(content)
