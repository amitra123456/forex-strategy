import re

with open('trading/master_watchdog.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if "creationflags = 0x08000000" in line:
        line = line.lstrip()
        line = "        " + line # 8 spaces
    if "process = subprocess.Popen(" in line:
        line = line.lstrip()
        line = "        " + line
    if "[sys.executable] +" in line:
        line = line.lstrip()
        line = "            " + line
    if "stdout=log_file," in line:
        line = line.lstrip()
        line = "            " + line
    if "stderr=subprocess.STDOUT," in line:
        line = line.lstrip()
        line = "            " + line
    if "cwd=os.path.abspath" in line:
        line = line.lstrip()
        line = "            " + line
    if "env=env," in line:
        line = line.lstrip()
        line = "            " + line
    if "creationflags=creationflags" in line:
        line = line.lstrip()
        line = "            " + line
    if "    )" in line and "creationflags=creationflags" not in line:
        pass # Actually let's just write a clean script to rewrite the function
    new_lines.append(line)

# Let's just do a clean rewrite of the function to be absolutely safe.
