import os
import psutil

my_pid = os.getpid()
found = False
for p in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        if p.pid == my_pid:
            continue
        cmdline = p.info.get('cmdline')
        if cmdline and any(str(arg).endswith('eurjpy_bot.py') for arg in cmdline):
            print(f"Killing eurjpy_bot (PID {p.pid})...")
            p.kill()
            found = True
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

if found:
    print("Successfully killed eurjpy_bot. Watchdog will restart it.")
else:
    print("No separate eurjpy_bot process found.")
