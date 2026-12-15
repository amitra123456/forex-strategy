import psutil
import time

for p in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        cmd = p.info.get('cmdline')
        if cmd:
            cmd_str = ' '.join(cmd)
            if 'execution_loop.py' in cmd_str or 'xauusd_bot.py' in cmd_str or 'master_watchdog.py' in cmd_str:
                print(f"Killing {p.pid} - {cmd_str}")
                p.kill()
    except Exception as e:
        pass
