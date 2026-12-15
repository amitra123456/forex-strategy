import psutil
for p in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        cmd = p.info.get('cmdline')
        if cmd and 'execution_loop.py' in ' '.join(cmd):
            print(f"Killing {p.pid}")
            p.kill()
    except Exception:
        pass
