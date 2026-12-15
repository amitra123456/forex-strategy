import psutil

for p in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        files = p.open_files()
        for f in files:
            if 'live_engine.log' in f.path:
                print(f"PID {p.pid}: {p.info.get('cmdline')}")
    except Exception:
        pass
