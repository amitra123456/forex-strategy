r"""
Gracefully reloads the 10 updated live trading daemons with fresh Python processes
without touching MetaTrader 5 (terminal64.exe), open MT5 positions, or master_watchdog.py.
master_watchdog.py automatically adopts the freshly spawned PIDs via find_running_script_proc().
"""

import os
import subprocess
import sys
import time
from pathlib import Path
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TARGET_SCRIPTS = [
    "trading/gbpusd_bot.py",
    "trading/eurusd_bot.py",
    "trading/usdjpy_bot.py",
    "trading/xauusd_bot.py",
    "trading/gbpjpy_bot.py",
    "trading/audusd_bot.py",
    "trading/usdcad_bot.py",
    "trading/eurjpy_bot.py",
    "trading/production_trailing_manager.py",
    "trading/centurion_engine.py",
]


def main():
    my_pid = os.getpid()
    basenames = {Path(s).name for s in TARGET_SCRIPTS}

    print("=== STEP 1: Terminating old bot processes (leaving MT5 & Watchdog untouched) ===")
    killed = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid == my_pid:
                continue
            pname = (proc.info.get("name") or "").lower()
            if "python" not in pname:
                continue
            cmdline = proc.info.get("cmdline") or []
            matched = [Path(arg).name for arg in cmdline if Path(arg).name in basenames]
            if matched:
                old_pid = proc.pid
                proc.terminate()
                killed.append((old_pid, matched[0]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    gone, alive = psutil.wait_procs(
        [psutil.Process(pid) for pid, _ in killed if psutil.pid_exists(pid)],
        timeout=4.0,
    )
    for p in alive:
        try:
            p.kill()
        except Exception:
            pass

    for pid, bname in killed:
        print(f"  [STOPPED] {bname} (old PID {pid})")

    print("\n=== STEP 2: Spawning fresh bot processes on updated codebase ===")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    log_path = PROJECT_ROOT / "trading" / "live_engine.log"
    creationflags = 0x08000000 | 0x00000008 | 0x00000200

    spawned = []
    for rel_script in TARGET_SCRIPTS:
        bname = Path(rel_script).name
        # Skip if master_watchdog happened to respawn this one in the last second
        already = None
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                if proc.pid != my_pid and "python" in (proc.info.get("name") or "").lower():
                    if any(Path(a).name == bname for a in (proc.info.get("cmdline") or [])):
                        already = proc.pid
                        break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if already:
            print(f"  [ALREADY LIVE] {rel_script} (PID {already})")
            spawned.append((bname, already))
            continue

        log_f = open(log_path, "a", encoding="utf-8", errors="replace")
        p = subprocess.Popen(
            [sys.executable, rel_script],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=str(PROJECT_ROOT),
            env=env,
            creationflags=creationflags,
        )
        print(f"  [STARTED] {rel_script} -> new PID {p.pid}")
        spawned.append((bname, p.pid))
        time.sleep(0.4)

    print(f"\nReloaded {len(spawned)}/10 processes cleanly.")


if __name__ == "__main__":
    main()
