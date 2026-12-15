"""
ANT_FOREX Production System Auto-Recovery & Service Launcher
============================================================
Ensures all required trading components are running after a machine reboot or startup:
  1. MetaTrader 5 Terminal (terminal64.exe)
  2. Master Watchdog Supervisor (trading/master_watchdog.py)
  3. All 8 Multi-Engine Production Bots:
       - GBPUSD_Engine (trading/gbpusd_bot.py)
       - EURUSD_Engine (trading/eurusd_bot.py)
       - USDJPY_Engine (trading/usdjpy_bot.py)
       - XAUUSD_Engine (trading/xauusd_bot.py)
       - GBPJPY_Engine (trading/gbpjpy_bot.py)
       - AUDUSD_Engine (trading/audusd_bot.py)
       - USDCAD_Engine (trading/usdcad_bot.py)
       - EURJPY_Engine (trading/eurjpy_bot.py)
  4. Friday Auto-Liquidator (trading/friday_auto_liquidate.py)
  5. Streamlit Live UI Dashboard (app_dual_engine.py on port 8501)
"""

import sys
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import os
import time
import subprocess
from pathlib import Path
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable
MT5_EXE_PATH = Path(r"C:\Program Files\MetaTrader 5\terminal64.exe")

# Legacy pair bots & paper bot are disabled in trading/dual_config.json and pruned to avoid unnecessary CPU/RAM load.
REQUIRED_BOTS = [
    # ("GBPUSD", "trading/gbpusd_bot.py"),
    # ("EURUSD", "trading/eurusd_bot.py"),
    # ("USDJPY", "trading/usdjpy_bot.py"),
    # ("XAUUSD", "trading/xauusd_bot.py"),
    # ("GBPJPY", "trading/gbpjpy_bot.py"),
    # ("AUDUSD", "trading/audusd_bot.py"),
    # ("USDCAD", "trading/usdcad_bot.py"),
    # ("EURJPY", "trading/eurjpy_bot.py"),
    # ("Paper_Trading_Engine", "trading/institutional_paper_bot.py"),
    ("Friday_Liquidator", "trading/friday_auto_liquidate.py"),
    ("Production_Trailing_Manager", "trading/production_trailing_manager.py"),
    ("CrossAsset_80h_Breakout_Engine", "trading/cross_asset_80h_breakout_bot.py"),
    ("PairSpecific_GBPJPY_EURUSD_Engine", "trading/pair_specific_gbpjpy_eurusd_engine.py"),
    ("AUDJPY_H1_MR_Engine", "trading/audjpy_h1_mean_reversion_bot.py"),
    ("CHFJPY_D1_Trend_Engine", "trading/chfjpy_d1_trend_bot.py"),
    ("TokyoFix_MonthEnd_Engine", "trading/tokyo_fix_month_end_bot.py"),
    ("GLD_50MA_Trend_Engine", "trading/gld_50ma_trend_bot.py"),
]

def find_process_by_name(proc_name: str):
    """Find running process by executable name."""
    matches = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if proc.info["name"] and proc.info["name"].lower() == proc_name.lower():
                matches.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return matches

def find_python_processes():
    """Find running python processes and their command lines."""
    py_procs = {}
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.info["name"] and "python" in proc.info["name"].lower():
                cmdline = " ".join(proc.info["cmdline"] or [])
                py_procs[proc.info["pid"]] = cmdline
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return py_procs

def ensure_mt5_running():
    """Ensures MetaTrader 5 terminal64.exe is running."""
    mt5_procs = find_process_by_name("terminal64.exe")
    if mt5_procs:
        pids = [str(p.pid) for p in mt5_procs]
        print(f"✅ MetaTrader 5 (terminal64.exe) is already running (PID: {', '.join(pids)})")
        return True

    if not MT5_EXE_PATH.exists():
        print(f"❌ Error: MT5 executable not found at {MT5_EXE_PATH}")
        return False

    print("🚀 Launching MetaTrader 5 terminal64.exe...")
    DETACHED_FLAG = 0x00000008 | 0x00000200 # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([str(MT5_EXE_PATH)], creationflags=DETACHED_FLAG, close_fds=True)
    
    # Wait for MT5 to initialize
    for _ in range(12):
        time.sleep(1)
        if find_process_by_name("terminal64.exe"):
            print("✅ MetaTrader 5 initialized successfully.")
            return True

    print("⚠️ MetaTrader 5 was launched; awaiting full connection.")
    return True

def ensure_watchdog_running():
    """Ensures master_watchdog.py and all REQUIRED_BOTS are running."""
    py_procs = find_python_processes()
    watchdog_pids = [pid for pid, cmd in py_procs.items() if "master_watchdog.py" in cmd]
    DETACHED_FLAG = 0x00000008 | 0x00000200 | 0x08000000

    if watchdog_pids:
        print(f"✅ Master Watchdog is already running (PID: {', '.join(map(str, watchdog_pids))})")
        log_f = open(PROJECT_ROOT / "trading" / "live_engine.log", "a", encoding="utf-8", errors="replace")
        for name, script in REQUIRED_BOTS:
            if not any(script in cmd for cmd in py_procs.values()):
                print(f"🚀 Launching missing service {name} ({script})...")
                subprocess.Popen(
                    [PYTHON_EXE, "-u", script],
                    cwd=str(PROJECT_ROOT),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    creationflags=DETACHED_FLAG,
                    close_fds=False
                )
                time.sleep(2)
        return True

    print("🚀 Launching Master Watchdog (trading/master_watchdog.py)...")
    log_f = open(PROJECT_ROOT / "trading" / "live_engine.log", "a", encoding="utf-8", errors="replace")
    subprocess.Popen(
        [PYTHON_EXE, "-u", "trading/master_watchdog.py"],
        cwd=str(PROJECT_ROOT),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=DETACHED_FLAG,
        close_fds=False
    )

    print("⏳ Master Watchdog started. Allowing 12 seconds for staggered bot spin-up...")
    time.sleep(12)
    return True

def ensure_streamlit_running():
    """Ensures Streamlit dashboard (app.py) is running on port 8501."""
    py_procs = find_python_processes()
    st_pids = [pid for pid, cmd in py_procs.items() if "app.py" in cmd or "app_dual_engine.py" in cmd]

    if st_pids:
        print(f"✅ Streamlit UI Dashboard is already running (PID: {', '.join(map(str, st_pids))})")
        return True

    print("🚀 Launching Streamlit UI Dashboard (port 8501)...")
    DETACHED_FLAG = 0x00000008 | 0x00000200 | 0x08000000
    subprocess.Popen(
        [PYTHON_EXE, "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"],
        cwd=str(PROJECT_ROOT),
        creationflags=DETACHED_FLAG,
        close_fds=True
    )
    time.sleep(3)
    print("✅ Streamlit UI Dashboard launched (http://localhost:8501).")
    return True

def audit_all_services():
    """Audits all system components and prints a comprehensive health matrix."""
    print("\n" + "=" * 95)
    print("📊 ANT_FOREX SYSTEM SERVICE AUDIT & HEALTH STATUS")
    print("=" * 95)

    py_procs = find_python_processes()
    mt5_procs = find_process_by_name("terminal64.exe")

    # MT5 status
    mt5_status = f"🟢 ONLINE (PID: {mt5_procs[0].pid})" if mt5_procs else "🔴 OFFLINE"
    print(f"{'MetaTrader 5 Terminal':<35} : {mt5_status}")
    if mt5_procs:
        try:
            import MetaTrader5 as mt5
            if mt5.initialize():
                term = mt5.terminal_info()
                acct = mt5.account_info()
                t_ok = bool(term.trade_allowed) if term is not None else False
                a_ok = bool(acct.trade_allowed) if acct is not None else False
                algo_badge = "🟢 ENABLED" if (t_ok and a_ok) else f"🔴 DISABLED (terminal={t_ok}, account={a_ok} — Press Ctrl+E in MT5!)"
                print(f"{'MT5 Client Algo Trading':<35} : {algo_badge}")
                mt5.shutdown()
        except Exception:
            pass

    # Watchdog status
    watchdog_pids = [pid for pid, cmd in py_procs.items() if "master_watchdog.py" in cmd]
    wd_status = f"🟢 ONLINE (PID: {watchdog_pids[0]})" if watchdog_pids else "🔴 OFFLINE"
    print(f"{'Master Watchdog Supervisor':<35} : {wd_status}")

    # Streamlit status
    st_pids = [pid for pid, cmd in py_procs.items() if "app.py" in cmd or "app_dual_engine.py" in cmd]
    st_status = f"🟢 ONLINE (PID: {st_pids[0]} | Port 8501)" if st_pids else "🔴 OFFLINE"
    print(f"{'Streamlit Live Dashboard':<35} : {st_status}")

    print("-" * 95)
    print(f"{'Trading Bot Engine':<35} | {'Status':<15} | {'PID':<10} | {'Script'}")
    print("-" * 95)

    all_bots_online = True
    for name, script in REQUIRED_BOTS:
        matching_pids = [pid for pid, cmd in py_procs.items() if script in cmd]
        if matching_pids:
            status_str = "🟢 ONLINE"
            pid_str = str(matching_pids[0])
        else:
            status_str = "🔴 OFFLINE"
            pid_str = "N/A"
            all_bots_online = False

        print(f"{name:<35} | {status_str:<15} | {pid_str:<10} | {script}")

    print("=" * 95)
    if mt5_procs and watchdog_pids and all_bots_online:
        print("✅ ALL ANT_FOREX PRODUCTION ENGINES ARE FULLY OPERATIONAL AND HEALTHY!")
    else:
        print("⚠️ Some services are still launching or offline. Re-run scripts/start_all_services.py if needed.")

def main():
    print("=" * 80)
    print("🚀 ANT_FOREX AUTONOMOUS RECOVERY & PRODUCTION LAUNCHER")
    print("=" * 80)

    # 1. MetaTrader 5
    ensure_mt5_running()

    # 2. Master Watchdog & Bots
    ensure_watchdog_running()

    # 3. Streamlit Dashboard
    ensure_streamlit_running()

    # 4. Final System Health Audit
    audit_all_services()

if __name__ == "__main__":
    main()
