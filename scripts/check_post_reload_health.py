r"""Checks post-reload process health (single instance per bot, MT5, Watchdog, Streamlit) and recent log errors."""

from pathlib import Path
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPECTED = [
    "master_watchdog.py",
    "gbpusd_bot.py",
    "eurusd_bot.py",
    "usdjpy_bot.py",
    "xauusd_bot.py",
    "gbpjpy_bot.py",
    "audusd_bot.py",
    "usdcad_bot.py",
    "eurjpy_bot.py",
    "production_trailing_manager.py",
    "cross_asset_80h_breakout_bot.py",
    "pair_specific_gbpjpy_eurusd_engine.py",
    "friday_auto_liquidate.py",
]

mt5_pids = []
streamlit_pids = []
counts = {k: [] for k in EXPECTED}

for proc in psutil.process_iter(["pid", "name", "cmdline"]):
    try:
        name = (proc.info.get("name") or "").lower()
        if name == "terminal64.exe":
            mt5_pids.append(proc.pid)
            continue
        cmdline = proc.info.get("cmdline") or []
        cmd_str = " ".join(cmdline).lower()
        if "streamlit" in cmd_str or "app.py" in cmd_str:
            if "python" in name or "streamlit" in name:
                streamlit_pids.append(proc.pid)
        if "python" in name:
            for k in EXPECTED:
                if any(Path(a).name == k for a in cmdline):
                    counts[k].append(proc.pid)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

print("=== LIVE PROCESS HEALTH ===")
print(f"  terminal64.exe (MT5)         : {mt5_pids}")
print(f"  Streamlit Dashboard          : {streamlit_pids}")
for k in EXPECTED:
    print(f"  {k:30s}: {counts[k]}")

log_path = PROJECT_ROOT / "trading" / "live_engine.log"
if log_path.exists():
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
    errs = [ln for ln in lines if "Traceback" in ln or "SyntaxError" in ln or "ImportError" in ln or "NameError" in ln]
    print(f"\nRecent log lines checked: {len(lines)} | Critical errors found: {len(errs)}")
    for e in errs[-10:]:
        print("  ERR:", e)
    print("\n--- Last 15 lines of trading/live_engine.log ---")
    for ln in lines[-15:]:
        print(" ", ln)
