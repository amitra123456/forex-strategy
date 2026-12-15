"""
ANT_FOREX Watchdog & Operational Sentinel
Monitors MT5 terminal connection, execution_loop process health,
and active trade position safety every 60 seconds.
If the bot crashes or stops, the watchdog automatically revives it for the 8 active pairs.
"""

import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime, timezone
import MetaTrader5 as mt5

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure") and sys.stderr is not None:
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
WATCHDOG_LOG = LOG_DIR / "watchdog.log"
STATE_FILE = LOG_DIR / "watchdog_state.json"

sys.path.insert(0, str(PROJECT_ROOT))
from trading.bot_manager import find_bot_processes, start_bot, is_bot_running, close_mt5_position
from trading.mt5_feed import initialize_mt5
from data.db_manager import get_pair_parameters

ACTIVE_SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "USDCAD", "XAUUSD", "AUDNZD"]

def log_event(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] [WATCHDOG] {msg}"
    print(formatted)
    try:
        with open(WATCHDOG_LOG, "a", encoding="utf-8", errors="replace") as f:
            f.write(formatted + "\n")
    except Exception:
        pass

def run_watchdog_cycle():
    now_utc = datetime.now(timezone.utc)
    status_report = {
        "timestamp": now_utc.isoformat(),
        "mt5_connected": False,
        "bot_running": False,
        "bot_pid": None,
        "open_positions_count": 0,
        "actions_taken": [],
        "errors": []
    }

    # 1. MT5 Terminal Connection Check
    try:
        if not mt5.initialize():
            log_event("[WARN] MT5 not initialized. Attempting re-initialization...")
            if initialize_mt5():
                log_event("[OK] MT5 successfully re-initialized.")
                status_report["mt5_connected"] = True
            else:
                log_event("[FAIL] MT5 initialization failed.")
                status_report["errors"].append("MT5 initialization failed")
        else:
            term_info = mt5.terminal_info()
            if term_info and term_info.connected:
                status_report["mt5_connected"] = True
            else:
                log_event("[WARN] MT5 terminal ping failed or disconnected. Re-connecting...")
                mt5.shutdown()
                time.sleep(1)
                if initialize_mt5():
                    status_report["mt5_connected"] = True
                    log_event("[OK] MT5 terminal re-connected.")
                else:
                    status_report["errors"].append("MT5 reconnect failed")
    except Exception as e:
        log_event(f"[ERROR] checking MT5: {e}")
        status_report["errors"].append(f"MT5 error: {e}")

    # 2. Execution Bot Health & Auto-Revival
    try:
        procs = find_bot_processes()
        if len(procs) > 1:
            log_event(f"[WARN] Multiple execution bot processes detected ({[p.pid for p in procs]}). Terminating excess instances...")
            for p in procs[1:]:
                try:
                    p.terminate()
                except Exception:
                    pass
            time.sleep(1)
            procs = find_bot_processes()

        if procs:
            status_report["bot_running"] = True
            status_report["bot_pid"] = procs[0].pid
        else:
            log_event("[ALERT] Execution bot is NOT running! Initiating automatic revival for 9 active pairs...")
            ok, msg = start_bot(symbols=ACTIVE_SYMBOLS, timeframe="M15", sleep_sec=60)
            if ok:
                time.sleep(2)
                r2, pid2 = is_bot_running()
                status_report["bot_running"] = r2
                status_report["bot_pid"] = pid2
                action_msg = f"Revived bot successfully (PID {pid2})"
                log_event(f"[OK] {action_msg}")
                status_report["actions_taken"].append(action_msg)
            else:
                log_event(f"[FAIL] Failed to revive bot: {msg}")
                status_report["errors"].append(f"Bot start failed: {msg}")
    except Exception as e:
        log_event(f"[ERROR] verifying bot process: {e}")
        status_report["errors"].append(f"Bot check error: {e}")

    # 3. Position & Order Safety Guardian
    try:
        if status_report["mt5_connected"]:
            positions = mt5.positions_get()
            if positions is not None:
                status_report["open_positions_count"] = len(positions)
                for pos in positions:
                    sym = pos.symbol.upper()
                    if "EURGBP" in sym:
                        log_event(f"[WARN] Notice: Found legacy EURGBP position ticket #{pos.ticket}. Monitoring...")
                    
                    # Verify Stop-Loss presence
                    if pos.sl == 0.0:
                        log_event(f"[WARN] Unprotected position detected on {sym} ticket #{pos.ticket} (SL = 0.0).")
                        db_p = get_pair_parameters(sym)
                        sl_pips = float(db_p.get("sl_pips", 20.0))
                        pip_mult = 10.0 if "XAU" in sym else (100.0 if "JPY" in sym else 10000.0)
                        digits = 3 if "JPY" in sym else (2 if "XAU" in sym else 5)
                        new_sl = round(pos.price_open - (sl_pips / pip_mult), digits) if pos.type == mt5.ORDER_TYPE_BUY else round(pos.price_open + (sl_pips / pip_mult), digits)
                        req = {
                            "action": mt5.TRADE_ACTION_SLTP,
                            "position": pos.ticket,
                            "symbol": pos.symbol,
                            "sl": new_sl,
                            "tp": pos.tp
                        }
                        res = mt5.order_send(req)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            action_msg = f"Injected emergency SL {new_sl} on unprotected ticket #{pos.ticket}"
                            log_event(f"[SHIELD] {action_msg}")
                            status_report["actions_taken"].append(action_msg)
    except Exception as e:
        log_event(f"[ERROR] monitoring positions: {e}")
        status_report["errors"].append(f"Position check error: {e}")

    # Save state to file for UI and Agent query
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(status_report, f, indent=2)
    except Exception:
        pass

    log_event(f"Heartbeat OK | MT5: {'Connected' if status_report['mt5_connected'] else 'DOWN'} | Bot: {'Running (PID ' + str(status_report['bot_pid']) + ')' if status_report['bot_running'] else 'STOPPED'} | Positions: {status_report['open_positions_count']}")
    return status_report

def main():
    log_event("===================================================================")
    log_event("[START] ANT_FOREX Operational Sentinel & Watchdog Agent Activated")
    log_event(f"Universe: {ACTIVE_SYMBOLS} (EUR/GBP research only)")
    log_event("Cadence: 60-Second Liveness & Safety Evaluation")
    log_event("===================================================================")

    while True:
        try:
            run_watchdog_cycle()
        except Exception as e:
            log_event(f"[ERROR] Unexpected cycle error: {e}")
        time.sleep(60)

if __name__ == "__main__":
    main()
