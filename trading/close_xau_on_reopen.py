"""
Automated Weekend Re-open Position Closer for XAUUSD (Ticket #58747161664)
===========================================================================
Monitors MT5 for market re-opening on Sunday (18:00 EDT / 22:00 UTC) and
instantly liquidates the position at market as requested by user.
"""

import time
import sys
from datetime import datetime, timezone
from pathlib import Path
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.bot_manager import initialize_mt5, shutdown_mt5, close_mt5_position

TARGET_TICKET = 58747161664
SYMBOL = "XAUUSD"

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [XAU_REOPEN_CLOSER] {msg}", flush=True)

def main():
    log(f"Starting XAUUSD Auto-Close Watcher for Ticket #{TARGET_TICKET}...")

    while True:
        try:
            if not initialize_mt5():
                time.sleep(10)
                continue

            pos = mt5.positions_get(ticket=TARGET_TICKET)
            if not pos:
                # Check if position is already closed
                all_pos = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.ticket == TARGET_TICKET]
                if not all_pos:
                    log(f"[OK] Target position #{TARGET_TICKET} is no longer open in MT5. Mission complete.")
                    break

            p = pos[0]
            tick = mt5.symbol_info_tick(SYMBOL)

            # Attempt close
            ok, msg = close_mt5_position(TARGET_TICKET)
            if ok:
                log(f"[SUCCESS] Position #{TARGET_TICKET} closed: {msg}")
                break
            else:
                if "10018" in msg:
                    # Market still closed, sleep and retry
                    time.sleep(15)
                else:
                    log(f"Attempt failed: {msg}. Retrying in 10s...")
                    time.sleep(10)

        except Exception as e:
            log(f"Exception: {e}")
            time.sleep(15)

    shutdown_mt5()

if __name__ == "__main__":
    main()
