import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, shutdown_mt5
from trading.audusd_bot import AUDUSDTripleEngine

if not initialize_mt5():
    print("MT5 initialization failed")
    sys.exit(1)

try:
    print("Instantiating AUDUSDTripleEngine...")
    engine = AUDUSDTripleEngine()
    print("Running single cycle...")
    engine.run_cycle()
    print("SUCCESS: AUDUSD single cycle completed with zero errors!")
finally:
    shutdown_mt5()
