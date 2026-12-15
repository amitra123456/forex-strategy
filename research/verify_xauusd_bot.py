import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, shutdown_mt5
from trading.xauusd_bot import XAUUSDTripleEngine

if not initialize_mt5():
    print("MT5 initialization failed")
    sys.exit(1)

try:
    print("Instantiating XAUUSDTripleEngine...")
    engine = XAUUSDTripleEngine()
    print("Running single cycle...")
    engine.run_cycle()
    print("SUCCESS: XAUUSD single cycle completed with zero errors!")
finally:
    shutdown_mt5()
