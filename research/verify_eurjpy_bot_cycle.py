import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, shutdown_mt5
from trading.eurjpy_bot import EURJPYTripleEngine

if not initialize_mt5():
    print("MT5 initialization failed")
    sys.exit(1)

try:
    print("Initializing EURJPYTripleEngine for verification test...")
    engine = EURJPYTripleEngine()
    print("Running 1 single cycle...")
    engine.run_cycle()
    print("SUCCESS: 1 cycle executed cleanly with 0 errors!")
finally:
    shutdown_mt5()
