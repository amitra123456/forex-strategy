import json
import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

conn = sqlite3.connect(PROJECT_ROOT / "data" / "forex_params.db")
c = conn.cursor()
c.execute("SELECT symbol, notes, portfolio_config_json FROM pair_parameters;")
db_params = {r[0]: {"notes": r[1], "cfg": json.loads(r[2]) if r[2] else {}} for r in c.fetchall()}
conn.close()

PAIR_METADATA = {
    "USDCAD": {"name": "USD/CAD", "flag": "🇨🇦", "desc": "Petrocurrency Macro Portfolio"},
    "EURUSD": {"name": "EUR/USD", "flag": "🇪🇺", "desc": "Triple-Engine Macro Portfolio"},
    "GBPUSD": {"name": "GBP/USD", "flag": "🇬🇧", "desc": "Triple-Engine Cross Alpha"},
    "USDJPY": {"name": "USD/JPY", "flag": "🇯🇵", "desc": "Yield Divergence Portfolio"},
    "GBPJPY": {"name": "GBP/JPY", "flag": "🇬🇧🇯🇵", "desc": "Dragon Cross Volatility Portfolio"},
    "XAUUSD": {"name": "XAU/USD", "flag": "🥇", "desc": "Precious Metals Breakout & Swing"},
    "AUDUSD": {"name": "AUD/USD", "flag": "🇦🇺", "desc": "Commodity Currency Portfolio"}
}

ENGINE_TITLES = {
    "M1_M3": ("System 1: M1/M3 Core Momentum", "🚀"),
    "M15_SNIPER": ("System 2: M15 Sniper Pullback", "🎯"),
    "SM1": ("System 3: SM1 Swing Alpha", "🌊"),
    "SM1_SM3": ("System 3: SM1/SM3 Swing Expansion", "🌊")
}

print("Loaded metadata for", len(PAIR_METADATA), "pairs.")
