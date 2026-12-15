import json
import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")

def test_load_all():
    with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    conn = sqlite3.connect(PROJECT_ROOT / "data" / "forex_params.db")
    c = conn.cursor()
    c.execute("SELECT symbol, notes, portfolio_config_json FROM pair_parameters;")
    db_pairs = {r[0]: {"notes": r[1], "cfg": json.loads(r[2]) if r[2] else {}} for r in c.fetchall()}
    conn.close()

    for p in ["USDCAD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "XAUUSD", "AUDUSD"]:
        pcfg = cfg.get(p, {})
        print(f"Loaded {p}: engines = {[k for k, v in pcfg.items() if isinstance(v, dict) and ('ENABLED' in v or 'STRATEGY' in v)]}")

test_load_all()
