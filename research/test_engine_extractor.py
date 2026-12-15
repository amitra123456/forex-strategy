import json
import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")

with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

print("Config loaded with pairs:", list(config.keys()))

def get_engine_data(pair, eng_key, cfg):
    pcfg = cfg.get(pair, {})
    return pcfg.get(eng_key, {})

for p in ["USDCAD", "EURUSD", "GBPUSD"]:
    print(f"\n--- {p} ---")
    for ek in ["M1_M3", "M15_SNIPER", "SM1"]:
        ed = get_engine_data(p, ek, config)
        print(f"  {ek}: Enabled={ed.get('ENABLED', True)}, SL={ed.get('SL_PIPS', ed.get('SL_ATR_MULT'))}, TP={ed.get('TP_PIPS', ed.get('TP_ATR_MULT'))}")
