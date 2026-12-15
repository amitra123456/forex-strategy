"""
Institutional Migration: Convert all Pairs and Strategies to Dynamic ATR
========================================================================
Converts all fixed pips across the 7 active portfolio pairs to calibrated Dynamic ATR.
Syncs both trading/dual_config.json and data/forex_params.db.
"""

import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent

config_path = PROJECT_ROOT / "trading" / "dual_config.json"
with open(config_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

# Calibrations for all pairs & systems:
# 1. USDCAD
cfg["USDCAD"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["USDCAD"]["M1_M3"]["SL_ATR_MULT"] = 2.0
cfg["USDCAD"]["M1_M3"]["TP_ATR_MULT"] = 2.8

cfg["USDCAD"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["USDCAD"]["M15_SNIPER"]["SL_ATR_MULT"] = 2.0
cfg["USDCAD"]["M15_SNIPER"]["TP_ATR_MULT"] = 4.0
cfg["USDCAD"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 0.5

cfg["USDCAD"]["SM1"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["USDCAD"]["SM1"]["SL_ATR_MULT"] = 2.0
cfg["USDCAD"]["SM1"]["TP_ATR_MULT"] = 2.5
for k in ["SL_PIPS", "TP_PIPS", "TARGET_ATR_EQUIV"]:
    cfg["USDCAD"]["SM1"].pop(k, None)

# 2. EURUSD
cfg["EURUSD"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["EURUSD"]["M1_M3"]["SL_ATR_MULT"] = 1.5
cfg["EURUSD"]["M1_M3"]["TP_ATR_MULT"] = 2.5

cfg["EURUSD"]["SM1"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["EURUSD"]["SM1"]["SL_ATR_MULT"] = 1.2
cfg["EURUSD"]["SM1"]["SL_BUFFER_PIPS"] = 2.0
cfg["EURUSD"]["SM1"]["TP_ATR_MULT"] = 1.7

cfg["EURUSD"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["EURUSD"]["M15_SNIPER"]["SL_ATR_MULT"] = 2.5
cfg["EURUSD"]["M15_SNIPER"]["TP_ATR_MULT"] = 7.5
cfg["EURUSD"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 0.5
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["EURUSD"]["M15_SNIPER"].pop(k, None)

# 3. GBPUSD
cfg["GBPUSD"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["GBPUSD"]["M1_M3"]["SL_ATR_MULT"] = 1.85
cfg["GBPUSD"]["M1_M3"]["TP_ATR_MULT"] = 2.85

cfg["GBPUSD"]["SM1"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["GBPUSD"]["SM1"]["SL_ATR_MULT"] = 1.0
cfg["GBPUSD"]["SM1"]["SL_BUFFER_PIPS"] = 2.0
cfg["GBPUSD"]["SM1"]["TP_ATR_MULT"] = 3.0

cfg["GBPUSD"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["GBPUSD"]["M15_SNIPER"]["SL_ATR_MULT"] = 2.5
cfg["GBPUSD"]["M15_SNIPER"]["TP_ATR_MULT"] = 7.5
cfg["GBPUSD"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 0.5
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["GBPUSD"]["M15_SNIPER"].pop(k, None)

# 4. USDJPY
cfg["USDJPY"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["USDJPY"]["M1_M3"]["SL_ATR_MULT"] = 2.0
cfg["USDJPY"]["M1_M3"]["SL_BUFFER_PIPS"] = 1.5
cfg["USDJPY"]["M1_M3"]["TP_ATR_MULT"] = 2.8

cfg["USDJPY"]["SM1_SM3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["USDJPY"]["SM1_SM3"]["SL_ATR_MULT"] = 1.5
cfg["USDJPY"]["SM1_SM3"]["SL_BUFFER_PIPS"] = 4.5
cfg["USDJPY"]["SM1_SM3"]["TP_ATR_MULT"] = 2.0

cfg["USDJPY"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["USDJPY"]["M15_SNIPER"]["SL_ATR_MULT"] = 3.0
cfg["USDJPY"]["M15_SNIPER"]["TP_ATR_MULT"] = 10.0
cfg["USDJPY"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 0.5
for k in ["FIXED_SL_PIPS_MARKET", "FIXED_TP_PIPS_MARKET", "UNIFIED_SL_PIPS_LIMIT", "UNIFIED_TP_PIPS_LIMIT", "LIMIT_OFFSET_PIPS"]:
    cfg["USDJPY"]["M15_SNIPER"].pop(k, None)

# 5. GBPJPY
cfg["GBPJPY"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["GBPJPY"]["M1_M3"]["SL_ATR_MULT"] = 2.0
cfg["GBPJPY"]["M1_M3"]["TP_ATR_MULT"] = 4.0
for k in ["SL_PIPS", "TP_PIPS"]:
    cfg["GBPJPY"]["M1_M3"].pop(k, None)

cfg["GBPJPY"]["SM1"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["GBPJPY"]["SM1"]["SL_ATR_MULT"] = 1.7
cfg["GBPJPY"]["SM1"]["TP_ATR_MULT"] = 4.2
cfg["GBPJPY"]["SM1"]["LIMIT_ATR_MULT"] = 0.7
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["GBPJPY"]["SM1"].pop(k, None)

cfg["GBPJPY"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["GBPJPY"]["M15_SNIPER"]["SL_ATR_MULT"] = 1.7
cfg["GBPJPY"]["M15_SNIPER"]["TP_ATR_MULT"] = 5.0
cfg["GBPJPY"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 1.0
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["GBPJPY"]["M15_SNIPER"].pop(k, None)

# 6. AUDUSD
cfg["AUDUSD"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["AUDUSD"]["M1_M3"]["SL_ATR_MULT"] = 2.0
cfg["AUDUSD"]["M1_M3"]["TP_ATR_MULT"] = 2.5
cfg["AUDUSD"]["M1_M3"]["LIMIT_OFFSET_ATR"] = 0.5

cfg["AUDUSD"]["SM1"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["AUDUSD"]["SM1"]["SL_ATR_MULT"] = 2.0
cfg["AUDUSD"]["SM1"]["TP_ATR_MULT"] = 6.0
cfg["AUDUSD"]["SM1"]["LIMIT_ATR_MULT"] = 0.5
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["AUDUSD"]["SM1"].pop(k, None)

cfg["AUDUSD"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["AUDUSD"]["M15_SNIPER"]["SL_ATR_MULT"] = 2.5
cfg["AUDUSD"]["M15_SNIPER"]["TP_ATR_MULT"] = 7.5
cfg["AUDUSD"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 0.5
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["AUDUSD"]["M15_SNIPER"].pop(k, None)

# 7. XAUUSD
cfg["XAUUSD"]["M1_M3"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["XAUUSD"]["M1_M3"]["SL_ATR_MULT"] = 1.2
cfg["XAUUSD"]["M1_M3"]["TP_ATR_MULT"] = 2.5
cfg["XAUUSD"]["M1_M3"]["SL_BUFFER_PIPS"] = 50.0

cfg["XAUUSD"]["SM1"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["XAUUSD"]["SM1"]["SL_ATR_MULT"] = 1.2
cfg["XAUUSD"]["SM1"]["TP_ATR_MULT"] = 2.5
cfg["XAUUSD"]["SM1"]["SL_BUFFER_PIPS"] = 50.0

cfg["XAUUSD"]["M15_SNIPER"]["TARGET_MODE"] = "DYNAMIC_ATR"
cfg["XAUUSD"]["M15_SNIPER"]["SL_ATR_MULT"] = 1.5
cfg["XAUUSD"]["M15_SNIPER"]["TP_ATR_MULT"] = 3.75
cfg["XAUUSD"]["M15_SNIPER"]["LIMIT_ATR_MULT"] = 0.5
for k in ["SL_PIPS_MKT", "TP_PIPS_MKT", "SL_PIPS_LMT", "TP_PIPS_LMT", "LIMIT_OFFSET_PIPS"]:
    cfg["XAUUSD"]["M15_SNIPER"].pop(k, None)

# Save updated dual_config.json
with open(config_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=4)
print(f"[SUCCESS] Updated {config_path}")

# Sync SQLite forex_params.db
db_path = PROJECT_ROOT / "data" / "forex_params.db"
conn = sqlite3.connect(db_path)
c = conn.cursor()

# 1. Update system_config master json
c.execute("UPDATE system_config SET val = ? WHERE key = 'portfolio_config_json';", (json.dumps(cfg, indent=2),))
print(f"Updated system_config master JSON: {c.rowcount} row(s)")

# 2. Update pair_parameters for all pairs
active_pairs = ["USDCAD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "XAUUSD", "AUDUSD"]
now_str = datetime.now(timezone.utc).isoformat()

for p in active_pairs:
    p_json = json.dumps(cfg.get(p, {}), indent=2)
    c.execute("""
    UPDATE pair_parameters
    SET portfolio_config_json = ?,
        notes = ?,
        updated_at = ?
    WHERE symbol = ?;
    """, (p_json, f"Unified Dynamic ATR across all systems ({p})", now_str, p))
    print(f"Updated pair_parameters for {p}: {c.rowcount} row(s)")

conn.commit()
conn.close()
print("[SUCCESS] All pairs and strategies synced to Dynamic ATR in dual_config.json and SQLite database.")
