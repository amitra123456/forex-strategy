import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

with open(PROJECT_ROOT / "trading" / "dual_config.json", "r", encoding="utf-8") as f:
    full_cfg = json.load(f)

usdcad_cfg = full_cfg.get("USDCAD", {})

db_path = PROJECT_ROOT / "data" / "forex_params.db"
conn = sqlite3.connect(db_path)
c = conn.cursor()

# 1. Update system_config (stores the master dual_config.json)
c.execute("""
UPDATE system_config 
SET val = ?
WHERE key = 'portfolio_config_json';
""", (json.dumps(full_cfg, indent=2),))
print(f"Updated system_config: {c.rowcount} row(s)")

# 2. Update pair_parameters for USDCAD
c.execute("""
UPDATE pair_parameters
SET portfolio_config_json = ?,
    notes = ?,
    updated_at = ?
WHERE symbol = 'USDCAD';
""", (
    json.dumps(usdcad_cfg, indent=2),
    "Champion 90d decay window M1/M3 + Sniper + SM1 Swing (Idea 1 H4 Tide + M15 Turn, 2-bar delay, SL 14p, TP 17.5p [2.5 ATR])",
    datetime.now(timezone.utc).isoformat()
))
print(f"Updated pair_parameters: {c.rowcount} row(s)")

conn.commit()

# Verify
c.execute("SELECT portfolio_config_json FROM pair_parameters WHERE symbol = 'USDCAD';")
stored = json.loads(c.fetchone()[0])
print("\nVerified stored SM1 config in pair_parameters:")
print(json.dumps(stored.get("SM1"), indent=2))

conn.close()
print("\n[SUCCESS] Database sync completed successfully.")
