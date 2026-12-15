import sqlite3
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 1. DB
conn = sqlite3.connect(PROJECT_ROOT / "data" / "forex_params.db")
cursor = conn.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cursor.fetchall()
print("=== All DB tables in data/forex_params.db ===")
print(tables)
for t in tables:
    t_name = t[0]
    cursor.execute(f"SELECT * FROM {t_name} LIMIT 5")
    cols = [d[0] for d in cursor.description]
    rows = cursor.fetchall()
    print(f"\nTable: {t_name} (Columns: {cols})")
    for r in rows:
        print(dict(zip(cols, r)))

# 2. Config
with open(PROJECT_ROOT / "trading" / "dual_config.json") as f:
    cfg = json.load(f)

print("\n=== EURUSD in dual_config.json ===")
for k, v in cfg.items():
    if "EURUSD" in str(k) or (isinstance(v, dict) and "EURUSD" in str(v)):
        print(f"[{k}] -> {v}")
    elif isinstance(v, list) and "EURUSD" in v:
        print(f"[{k}] contains EURUSD")

# Check if there are other config files or tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
print("\n=== All DB tables ===")
print(cursor.fetchall())
