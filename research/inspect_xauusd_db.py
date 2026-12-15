import sys
import sqlite3
import json

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

conn = sqlite3.connect('data/forex_params.db')
c = conn.cursor()
c.execute("SELECT * FROM pair_parameters WHERE symbol='XAUUSD'")
row = c.fetchone()
desc = [d[0] for d in c.description]
print("pair_parameters for XAUUSD:")
for k, v in zip(desc, row):
    if k == 'portfolio_config_json' and v:
        print(f"  {k}: {repr(v)[:100]}...")
    else:
        print(f"  {k}: {repr(v)}")

c.execute("SELECT key, length(val) FROM system_config")
print("\nsystem_config rows:", c.fetchall())

c.execute("SELECT * FROM optimization_history WHERE symbol='XAUUSD' ORDER BY id DESC LIMIT 2")
print("\noptimization_history for XAUUSD:")
for r in c.fetchall():
    print(" ", r)

conn.close()
