import sqlite3

conn = sqlite3.connect('data/forex_params.db')
c = conn.cursor()
c.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = c.fetchall()
print('Tables:', tables)
for t in tables:
    tname = t[0]
    c.execute(f"PRAGMA table_info({tname});")
    cols = c.fetchall()
    print(f"\nTable {tname}:")
    for col in cols:
        print(f"  {col[1]} ({col[2]})")
    c.execute(f"SELECT * FROM {tname} LIMIT 5;")
    rows = c.fetchall()
    print(f"  Sample rows ({len(rows)}):")
    for r in rows:
        print("   ", r)
conn.close()
