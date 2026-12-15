import sqlite3
import json

conn = sqlite3.connect('data/forex_params.db')
c = conn.cursor()
c.execute("SELECT symbol, timeframe, notes, portfolio_config_json FROM pair_parameters WHERE symbol='USDCAD';")
rows = c.fetchall()
for r in rows:
    print('Symbol:', r[0], 'TF:', r[1])
    print('Notes:', r[2])
    if r[3]:
        cfg = json.loads(r[3])
        print('portfolio_config_json keys:', list(cfg.keys()))
        print('SM1 in cfg:', json.dumps(cfg.get('SM1'), indent=2))
        
c.execute("SELECT key, value FROM system_config WHERE key LIKE '%USDCAD%';")
sys_rows = c.fetchall()
print('system_config USDCAD keys:', sys_rows)
conn.close()
