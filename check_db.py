import sqlite3
import pandas as pd
conn = sqlite3.connect('data/forex_params.db')
df = pd.read_sql("SELECT * FROM pair_parameters WHERE symbol='GBPUSD'", conn)
if len(df) > 0:
    for col in df.columns:
        print(f'{col}: {df.iloc[0][col]}')
else:
    print("GBPUSD not found")
conn.close()
