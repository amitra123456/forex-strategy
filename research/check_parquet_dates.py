import pandas as pd
import glob

for f in glob.glob('data/processed/*.parquet'):
    try:
        df = pd.read_parquet(f, columns=['time'])
        df['time'] = pd.to_datetime(df['time'], utc=True)
        t0 = df['time'].iloc[0]
        t1 = df['time'].iloc[-1]
        print(f"{f}: {len(df)} rows ({t0} to {t1})")
    except Exception as e:
        print(f"{f}: error {e}")
