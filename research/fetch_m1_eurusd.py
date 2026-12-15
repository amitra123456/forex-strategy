import MetaTrader5 as mt5
import pandas as pd

if not mt5.initialize():
    print("MT5 init failed")
    quit()

print("Fetching M1 data (last 200,000 candles)...")
rates = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M1, 0, 200000)
if rates is not None and len(rates) > 0:
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.to_parquet("data/EURUSD_M1.parquet")
    print(f"Saved {len(df)} M1 rows to data/EURUSD_M1.parquet")
else:
    print("Failed to fetch rates")

mt5.shutdown()
