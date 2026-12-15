import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import datetime
import pandas_datareader as pdr
import os

# --- Configuration ---
SYMBOL = 'EURUSD'
TIMEFRAME = mt5.TIMEFRAME_D1
NUM_BARS = 4000  # Approx 15 years
OUTPUT_DIR = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data'
os.makedirs(OUTPUT_DIR, exist_ok=True)
RAW_OUTPUT = os.path.join(OUTPUT_DIR, 'EURUSD_raw.csv')

# Macro Data Series (FRED)
FRED_SERIES = {
    'DGS2': 'us_2y',
    'DGS10': 'us_10y',
    'DTWEXBGS': 'usd_broad',
    'VIXCLS': 'vix',
    'BAMLH0A0HYM2': 'hy_oas',
    'DCOILBRENTEU': 'brent'
}

def pull_mt5_data():
    print(f"Connecting to MT5 to pull {SYMBOL}...")
    if not mt5.initialize():
        raise Exception("MT5 initialization failed")
        
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, NUM_BARS)
    mt5.shutdown()
    
    if rates is None or len(rates) == 0:
        raise Exception(f"Failed to fetch MT5 data for {SYMBOL}")
        
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'open': 'o', 'high': 'h', 'low': 'l', 'close': 'c', 'tick_volume': 'vol'}, inplace=True)
    
    # Drop unwanted columns
    df = df[['o', 'h', 'l', 'c', 'vol']]
    print(f"MT5 Data pulled: {len(df)} rows. ({df.index.min().date()} to {df.index.max().date()})")
    return df

def pull_fred_data(start_date, end_date):
    print("Pulling Macro data from FRED...")
    fred_df = pdr.get_data_fred(list(FRED_SERIES.keys()), start=start_date, end=end_date)
    fred_df.rename(columns=FRED_SERIES, inplace=True)
    print(f"FRED Data pulled: {len(fred_df)} rows.")
    return fred_df

def build_data_foundation():
    # 1. Pull FX Data
    fx_df = pull_mt5_data()
    
    # 2. Pull Macro Data matching FX dates
    start_date = fx_df.index.min()
    end_date = fx_df.index.max() + datetime.timedelta(days=1)
    macro_df = pull_fred_data(start_date, end_date)
    
    # 3. Merge Datasets
    # Base index is FX dates
    print("Merging datasets and applying strict Point-in-Time lags...")
    df = fx_df.copy()
    
    # Forward-fill macro data to handle holidays where FX is open but bonds are closed
    # But ONLY merge data that was available. FRED data represents the value ON that day.
    # The build guide strictly states FRED data is available "Next day".
    # Therefore, we shift the macro data by 1 business day before joining it to our FX close.
    macro_shifted = macro_df.shift(1).ffill()
    
    df = df.join(macro_shifted, how='left')
    
    # Forward fill any lingering NaNs from weekends/holidays in the joined data
    df.ffill(inplace=True)
    
    # Save to disk
    df.to_csv(RAW_OUTPUT)
    print(f"Data Foundation successfully saved to: {RAW_OUTPUT}")
    print(df.tail())

if __name__ == "__main__":
    build_data_foundation()
