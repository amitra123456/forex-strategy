import os
import pandas as pd
import yfinance as yf
import pandas_datareader.data as web
from datetime import datetime, timedelta

def main():
    print("Downloading XAUUSD Macro Data...")
    
    end = datetime.today()
    start = end - timedelta(days=1600) # Slightly more than 4 years to ensure buffer for rolling metrics
    
    # Download YFinance Data
    print("Fetching DXY...")
    dxy = yf.download('DX-Y.NYB', start=start, end=end)['Close']
    dxy.name = 'dxy_close'
    
    print("Fetching GLD...")
    gld = yf.download('GLD', start=start, end=end)['Close']
    gld.name = 'gld_close'
    
    print("Fetching GVZ (Gold VIX)...")
    gvz = yf.download('^GVZ', start=start, end=end)['Close']
    gvz.name = 'gvz_close'
    
    # Download FRED Data
    print("Fetching 10-Year Real Yields (FRED DFII10)...")
    try:
        tips = web.DataReader('DFII10', 'fred', start, end)
        tips = tips['DFII10']
        tips.name = 'real_yield_10y'
    except:
        print("Warning: Could not fetch FRED DFII10. Creating empty series.")
        tips = pd.Series(index=dxy.index, name='real_yield_10y', dtype=float)
        
    # Merge all daily series
    print("Merging Data...")
    df_macro = pd.concat([dxy, gld, gvz, tips], axis=1)
    
    # Forward fill missing business days (holidays)
    df_macro = df_macro.ffill()
    
    # Drop rows that are still completely NaN at the start
    df_macro = df_macro.dropna()
    
    # Set index name
    df_macro.index.name = 'Date'
    
    out_path = '15m_system/data/raw/xauusd_macro_daily.csv'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_macro.to_csv(out_path)
    
    print(f"Successfully downloaded {len(df_macro)} days of Macro data!")
    print(df_macro.tail())

if __name__ == "__main__":
    main()
