import pandas as pd
from datetime import datetime, timedelta

def main():
    print("Generating XAUUSD Macro Data Template...")
    
    # Create a date range for the last 30 days as an example
    end_date = datetime.today()
    start_date = end_date - timedelta(days=30)
    dates = pd.date_range(start=start_date, end=end_date, freq='B') # Business days
    
    df = pd.DataFrame(index=dates)
    df.index.name = 'Date'
    
    # Add the required columns for the M3 Gate based on institutional research
    columns = [
        'real_yield_10y',               # 10-Year TIPS Yield (e.g. FRED DFII10)
        'dxy_close',                    # US Dollar Index Daily Close
        'managed_money_net_long',       # CFTC COMEX Gold Managed Money Net Long contracts
        'gld_etf_holdings_tonnes',      # SPDR Gold Trust (GLD) Holdings in Tonnes
        'gvz_close',                    # CBOE Gold Volatility Index Close
        'geopol_headline_score'         # (Optional) Daily LLM-scored severity (-10 to +10)
    ]
    
    for col in columns:
        df[col] = '' # Empty strings so user can fill them
        
    template_path = '15m_system/data/raw/xauusd_macro_template.csv'
    df.to_csv(template_path)
    
    print(f"Template successfully generated at: {template_path}")
    print("\nINSTRUCTIONS FOR USER:")
    print("1. Open xauusd_macro_template.csv in Excel/Numbers.")
    print("2. Download the historical daily data from your broker, FRED, or Bloomberg.")
    print("3. Fill in the columns. (It is okay if CFTC data is only weekly; just forward-fill it).")
    print("4. Rename the file to 'xauusd_macro_daily.csv' when complete.")

if __name__ == '__main__':
    main()
