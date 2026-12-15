import os
import sys
import pandas as pd
import MetaTrader5 as mt5
from datetime import datetime

# Add root directory to python path if run directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trading.mt5_feed import initialize_mt5, shutdown_mt5

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15
}

SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY"]
DEFAULT_COUNT = 50000

def get_pip_multiplier(symbol: str) -> float:
    """Returns the pip multiplier for a given symbol."""
    return 100.0 if "JPY" in symbol else 10000.0

def pull_historical_data(symbol: str, tf_name: str, tf_value: int, count: int) -> pd.DataFrame:
    """Pulls historical data from MT5 and calculates pip-based features."""
    mt5.symbol_select(symbol, True)
    
    print(f"Fetching {count} bars for {symbol} on {tf_name}...")
    rates = mt5.copy_rates_from_pos(symbol, tf_value, 0, count)
    
    if rates is None or len(rates) == 0:
        print(f"Error fetching data for {symbol}: {mt5.last_error()}")
        return pd.DataFrame()
        
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    df = df[["time", "open", "high", "low", "close", "volume"]]
    
    # Feature Engineering for HMM
    pip_mult = get_pip_multiplier(symbol)
    
    # Calculate Pip Returns (close to close)
    df['pip_return'] = df['close'].diff() * pip_mult
    
    # Calculate Pip Volatility (high to low)
    df['pip_volatility'] = (df['high'] - df['low']) * pip_mult
    
    # Time features
    df['hour'] = df['time'].dt.hour
    df['day_of_week'] = df['time'].dt.dayofweek
    
    # Drop NAs
    df.dropna(inplace=True)
    
    return df

def main():
    if not initialize_mt5():
        return
        
    save_dir = os.path.join(os.path.dirname(__file__), "historical")
    os.makedirs(save_dir, exist_ok=True)
    
    for symbol in SYMBOLS:
        for tf_name, tf_value in TIMEFRAMES.items():
            df = pull_historical_data(symbol, tf_name, tf_value, DEFAULT_COUNT)
            
            if not df.empty:
                filename = os.path.join(save_dir, f"{symbol}_{tf_name}.parquet")
                df.to_parquet(filename, index=False)
                print(f"Saved {len(df)} rows to {filename}")
                
    shutdown_mt5()
    print("Historical data extraction complete.")

if __name__ == "__main__":
    main()
