with open('15m_system/features/pairs/xauusd_features.py', 'r') as f:
    content = f.read()

patch = """
def add_xauusd_gate_regimes(daily_df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Calculates Regime/Gate features strictly on the daily timeframe.
    These features will be forward-filled onto the 15m timeline during the merge.
    \"\"\"
    # 1. Real Yield Trend
    if 'real_yield_10y' in daily_df.columns:
        daily_df['real_yield_chg20'] = daily_df['real_yield_10y'].diff(20)
        daily_df['real_yield_z252'] = (daily_df['real_yield_10y'] - daily_df['real_yield_10y'].rolling(252).mean()) / daily_df['real_yield_10y'].rolling(252).std().replace(0, 1e-8)
        
    # 2. Dollar Trend
    if 'dxy_close' in daily_df.columns:
        daily_df['dxy_ret20'] = np.log(daily_df['dxy_close'] / daily_df['dxy_close'].shift(20))
        
    # 3. Gold Volatility (GVZ)
    if 'gvz_close' in daily_df.columns:
        daily_df['gvz_z60'] = (daily_df['gvz_close'] - daily_df['gvz_close'].rolling(60).mean()) / daily_df['gvz_close'].rolling(60).std().replace(0, 1e-8)
        
    # 4. ETF Flow Momentum
    if 'gld_close' in daily_df.columns:
        daily_df['gld_ret5'] = np.log(daily_df['gld_close'] / daily_df['gld_close'].shift(5))
        
    return daily_df
"""

with open('15m_system/features/pairs/xauusd_features.py', 'w') as f:
    f.write(content + patch)
