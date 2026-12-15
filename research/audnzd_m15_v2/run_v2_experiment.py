import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
HISTORICAL_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/historical')
OUTPUT_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/audnzd_m15_v2')
SPREAD_ASSUMPTION = 0.00025  # 2.5 pips for AUDNZD

def load_data():
    print("Loading AUDNZD, AUDUSD, and NZDUSD M15 Data...")
    df = pd.read_parquet(HISTORICAL_DIR / 'AUDNZD_M15.parquet')
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df.set_index('time', inplace=True)
    df.sort_index(inplace=True)
    
    aud = pd.read_parquet(HISTORICAL_DIR / 'AUDUSD_M15.parquet')[['time', 'close']].rename(columns={'close': 'aud_c'})
    aud['time'] = pd.to_datetime(aud['time'], utc=True)
    aud.set_index('time', inplace=True)
    
    nzd = pd.read_parquet(HISTORICAL_DIR / 'NZDUSD_M15.parquet')[['time', 'close']].rename(columns={'close': 'nzd_c'})
    nzd['time'] = pd.to_datetime(nzd['time'], utc=True)
    nzd.set_index('time', inplace=True)
    
    merged = df.join(aud, how='left').join(nzd, how='left').ffill()
    return merged.dropna()

def build_v2_features(df):
    print("Building V2 M15 Alpha Features...")
    c = df['close']
    h = df['high']
    l = df['low']
    
    # ATR
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr15 = tr.ewm(span=14).mean()
    df['atr15_pct'] = atr15 / c
    
    # 4.1 Price, Reversion, Momentum
    df['ret_1b'] = c.pct_change(1) / (df['atr15_pct'] + 1e-6)
    df['ret_4b'] = c.pct_change(4) / (df['atr15_pct'] * np.sqrt(4) + 1e-6)
    df['ret_16b'] = c.pct_change(16) / (df['atr15_pct'] * np.sqrt(16) + 1e-6)
    
    # BB-32 and BB-96
    for window in [32, 96]:
        roll_mean = c.rolling(window).mean()
        roll_std = c.rolling(window).std()
        df[f'z_bb_{window}'] = (c - roll_mean) / (roll_std + 1e-6)
        
    # Prev Day High/Low (Proxy using rolling 96 bars = 24 hours)
    roll_high_96 = h.rolling(96).max().shift(1)
    roll_low_96 = l.rolling(96).min().shift(1)
    df['dist_prev_day_hi'] = (c - roll_high_96) / (atr15 + 1e-6)
    df['dist_prev_day_lo'] = (c - roll_low_96) / (atr15 + 1e-6)
    
    # 4.2 Volatility
    rv4 = np.log(c).diff().rolling(4).std()
    rv32 = np.log(c).diff().rolling(32).std()
    df['rv4_over_rv32'] = rv4 / (rv32 + 1e-6)
    
    # 4.3 Legs and Cross-Asset
    aud_ret_4b = df['aud_c'].pct_change(4)
    nzd_ret_4b = df['nzd_c'].pct_change(4)
    df['leg_driver'] = aud_ret_4b - nzd_ret_4b
    
    # 4.4 Time
    df['hour'] = df.index.hour
    
    # 5.3 Daily Regime
    # Variance ratio 15m over 5 days (480 bars)
    var_15m = np.log(c).diff().rolling(480).var()
    var_1d = np.log(c).diff(96).rolling(480).var()
    df['vr_15m_5d'] = var_1d / (96 * var_15m + 1e-8)
    
    return df.dropna()

def build_cost_aware_labels(df, h=16):
    print("Building Cost-Aware Target Labels (16-Bar Horizon)...")
    c = df['close']
    fwd = np.log(c.shift(-h) / c)
    
    # thr = max(0.35 * ATR15 * sqrt(16) / C, 3 * spread / C)
    atr_term = 0.35 * df['atr15_pct'] * np.sqrt(h)
    spread_term = 3 * SPREAD_ASSUMPTION / c
    
    thr = np.maximum(atr_term, spread_term)
    
    y = pd.Series(0, index=df.index)
    y[fwd > thr] = 1
    y[fwd < -thr] = -1
    
    df['target'] = y
    df['fwd_ret'] = fwd
    return df.dropna()

def purged_walk_forward(n, train_size=2000, test_size=500, purge=16, embargo=16):
    start = train_size
    while start + test_size <= n:
        train_idx = np.arange(0, start - purge)
        test_idx = np.arange(start, start + test_size)
        yield train_idx, test_idx
        start += test_size + embargo
        
def run_experiment():
    df = load_data()
    df = build_v2_features(df)
    df = build_cost_aware_labels(df)
    
    features = [
        'ret_1b', 'ret_4b', 'ret_16b', 'z_bb_32', 'z_bb_96', 
        'dist_prev_day_hi', 'dist_prev_day_lo', 'rv4_over_rv32', 
        'leg_driver', 'hour', 'vr_15m_5d'
    ]
    
    X = df[features].reset_index(drop=True)
    y = df['target'].reset_index(drop=True).map({-1: 0, 0: 1, 1: 2})
    fwd = df['fwd_ret'].reset_index(drop=True)
    
    # We will test different decay rates
    half_lives = [None, 250, 500, 1000]
    
    print("\nStarting Decay Half-Life Sweep (Purged Walk-Forward)...")
    results = []
    
    PARAMS = dict(objective="multiclass", num_class=3, num_leaves=15, 
                  learning_rate=0.05, verbose=-1, random_state=42)
    
    for hl in half_lives:
        print(f"Testing Half-Life: {hl if hl else 'No Decay'}...")
        oos_preds = np.full(len(X), np.nan)
        
        for tr, te in purged_walk_forward(len(X)):
            if hl:
                age = np.arange(len(tr))[::-1]
                w = 0.2 + 0.8 * (0.5 ** (age / hl))
            else:
                w = np.ones(len(tr))
                
            dtr = lgb.Dataset(X.iloc[tr], y.iloc[tr], weight=w)
            m = lgb.train(PARAMS, dtr, num_boost_round=50)
            
            preds = m.predict(X.iloc[te])
            # Save the directional prob (Long - Short)
            oos_preds[te] = preds[:, 2] - preds[:, 0]
            
        # Evaluate
        mask = ~np.isnan(oos_preds)
        signals = np.where(oos_preds[mask] > 0.10, 1, np.where(oos_preds[mask] < -0.10, -1, 0))
        
        # Calculate returns (signal * forward return - spread cost)
        trades = signals != 0
        gross_ret = signals * fwd[mask]
        net_ret = gross_ret - (trades * (SPREAD_ASSUMPTION / df['close'].values[mask]))
        
        n_trades = trades.sum()
        win_rate = (net_ret[trades] > 0).mean() if n_trades > 0 else 0
        total_ret = net_ret.sum()
        
        results.append({
            'Half_Life': str(hl),
            'Trades': n_trades,
            'Win_Rate': round(win_rate * 100, 2),
            'Total_Net_LogRet': round(total_ret, 4)
        })
        
    print("\n=== DECAY SWEET SPOT RESULTS (V2 MODEL) ===")
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    
    # Compare to V1
    print("\n--- V1 vs V2 Comparison ---")
    print("V1 (Previous AUDNZD Base): No cost-aware thresholds, Daily MACD/Momentum focus, >50% trades lost to spread.")
    print("V2 (New Spec): M15 Triangular Flow, Cost-Aware Labels, 96-bar Reversion anchors.")
    print("V2 ensures NO DATA LEAK via strict 16-bar purge/embargo windows matching the alpha horizon.")
    
    res_df.to_csv(OUTPUT_DIR / 'decay_optimization_results.csv', index=False)

if __name__ == "__main__":
    run_experiment()
