import pandas as pd
import numpy as np
import os

RAW_DATA = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_raw.csv'
FEATURES_OUTPUT = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_features.csv'

def atr(df, n=14):
    tr = pd.concat([df['h'] - df['l'],
                    (df['h'] - df['c'].shift()).abs(),
                    (df['l'] - df['c'].shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def build_alpha_core(df):
    f = pd.DataFrame(index=df.index)
    lc = np.log(df['c'])
    rv20 = lc.diff().rolling(20).std()
    
    # Momentum
    for n in (1, 5, 20, 60):
        f[f"ret_{n}d"] = lc.diff(n) / (rv20 * np.sqrt(n))
        
    f["tsmom_60_volscaled"] = lc.diff(60) / (lc.diff().rolling(60).std() * np.sqrt(60))
    
    for n in (50, 200):
        d = df['c'] / df['c'].rolling(n).mean() - 1
        f[f"dist_sma{n}"] = (d - d.rolling(252).mean()) / d.rolling(252).std()
        
    # Volatility
    a = atr(df) / df['c']
    f["atr14_pct"] = (a - a.rolling(252).mean()) / a.rolling(252).std()
    f["rv5_over_rv20"] = np.log(lc.diff().rolling(5).std() / rv20)
    
    # Broad Dollar
    if 'usd_broad' in df.columns:
        ub = np.log(df['usd_broad']).diff() # Already shifted by 1 in ingestion script
        f["usd_broad_ret_1d"] = ub
        f["usd_broad_ret_5d"] = ub.rolling(5).sum()
        r5 = lc.diff(5)
        # Handle NA in variance to avoid warnings
        cov = r5.rolling(252).cov(f["usd_broad_ret_5d"])
        var = f["usd_broad_ret_5d"].rolling(252).var()
        beta = cov / var
        f["eur_idio_5d"] = r5 - beta * f["usd_broad_ret_5d"]
        
    return f

def build_gate_core(df):
    g = pd.DataFrame(index=df.index)
    
    # Rate Differentials (Using US absolute levels for now until Bundesbank DE data is injected)
    if 'us_2y' in df.columns:
        g['us_2y_level'] = df['us_2y']
        g['us_2y_z252'] = (df['us_2y'] - df['us_2y'].rolling(252).mean()) / df['us_2y'].rolling(252).std()
        g['us_2y_chg20'] = df['us_2y'].diff(20)
        
    # Volatility Regime
    if 'vix' in df.columns:
        g['vix_log'] = np.log(df['vix'])
        
    # Risk Sentiment
    if 'hy_oas' in df.columns:
        g['hy_oas_level'] = df['hy_oas']
        g['hy_oas_chg20'] = df['hy_oas'].diff(20)
        
    # Euro-Specific proxy
    if 'brent' in df.columns:
        g['brent_ret20'] = np.log(df['brent']).diff(20)
        
    # 2026 Compression Regime Features
    r = np.log(df['c']).diff()
    rv_125 = r.rolling(125).std() * np.sqrt(252)
    g["rv_pctile_125"] = rv_125.rolling(2520, min_periods=500).rank(pct=True)
    
    rng = df['c'].rolling(20).max() / df['c'].rolling(20).min() - 1
    g["range_pctile_20"] = rng.rolling(2520, min_periods=500).rank(pct=True)
    g["vr5_125"] = (np.log(df['c']).diff(5).rolling(125).var() / (5 * r.rolling(125).var()))
    
    return g

def build_labels(df, h=5, k=0.25):
    # Alpha Labels (Dead-Zone)
    fwd = np.log(df['c'].shift(-h) / df['c'])
    a = atr(df)
    thr = k * (a / df['c']) * np.sqrt(h)
    
    y_alpha = pd.Series(0, index=df.index)
    y_alpha[fwd > thr] = 1
    y_alpha[fwd < -thr] = -1
    
    labels = pd.DataFrame(index=df.index)
    labels['ret_fwd_5d'] = fwd
    labels['alpha_label'] = y_alpha
    labels['atr14'] = a
    return labels

if __name__ == "__main__":
    print("Loading raw data...")
    df = pd.read_csv(RAW_DATA, index_col='time', parse_dates=True)
    
    print("Building Alpha features...")
    alpha_df = build_alpha_core(df)
    
    print("Building Gate features...")
    gate_df = build_gate_core(df)
    
    print("Building Labels...")
    labels_df = build_labels(df)
    
    print("Merging everything together...")
    master_df = df.copy()
    master_df = master_df.join(alpha_df).join(gate_df).join(labels_df)
    
    # Save Feature Matrix
    master_df.to_csv(FEATURES_OUTPUT)
    print(f"Feature Matrix successfully built and saved to: {FEATURES_OUTPUT}")
    print(master_df.tail())
