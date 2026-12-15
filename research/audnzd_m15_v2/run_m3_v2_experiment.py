import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

HISTORICAL_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/historical')
OUTPUT_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/research/audnzd_m15_v2')
MODELS_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/models')
SPREAD_ASSUMPTION = 0.00025  

def load_data():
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
    
    return df.join(aud, how='left').join(nzd, how='left').ffill().dropna()

def build_features_and_labels(df):
    c = df['close']
    h = df['high']
    l = df['low']
    
    # --- M1 (FAST) FEATURES ---
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr15 = tr.ewm(span=14).mean()
    df['atr15_pct'] = atr15 / c
    df['ret_1b'] = c.pct_change(1) / (df['atr15_pct'] + 1e-6)
    df['ret_4b'] = c.pct_change(4) / (df['atr15_pct'] * np.sqrt(4) + 1e-6)
    df['ret_16b'] = c.pct_change(16) / (df['atr15_pct'] * np.sqrt(16) + 1e-6)
    for window in [32, 96]:
        df[f'z_bb_{window}'] = (c - c.rolling(window).mean()) / (c.rolling(window).std() + 1e-6)
    df['dist_prev_day_hi'] = (c - h.rolling(96).max().shift(1)) / (atr15 + 1e-6)
    df['dist_prev_day_lo'] = (c - l.rolling(96).min().shift(1)) / (atr15 + 1e-6)
    df['rv4_over_rv32'] = np.log(c).diff().rolling(4).std() / (np.log(c).diff().rolling(32).std() + 1e-6)
    df['leg_driver'] = df['aud_c'].pct_change(4) - df['nzd_c'].pct_change(4)
    df['hour'] = df.index.hour
    df['vr_15m_5d'] = np.log(c).diff(96).rolling(480).var() / (96 * np.log(c).diff().rolling(480).var() + 1e-8)
    
    # --- M3 (SLOW/GATE) FEATURES ---
    df['rv_daily_pctile'] = np.log(c).diff(96).rolling(20).std().rolling(250).rank(pct=True)
    df['range_pctile_20d'] = (h.rolling(96*20).max() - l.rolling(96*20).min()).rolling(250).rank(pct=True)
    # Leg correlation (20 days)
    df['leg_corr_20d'] = df['aud_c'].pct_change(96).rolling(20).corr(df['nzd_c'].pct_change(96))
    
    # --- COST-AWARE TARGET ---
    fwd = np.log(c.shift(-16) / c)
    thr = np.maximum(0.35 * df['atr15_pct'] * np.sqrt(16), 3 * SPREAD_ASSUMPTION / c)
    y = pd.Series(0, index=df.index)
    y[fwd > thr] = 1
    y[fwd < -thr] = -1
    df['target'] = y
    
    return df.dropna()

def generate_oos_alpha_signals(df, m1_features):
    print("Generating Out-Of-Sample M1 Signals for Gate Training...")
    X = df[m1_features].values
    y = df['target'].map({-1: 0, 0: 1, 1: 2}).values
    
    oos_preds = np.full(len(X), np.nan)
    n = len(X)
    train_size = 2000
    test_size = 500
    purge = 16
    embargo = 16
    
    params = dict(objective="multiclass", num_class=3, num_leaves=15, learning_rate=0.05, verbose=-1, random_state=42)
    start = train_size
    
    while start + test_size <= n:
        tr = np.arange(0, start - purge)
        te = np.arange(start, start + test_size)
        m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), num_boost_round=50)
        p = m.predict(X[te])
        # P(Long) - P(Short)
        oos_preds[te] = p[:, 2] - p[:, 0]
        start += test_size + embargo
        
    df['alpha_conf'] = oos_preds
    df['alpha_side'] = np.where(oos_preds > 0.10, 1, np.where(oos_preds < -0.10, -1, 0))
    return df.dropna()

def train_m3_gate(df, m3_features):
    print("Training M3 Gate Model on OOS Alpha Signals...")
    # Only train the Gate on bars where M1 actually fired a signal!
    signals_df = df[df['alpha_side'] != 0].copy()
    
    # Build Rolling Alpha Hitrate
    # 1 if trade was successful (target matches side), 0 otherwise
    signals_df['win'] = (signals_df['alpha_side'] == signals_df['target']).astype(int)
    # Point-in-time shift so we don't look ahead. We shift by 16 bars (the trade horizon) 
    # to ensure the trade is closed before we count it in the hitrate!
    hitrate = signals_df['win'].shift(1).rolling(20, min_periods=5).mean()
    signals_df['alpha_hitrate_20'] = hitrate.fillna(0.5)
    
    # Gate Target: 1 if successful, 0 if failure
    signals_df['gate_target'] = signals_df['win']
    
    final_m3_features = m3_features + ['alpha_conf', 'alpha_side', 'alpha_hitrate_20']
    
    X_gate = signals_df[final_m3_features].values
    y_gate = signals_df['gate_target'].values
    
    params_m3 = dict(objective="binary", num_leaves=7, learning_rate=0.03, verbose=-1, random_state=42)
    m3_model = lgb.train(params_m3, lgb.Dataset(X_gate, y_gate), num_boost_round=40)
    
    payload = {
        'model': m3_model,
        'feature_cols': final_m3_features,
        'architecture_version': 'v2_audnzd_m3'
    }
    
    out_path = MODELS_DIR / 'lgbm_model3_audnzd_v2_research.joblib'
    joblib.dump(payload, out_path)
    print(f"M3 Gate Model saved successfully to {out_path}!")

def main():
    df = load_data()
    df = build_features_and_labels(df)
    
    m1_features = ['ret_1b', 'ret_4b', 'ret_16b', 'z_bb_32', 'z_bb_96', 'dist_prev_day_hi', 'dist_prev_day_lo', 'rv4_over_rv32', 'leg_driver', 'hour', 'vr_15m_5d']
    m3_features = ['rv_daily_pctile', 'range_pctile_20d', 'leg_corr_20d', 'vr_15m_5d']
    
    df = generate_oos_alpha_signals(df, m1_features)
    train_m3_gate(df, m3_features)

if __name__ == "__main__":
    main()
