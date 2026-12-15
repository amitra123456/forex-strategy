import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

HISTORICAL_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/historical')
MODELS_DIR = Path('C:/Users/amitr/OneDrive/Documents/ANT_FOREX/models')
SPREAD_ASSUMPTION = 0.00025  # 2.5 pips base spread for AUDNZD

def load_and_build_features():
    print("Loading Data and Building V2 Features...")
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

    df = df.join(aud, how='left').join(nzd, how='left').ffill().dropna()

    c = df['close']
    h = df['high']
    l = df['low']

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr15 = tr.ewm(span=14).mean()
    df['atr15_pct'] = atr15 / c

    # M1 Features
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

    # M3 Features
    df['rv_daily_pctile'] = np.log(c).diff(96).rolling(20).std().rolling(250).rank(pct=True)
    df['range_pctile_20d'] = (h.rolling(96*20).max() - l.rolling(96*20).min()).rolling(250).rank(pct=True)
    df['leg_corr_20d'] = df['aud_c'].pct_change(96).rolling(20).corr(df['nzd_c'].pct_change(96))

    df['fwd_ret'] = np.log(c.shift(-16) / c)
    return df.dropna()

def train_and_evaluate_multiplier(df, spread_mult):
    print(f"\n{'='*50}")
    print(f"=== TRAINING V2 PIPELINE FOR {spread_mult}x SPREAD ===")
    print(f"{'='*50}")

    # 1. GENERATE TARGETS
    thr = np.maximum(0.35 * df['atr15_pct'] * np.sqrt(16), spread_mult * SPREAD_ASSUMPTION / df['close'])
    y = pd.Series(0, index=df.index)
    y[df['fwd_ret'] > thr] = 1
    y[df['fwd_ret'] < -thr] = -1
    df['target'] = y

    print(f"Tradeable Signal Density: {(df['target'] != 0).mean() * 100:.2f}%")

    m1_features = ['ret_1b', 'ret_4b', 'ret_16b', 'z_bb_32', 'z_bb_96', 'dist_prev_day_hi', 'dist_prev_day_lo', 'rv4_over_rv32', 'leg_driver', 'hour', 'vr_15m_5d']
    m3_features = ['rv_daily_pctile', 'range_pctile_20d', 'leg_corr_20d', 'vr_15m_5d']

    X_m1 = df[m1_features].values
    y_m1 = df['target'].map({-1: 0, 0: 1, 1: 2}).values

    # 2. TRAIN FULL M1 MODEL
    params_m1 = dict(objective='multiclass', num_class=3, num_leaves=15, learning_rate=0.05, verbose=-1, random_state=42)
    m1_model = lgb.train(params_m1, lgb.Dataset(X_m1, y_m1), num_boost_round=50)

    payload_m1 = {
        'model': m1_model,
        'feature_cols': m1_features,
        'architecture_version': 'v2_audnzd'
    }
    joblib.dump(payload_m1, MODELS_DIR / f'lgbm_m1_audnzd_v2_research_spread{spread_mult}x.joblib')

    # 3. GENERATE OOS M1 SIGNALS (Purged Walk-Forward)
    print("Generating OOS M1 Signals...")
    oos_preds = np.full(len(X_m1), np.nan)
    n = len(X_m1)
    train_size = 2000
    test_size = 500
    purge = 16
    embargo = 16
    start = train_size
    
    while start + test_size <= n:
        tr = np.arange(0, start - purge)
        te = np.arange(start, start + test_size)
        m = lgb.train(params_m1, lgb.Dataset(X_m1[tr], y_m1[tr]), num_boost_round=50)
        p = m.predict(X_m1[te])
        oos_preds[te] = p[:, 2] - p[:, 0]
        start += test_size + embargo

    df['alpha_conf'] = oos_preds
    df['alpha_side'] = np.where(oos_preds > 0.05, 1, np.where(oos_preds < -0.05, -1, 0))

    # 4. TRAIN M3 GATE MODEL
    print("Training M3 Gate Model...")
    signals_df = df[df['alpha_side'] != 0].copy()
    signals_df['win'] = (signals_df['alpha_side'] == signals_df['target']).astype(int)
    signals_df['alpha_hitrate_20'] = signals_df['win'].shift(1).rolling(20, min_periods=5).mean().fillna(0.5)
    
    # Use raw score for M3 input
    final_m3_features = m3_features + ['alpha_conf', 'alpha_side', 'alpha_hitrate_20']
    X_gate = signals_df[final_m3_features].values
    y_gate = signals_df['win'].values

    params_m3 = dict(objective='binary', num_leaves=7, learning_rate=0.03, verbose=-1, random_state=42)
    m3_model = lgb.train(params_m3, lgb.Dataset(X_gate, y_gate), num_boost_round=40)

    payload_m3 = {
        'model': m3_model,
        'feature_cols': final_m3_features,
        'architecture_version': 'v2_audnzd_m3'
    }
    joblib.dump(payload_m3, MODELS_DIR / f'lgbm_model3_audnzd_v2_research_spread{spread_mult}x.joblib')
    print(f"Saved M1 & M3 artifacts for {spread_mult}x Spread.")

def main():
    df = load_and_build_features()
    for mult in [1.0, 1.5, 2.0, 2.5, 3.0]:
        train_and_evaluate_multiplier(df.copy(), spread_mult=mult)

if __name__ == '__main__':
    main()
