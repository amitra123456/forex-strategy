"""
Build Unified Feature & Model Matrix for XAU/USD (Gold)
=========================================================
Unifies:
  1. Base M15 OHLCV + ATR + Structural indicators
  2. Multi-Timeframe Trend Probabilities (p_d1, p_h4, p_h1, p_m15)
  3. M1 Momentum Probabilities (p_m1_up, p_m1_dn)
  4. SM1 Swing Probabilities (p_sm1_up, p_sm1_dn)
  5. M3 Unified Macro Gate Probabilities (p_m3)
  6. Operational filter flags (sessions, wicks, VWAP discounts, blocks)
=========================================================
"""

import os
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / '15m_system'))

from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features
from features.gbpusd.swing_features import add_swing_capture_features
from features.pairs.xauusd_features import add_xauusd_alpha_features

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "xauusd_unified_features.parquet"

def build():
    print("Loading base M15 data...")
    df_raw = pd.read_parquet(PROJECT_ROOT / 'data' / 'historical' / 'XAUUSD_M15.parquet')
    df = df_raw.copy()
    df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume', 'time': 'Time'}, inplace=True)
    df.set_index('Time', inplace=True)

    print("Engineering structural, session, and alpha features...")
    df['atr_15'] = calculate_atr(df)
    df = add_time_and_session_features(df)
    df = add_structural_features(df)
    df = add_asian_range_features(df, session_col='session')

    df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
    df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
    df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
    df['volatility_ratio'] = df['atr_15'] / (df['atr_4h'] + 1e-6)

    if 'asian_high' in df.columns and 'asian_low' in df.columns:
        state = pd.Series(0, index=df.index)
        state[df['Close'] > df['asian_high']] = 1
        state[df['Close'] < df['asian_low']] = -1
        state[(df['High'] > df['asian_high']) & ~(df['Close'] > df['asian_high'])] = 2
        state[(df['Low'] < df['asian_low']) & ~(df['Close'] < df['asian_low'])] = -2
        if 'session' in df.columns: state[df['session'] == 'Asia'] = 0
        df['london_break_state'] = state
    if 'session' in df.columns:
        df['session_idx'] = df['session'].astype('category').cat.codes

    df = add_swing_capture_features(df)
    df = add_xauusd_alpha_features(df)

    print("Merging Real Yield macro data...")
    macro_path = PROJECT_ROOT / '15m_system' / 'data' / 'raw' / 'xauusd_macro_daily.csv'
    df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
    df_daily['real_yield_chg20'] = df_daily['real_yield_10y'].diff(20)
    ry_mean = df_daily['real_yield_10y'].rolling(252).mean()
    ry_std = df_daily['real_yield_10y'].rolling(252).std().replace(0, 1e-8)
    df_daily['real_yield_z252'] = (df_daily['real_yield_10y'] - ry_mean) / ry_std
    df_daily.index = pd.to_datetime(df_daily.index, utc=True)
    df_daily['macro_time'] = df_daily.index + pd.Timedelta(days=1)

    df_reset = df.reset_index().rename(columns={'Time': 'time'})
    df_reset['time'] = pd.to_datetime(df_reset['time'], utc=True)
    df_daily['macro_time'] = df_daily['macro_time'].astype(df_reset['time'].dtype)

    df_merged = pd.merge_asof(
        df_reset.sort_values('time'),
        df_daily[['macro_time', 'real_yield_chg20', 'real_yield_z252']].sort_values('macro_time'),
        left_on='time', right_on='macro_time', direction='backward'
    ).ffill().bfill()

    print("Predicting M1, SM1, and M3 models...")
    cfg = joblib.load(PROJECT_ROOT / 'trading' / 'models' / 'live' / 'XAUUSD_config.pkl')
    m1_m = joblib.load(PROJECT_ROOT / 'trading' / 'models' / 'live' / 'XAUUSD_M1.pkl')
    sm1_m = joblib.load(PROJECT_ROOT / 'trading' / 'models' / 'live' / 'XAUUSD_SM1.pkl')
    m3_m = joblib.load(PROJECT_ROOT / 'trading' / 'models' / 'live' / 'XAUUSD_M3.pkl')

    m1_probs = m1_m.predict(df_merged[cfg['m1_feats']])
    df_merged['p_m1_up'] = m1_probs[:, 2]
    df_merged['p_m1_dn'] = m1_probs[:, 0]

    sm1_probs = sm1_m.predict(df_merged[cfg['sm1_feats']])
    df_merged['p_sm1_up'] = sm1_probs[:, 2]
    df_merged['p_sm1_dn'] = sm1_probs[:, 0]

    m3_probs = m3_m.predict(df_merged[cfg['m3_feats']])
    df_merged['p_m3'] = np.atleast_1d(m3_probs).ravel()

    print("Merging MTF Sniper probabilities (p_d1, p_h4, p_h1, p_m15)...")
    mtf_df = pd.read_parquet(PROJECT_ROOT / 'data' / 'processed' / 'xauusd_mtf_features.parquet')
    mtf_cols = ['time', 'p_d1', 'p_h4', 'p_h1', 'p_m15']
    df_merged = pd.merge_asof(
        df_merged.sort_values('time'),
        mtf_df[mtf_cols].sort_values('time'),
        on='time',
        direction='backward'
    )

    # Standardize column naming: lowercase for OHLCV
    df_merged.rename(columns={
        'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'
    }, inplace=True)

    # Compute operational filter conditions
    is_inside = (df_merged['london_break_state'] == 0)
    session = df_merged['session']
    fvg_up = df_merged.get('fvg_up', 0)
    fvg_dn = df_merged.get('fvg_dn', 0)
    asian_z = df_merged.get('asian_range_z', 0)
    ema_200 = df_merged['dist_ema_200']
    rsi_14 = df_merged['rsi_14']
    vwap = df_merged['dist_daily_vwap']

    is_ny_chop = (session == 'NY_Overlap') & is_inside
    is_asia_chop = (session == 'Asia') & is_inside
    is_asian_comp = (asian_z < 0) & is_inside

    df_merged['blocked_long'] = is_ny_chop | is_asia_chop | is_asian_comp | (is_inside & (fvg_up != 1)) | (ema_200 > 3.0) | (rsi_14 > 70)
    df_merged['blocked_short'] = is_ny_chop | is_asia_chop | is_asian_comp | (is_inside & (fvg_dn != 1)) | (ema_200 < -3.0) | (rsi_14 < 30)

    df_merged['discount_long'] = (vwap < -0.30) & (rsi_14 < 48)
    df_merged['discount_short'] = (vwap > 0.30) & (rsi_14 > 52)

    print(f"Saving unified dataset to {OUTPUT_PATH}...")
    df_merged.to_parquet(OUTPUT_PATH)
    print(f"Done! Shape: {df_merged.shape}, Rows: {len(df_merged):,}")

if __name__ == '__main__':
    t0 = time.time()
    build()
    print(f"Completed in {time.time() - t0:.1f}s.")
