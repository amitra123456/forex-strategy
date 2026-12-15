"""
Master Zero-Leakage XAU/USD Retraining Pipeline (2026 OOS Validation)
====================================================================
Airtight Temporal Split:
- In-Sample (Train) Cutoff: December 24, 2025 23:59:59 UTC
- Purge Embargo Buffer:    December 25, 2025 00:00:00 to December 31, 2025 23:59:59 UTC (7 Days)
- Out-of-Sample (Holdout):  January 01, 2026 00:00:00 UTC to Present (October 2026)

Models Retrained and Saved:
1. trading/models/live/XAUUSD_M1.pkl
2. trading/models/live/XAUUSD_SM1.pkl
3. trading/models/live/XAUUSD_M3.pkl
4. trading/models/live/XAUUSD_config.pkl
"""

import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from pathlib import Path
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from features.gbpusd.swing_features import add_swing_capture_features
from features.common.price_volatility import calculate_atr
from features.common.targets import calculate_alpha_targets, calculate_triple_barrier_gate_targets
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features
from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes
from data.ingestion import merge_daily_to_15m

PURGE_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

def add_new_features(df):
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
    df['volatility_ratio'] = df['atr_15'] / (df['atr_4h'] + 1e-9)
    
    if 'asian_high' in df.columns and 'asian_low' in df.columns:
        state = pd.Series(0, index=df.index)
        closed_above = df['Close'] > df['asian_high']
        closed_below = df['Close'] < df['asian_low']
        broke_above = df['High'] > df['asian_high']
        broke_below = df['Low'] < df['asian_low']
        state[closed_above] = 1
        state[closed_below] = -1
        state[broke_above & ~closed_above] = 2
        state[broke_below & ~closed_below] = -2
        if 'session' in df.columns:
            state[df['session'] == 'Asia'] = 0
        df['london_break_state'] = state
        
    if 'session' in df.columns:
        df['session_idx'] = df['session'].astype('category').cat.codes
        
    return df

def retrain_xauusd_zero_leakage():
    print("=" * 85)
    print("🚀 ZERO-LEAKAGE XAU/USD RETRAINING (STRICT PRE-2026 IN-SAMPLE)")
    print(f"   In-Sample Training End:  {PURGE_CUTOFF}")
    print(f"   Purge Embargo Buffer:    Dec 25 - Dec 31, 2025 (7-Day Physical Air Gap)")
    print(f"   Out-of-Sample Holdout:   {OOS_START} to Present (100% Blind Validation)")
    print("=" * 85)

    data_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "xauusd_15m_4yr.csv"
    df = pd.read_csv(data_path, index_col='Time', parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    
    df['atr_15'] = calculate_atr(df)
    df['sim_spread'] = df['spread'] * 0.01
    df = calculate_alpha_targets(df, horizon=16, spread_col='sim_spread')
    df['dynamic_tp_mult'] = 2.5
    df = calculate_triple_barrier_gate_targets(df, tp_mult='dynamic_tp_mult', sl_mult=1.2, horizon=24)
    
    df = add_time_and_session_features(df)
    df = add_structural_features(df)
    df = add_asian_range_features(df, session_col='session')
    df = add_new_features(df)
    df = add_swing_capture_features(df)
    df = add_xauusd_alpha_features(df)
    
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "xauusd_macro_daily.csv"
    try:
        df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
        df_daily.index = pd.to_datetime(df_daily.index, utc=True)
        df_daily = add_xauusd_gate_regimes(df_daily)
        df = merge_daily_to_15m(df, df_daily)
    except Exception as e:
        print(f"Warning: Macro data merge failed: {e}")
    
    m1_feats = [
        'dist_ema_20', 'dist_ema_50', 'dist_ema_200', 'rsi_14', 'volatility_ratio',
        'london_break_state', 'session_idx', 'fvg_up', 'fvg_dn', 'asian_range_z',
        'overnight_ret', 'session_ret_asia', 'session_ret_london',
        'mins_to_lbma_am', 'mins_to_lbma_pm', 'dd_from_ath'
    ]
    
    sm1_feats = [
        'sweep_high_reject', 'sweep_low_reject', 'upper_wick_ratio', 'lower_wick_ratio',
        'mtf_momentum_1h', 'mtf_momentum_4h', 'cvd_ratio', 'dist_daily_vwap', 
        'bb_width', 'bb_width_z', 'is_compressed',
        'overnight_ret', 'session_ret_asia', 'session_ret_london',
        'mins_to_lbma_am', 'mins_to_lbma_pm', 'dd_from_ath'
    ]
    
    m3_feats = m1_feats.copy()
    macro_cols = ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']
    for col in macro_cols:
        if col in df.columns:
            m3_feats.append(col)
    
    df_clean = df.dropna(subset=['target_class', 'gate_label_long']).copy()

    # Temporal Masks (Zero Leakage)
    is_mask = (df_clean.index <= (PURGE_CUTOFF - pd.Timedelta(hours=6)))
    oos_mask = (df_clean.index >= OOS_START)

    print(f"Dataset Split: {is_mask.sum():,} In-Sample (<= 2025), {oos_mask.sum():,} 2026 Out-of-Sample")

    X_m1_tr = df_clean.loc[is_mask, m1_feats]
    X_sm1_tr = df_clean.loc[is_mask, sm1_feats]
    X_m3_tr = df_clean.loc[is_mask, m3_feats]
    y_alpha_tr = df_clean.loc[is_mask, 'target_class'] + 1
    y_gate_tr = (df_clean.loc[is_mask, 'gate_label_long'] == 1).astype(int)

    X_m1_te = df_clean.loc[oos_mask, m1_feats]
    X_sm1_te = df_clean.loc[oos_mask, sm1_feats]
    X_m3_te = df_clean.loc[oos_mask, m3_feats]
    y_alpha_te = df_clean.loc[oos_mask, 'target_class'] + 1
    y_gate_te = (df_clean.loc[oos_mask, 'gate_label_long'] == 1).astype(int)

    alpha_params = {'objective': 'multiclass', 'num_class': 3, 'learning_rate': 0.05, 'max_depth': 4, 'num_leaves': 15, 'verbose': -1, 'random_state': 42}
    sm1_params = {'objective': 'multiclass', 'num_class': 3, 'learning_rate': 0.05, 'max_depth': 6, 'num_leaves': 15, 'verbose': -1, 'random_state': 42}
    gate_params = {'objective': 'binary', 'learning_rate': 0.05, 'max_depth': 4, 'num_leaves': 15, 'verbose': -1, 'random_state': 42}

    print("\nTraining Clean In-Sample Models...")
    final_m1 = lgb.train(alpha_params, lgb.Dataset(X_m1_tr, y_alpha_tr), num_boost_round=100)
    final_sm1 = lgb.train(sm1_params, lgb.Dataset(X_sm1_tr, y_alpha_tr), num_boost_round=100)
    final_m3 = lgb.train(gate_params, lgb.Dataset(X_m3_tr, y_gate_tr), num_boost_round=100)

    # 2026 OOS Validation
    p_m1_te = final_m1.predict(X_m1_te)
    p_sm1_te = final_sm1.predict(X_sm1_te)
    p_m3_te = final_m3.predict(X_m3_te)

    acc_m1_oos = accuracy_score(y_alpha_te, np.argmax(p_m1_te, axis=1))
    acc_sm1_oos = accuracy_score(y_alpha_te, np.argmax(p_sm1_te, axis=1))
    auc_m3_oos = roc_auc_score(y_gate_te, p_m3_te)

    print(f"  • XAUUSD M1 Alpha  -> In-Sample Fitted ({len(X_m1_tr):,} bars) | 2026 OOS Accuracy: {acc_m1_oos*100:.2f}%")
    print(f"  • XAUUSD SM1 Swing -> In-Sample Fitted ({len(X_sm1_tr):,} bars) | 2026 OOS Accuracy: {acc_sm1_oos*100:.2f}%")
    print(f"  • XAUUSD M3 Gate   -> In-Sample Fitted ({len(X_m3_tr):,} bars) | 2026 OOS AUC: {auc_m3_oos:.4f}")

    out_dir = PROJECT_ROOT / 'trading' / 'models' / 'live'
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_m1, out_dir / 'XAUUSD_M1.pkl')
    joblib.dump(final_sm1, out_dir / 'XAUUSD_SM1.pkl')
    joblib.dump(final_m3, out_dir / 'XAUUSD_M3.pkl')
    joblib.dump({
        'm1_feats': m1_feats,
        'sm1_feats': sm1_feats,
        'm3_feats': m3_feats,
        'split_cutoff': str(PURGE_CUTOFF),
        'oos_start': str(OOS_START),
        'trained_bars': int(is_mask.sum())
    }, out_dir / 'XAUUSD_config.pkl')
    print("✅ Saved clean OOS XAUUSD models to trading/models/live/")

    print("\n🎉 XAU/USD ZERO-LEAKAGE RETRAINING FULLY COMPLETE!")

if __name__ == "__main__":
    retrain_xauusd_zero_leakage()
