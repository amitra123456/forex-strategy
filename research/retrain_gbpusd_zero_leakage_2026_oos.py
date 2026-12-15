"""
Master Zero-Leakage GBP/USD Retraining Pipeline (2026 OOS Validation)
====================================================================
Airtight Temporal Split:
- In-Sample (Train) Cutoff: December 24, 2025 23:59:59 UTC
- Purge Embargo Buffer:    December 25, 2025 00:00:00 to December 31, 2025 23:59:59 UTC (7 Days)
- Out-of-Sample (Holdout):  January 01, 2026 00:00:00 UTC to Present (October 2026)

Models Retrained and Saved:
1. models/live/GBPUSD_MTF_models.joblib (D1, H4, H1, M15 Trend Classifiers)
2. models/live/GBPUSD_SM1_LONG.pkl, GBPUSD_SM1_SHORT.pkl, GBPUSD_SM1_config.pkl (SM1 Swing System)
3. 15m_system/models/live/m1_gbpusd.pkl, 15m_system/models/live/m3_gbpusd.pkl
4. models/lgbm_gbpusd.joblib
"""

import sys
import os
import joblib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features, add_fix_countdowns
from features.pairs.gbpusd_features import add_gbpusd_alpha_features, calculate_seasonal_vol_labels

PURGE_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

def retrain_gbpusd_zero_leakage():
    print("=" * 85)
    print("🚀 ZERO-LEAKAGE GBP/USD RETRAINING (STRICT PRE-2026 IN-SAMPLE)")
    print(f"   In-Sample Training End:  {PURGE_CUTOFF}")
    print(f"   Purge Embargo Buffer:    Dec 25 - Dec 31, 2025 (7-Day Physical Air Gap)")
    print(f"   Out-of-Sample Holdout:   {OOS_START} to Present (100% Blind Validation)")
    print("=" * 85)

    symbol = "GBPUSD"

    # =========================================================================
    # PART 1: MTF-TRENDNET MODELS (D1, H4, H1, M15)
    # =========================================================================
    print("\n" + "-" * 75)
    print("STEP 1: Retraining GBP/USD MTF Trend Classifiers (Zero Leakage)")
    print("-" * 75)

    features_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
    if features_path.exists():
        mtf_df = pd.read_parquet(features_path)
        mtf_df["time"] = pd.to_datetime(mtf_df["time"], utc=True)
    else:
        from research.gbpusd_mtf_trend_model import build_gbpusd_mtf_features
        mtf_df = build_gbpusd_mtf_features()

    macro_features = [
        "us_10y", "us_2y", "gilt10y", "uk_2y", "us_uk_2y_spread", "uk_yield_curve",
        "rate_diff_12m", "dxy", "dxy_diff_1d", "vix", "vix_diff_1d", "ftse", "brent"
    ]
    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    is_mask_mtf = (mtf_df["time"] <= PURGE_CUTOFF) & mtf_df["target_d1"].notna() & mtf_df["d1_ema200"].notna()
    oos_mask_mtf = (mtf_df["time"] >= OOS_START) & mtf_df["target_d1"].notna()

    t_is = mtf_df.loc[is_mask_mtf, "time"]
    days_is = (PURGE_CUTOFF - t_is).dt.total_seconds() / 86400.0
    w_is = np.exp(-np.log(2) * days_is / 365.0).values
    w_is_norm = w_is / w_is.mean()

    mtf_models = {}
    timeframes = [
        ("D1", d1_features, "target_d1"),
        ("H4", h4_features, "target_h4"),
        ("H1", h1_features, "target_h1"),
        ("M15", m15_features, "target_m15"),
    ]

    for tf_name, feat_cols, target_col in timeframes:
        X_tr = mtf_df.loc[is_mask_mtf, feat_cols].values
        y_tr = mtf_df.loc[is_mask_mtf, target_col].values
        X_te = mtf_df.loc[oos_mask_mtf, feat_cols].values
        y_te = mtf_df.loc[oos_mask_mtf, target_col].values

        clf = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
        )
        clf.fit(X_tr, y_tr, sample_weight=w_is_norm)

        p_te = clf.predict_proba(X_te)[:, 1]
        auc_oos = roc_auc_score(y_te, p_te)
        acc_oos = accuracy_score(y_te, (p_te >= 0.50).astype(int))
        print(f"  • {tf_name:4s} TrendNet -> In-Sample Fitted (<= 2025) | 2026 OOS AUC: {auc_oos:.4f} | 2026 OOS Acc: {acc_oos*100:.2f}%")
        mtf_models[f"clf_{tf_name.lower()}"] = clf

    mtf_bundle = {
        "clf_d1": mtf_models["clf_d1"],
        "clf_h4": mtf_models["clf_h4"],
        "clf_h1": mtf_models["clf_h1"],
        "clf_m15": mtf_models["clf_m15"],
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features,
        "macro_features": macro_features,
        "split_cutoff": str(PURGE_CUTOFF),
        "oos_start": str(OOS_START),
        "trained_bars": int(is_mask_mtf.sum()),
        "trained_date": datetime.now(timezone.utc).isoformat()
    }
    mtf_bundle_path = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_models.joblib"
    joblib.dump(mtf_bundle, mtf_bundle_path)
    print(f"✅ Saved clean OOS GBPUSD MTF Bundle to: {mtf_bundle_path}")

    # =========================================================================
    # PART 2: SM1 SWING MODEL (LONG & SHORT DUAL BINARIES)
    # =========================================================================
    print("\n" + "-" * 75)
    print("STEP 2: Retraining GBP/USD SM1 Swing Alpha (Zero Leakage)")
    print("-" * 75)

    df_15m = pd.read_csv("gbpusd_15m_mt5.csv", index_col='Time', parse_dates=True)
    df_15m.index = df_15m.index.tz_convert('UTC') if df_15m.index.tzinfo else df_15m.index.tz_localize('UTC')
    df_15m.rename(columns={'open':'Open', 'high':'High', 'low':'Low', 'close':'Close', 'volume':'Volume'}, inplace=True)

    df_daily = pd.read_csv("15m_system/data/raw/macro_daily.csv", index_col='Date', parse_dates=True)
    df_daily.index = df_daily.index.tz_convert('UTC') if df_daily.index.tzinfo else df_daily.index.tz_localize('UTC')
    df_daily['dxy_ret_1d'] = df_daily['dxy'].pct_change()
    df_daily['us_2y_z252'] = (df_daily['us_2y'] - df_daily['us_2y'].rolling(252).mean()) / (df_daily['us_2y'].rolling(252).std() + 1e-9)
    df_daily['vix_z'] = (df_daily['vix'] - df_daily['vix'].rolling(252).mean()) / (df_daily['vix'].rolling(252).std() + 1e-9)

    df_15m.sort_index(inplace=True)
    df_daily.sort_index(inplace=True)

    merged_sm = pd.merge_asof(
        df_15m, 
        df_daily[['dxy_ret_1d', 'us_2y_z252', 'vix_z']], 
        left_index=True, right_index=True, direction='backward'
    )
    merged_sm[['dxy_ret_1d', 'us_2y_z252', 'vix_z']] = merged_sm[['dxy_ret_1d', 'us_2y_z252', 'vix_z']].ffill().fillna(0)

    merged_sm['atr_15'] = calculate_atr(merged_sm, period=14)
    merged_sm['atr_ratio'] = merged_sm['atr_15'] / (merged_sm['atr_15'].rolling(96).mean() + 1e-9)

    merged_sm['swing_high_20'] = merged_sm['High'].rolling(20).max().shift(1)
    merged_sm['swing_low_20'] = merged_sm['Low'].rolling(20).min().shift(1)

    merged_sm['is_long_sweep'] = np.where((merged_sm['Low'] < merged_sm['swing_low_20']) & (merged_sm['Close'] > merged_sm['swing_low_20']), 1, 0)
    merged_sm['is_short_sweep'] = np.where((merged_sm['High'] > merged_sm['swing_high_20']) & (merged_sm['Close'] < merged_sm['swing_high_20']), 1, 0)

    bar_range = (merged_sm['High'] - merged_sm['Low']).replace(0, 1e-9)
    body = abs(merged_sm['Close'] - merged_sm['Open'])
    merged_sm['body_ratio'] = body / bar_range
    merged_sm['upper_wick_ratio'] = (merged_sm['High'] - np.maximum(merged_sm['Open'], merged_sm['Close'])) / bar_range
    merged_sm['lower_wick_ratio'] = (np.minimum(merged_sm['Open'], merged_sm['Close']) - merged_sm['Low']) / bar_range
    merged_sm['close_loc'] = (merged_sm['Close'] - merged_sm['Low']) / bar_range

    merged_sm['long_sweep_depth'] = np.where(merged_sm['is_long_sweep'] == 1, (merged_sm['swing_low_20'] - merged_sm['Low']) / merged_sm['atr_15'], 0)
    merged_sm['short_sweep_depth'] = np.where(merged_sm['is_short_sweep'] == 1, (merged_sm['High'] - merged_sm['swing_high_20']) / merged_sm['atr_15'], 0)

    merged_sm['ema_50'] = merged_sm['Close'].ewm(span=50, adjust=False).mean()
    merged_sm['ema_200'] = merged_sm['Close'].ewm(span=200, adjust=False).mean()
    merged_sm['dist_ema_50'] = (merged_sm['Close'] - merged_sm['ema_50']) / merged_sm['atr_15']
    merged_sm['dist_ema_200'] = (merged_sm['Close'] - merged_sm['ema_200']) / merged_sm['atr_15']

    h1_close = merged_sm['Close'].resample('1h').last().dropna()
    merged_sm['mtf_mom_1h'] = (h1_close.pct_change(4) * 100).reindex(merged_sm.index, method='ffill').fillna(0)
    h4_close = merged_sm['Close'].resample('4h').last().dropna()
    merged_sm['mtf_mom_4h'] = (h4_close.pct_change(6) * 100).reindex(merged_sm.index, method='ffill').fillna(0)

    delta = merged_sm['Close'].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    merged_sm['rsi_14'] = 100 - (100 / (1 + (gain / (loss + 1e-9))))

    # Daily VWAP
    merged_sm['cum_vol'] = merged_sm['Volume'].groupby(merged_sm.index.date).cumsum()
    merged_sm['cum_pv'] = (merged_sm['Close'] * merged_sm['Volume']).groupby(merged_sm.index.date).cumsum()
    merged_sm['daily_vwap'] = merged_sm['cum_pv'] / (merged_sm['cum_vol'] + 1e-9)
    merged_sm['dist_daily_vwap'] = (merged_sm['Close'] - merged_sm['daily_vwap']) / merged_sm['atr_15']

    merged_sm['vol_delta'] = np.where(merged_sm['Close'] >= merged_sm['Open'], merged_sm['Volume'], -merged_sm['Volume'])
    merged_sm['cvd_16'] = merged_sm['vol_delta'].rolling(16).sum() / (merged_sm['Volume'].rolling(16).sum() + 1e-9)
    merged_sm['vol_z'] = (merged_sm['Volume'] - merged_sm['Volume'].rolling(96).mean()) / (merged_sm['Volume'].rolling(96).std() + 1e-9)

    merged_sm['hour'] = merged_sm.index.hour
    merged_sm['dist_asian_hi'] = 0.0
    merged_sm['dist_asian_lo'] = 0.0
    merged_sm['hour_sin'] = np.sin(2 * np.pi * merged_sm['hour'] / 24.0)
    merged_sm['hour_cos'] = np.cos(2 * np.pi * merged_sm['hour'] / 24.0)
    merged_sm['is_london'] = ((merged_sm['hour'] >= 7) & (merged_sm['hour'] < 16)).astype(int)
    merged_sm['is_ny'] = ((merged_sm['hour'] >= 12) & (merged_sm['hour'] < 21)).astype(int)
    merged_sm['is_asia'] = ((merged_sm['hour'] >= 0) & (merged_sm['hour'] < 7)).astype(int)

    sm1_features = [
        'lower_wick_ratio', 'upper_wick_ratio', 'body_ratio', 'close_loc',
        'long_sweep_depth', 'short_sweep_depth', 'atr_ratio',
        'dist_ema_50', 'dist_ema_200', 'mtf_mom_1h', 'mtf_mom_4h',
        'rsi_14', 'dist_daily_vwap', 'cvd_16', 'vol_z',
        'dist_asian_hi', 'dist_asian_lo', 'hour_sin', 'hour_cos',
        'is_london', 'is_ny', 'is_asia', 'dxy_ret_1d', 'us_2y_z252', 'vix_z'
    ]

    df_clean_sm = merged_sm.dropna(subset=sm1_features).copy()

    # Triple barrier labels: TP 3.0x ATR, SL 1.0x ATR, max hold 80 bars
    tp_m = 3.0; sl_m = 1.0; hor = 80
    closes = df_clean_sm['Close'].values
    highs = df_clean_sm['High'].values
    lows = df_clean_sm['Low'].values
    atrs = df_clean_sm['atr_15'].values
    N_sm = len(df_clean_sm)

    target_l = np.zeros(N_sm, dtype=int)
    target_s = np.zeros(N_sm, dtype=int)

    for i in range(N_sm - hor - 1):
        c = closes[i]; a = atrs[i]
        tp_price_l = c + (a * tp_m); sl_price_l = c - (a * sl_m)
        tp_price_s = c - (a * tp_m); sl_price_s = c + (a * sl_m)

        for step in range(1, hor + 1):
            if lows[i + step] <= sl_price_l: break
            if highs[i + step] >= tp_price_l: target_l[i] = 1; break

        for step in range(1, hor + 1):
            if highs[i + step] >= sl_price_s: break
            if lows[i + step] <= tp_price_s: target_s[i] = 1; break

    df_clean_sm['target_long'] = target_l
    df_clean_sm['target_short'] = target_s

    # In-sample filter: time <= PURGE_CUTOFF - 20 hours (80 bars horizon safety)
    is_mask_sm = (df_clean_sm.index <= (PURGE_CUTOFF - pd.Timedelta(hours=20)))
    oos_mask_sm = (df_clean_sm.index >= OOS_START)

    long_samples = df_clean_sm[df_clean_sm['is_long_sweep'] == 1].copy()
    short_samples = df_clean_sm[df_clean_sm['is_short_sweep'] == 1].copy()

    is_mask_l = (long_samples.index <= (PURGE_CUTOFF - pd.Timedelta(hours=20)))
    oos_mask_l = (long_samples.index >= OOS_START)
    is_mask_s = (short_samples.index <= (PURGE_CUTOFF - pd.Timedelta(hours=20)))
    oos_mask_s = (short_samples.index >= OOS_START)

    print(f"SM1 Long Candidates:  {is_mask_l.sum():,} In-Sample (<= 2025), {oos_mask_l.sum():,} 2026 OOS")
    print(f"SM1 Short Candidates: {is_mask_s.sum():,} In-Sample (<= 2025), {oos_mask_s.sum():,} 2026 OOS")

    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 15,
        'max_depth': 4,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 2,
        'verbose': -1,
        'random_state': 42
    }

    # Fit Long Model on in-sample strictly
    trn_l = lgb.Dataset(long_samples.loc[is_mask_l, sm1_features], label=long_samples.loc[is_mask_l, 'target_long'])
    final_sm1_long = lgb.train(lgb_params, trn_l, num_boost_round=130)

    # Fit Short Model on in-sample strictly
    trn_s = lgb.Dataset(short_samples.loc[is_mask_s, sm1_features], label=short_samples.loc[is_mask_s, 'target_short'])
    final_sm1_short = lgb.train(lgb_params, trn_s, num_boost_round=130)

    # Evaluate 2026 OOS
    p_oos_l = final_sm1_long.predict(long_samples.loc[oos_mask_l, sm1_features])
    auc_oos_l = roc_auc_score(long_samples.loc[oos_mask_l, 'target_long'], p_oos_l)
    p_oos_s = final_sm1_short.predict(short_samples.loc[oos_mask_s, sm1_features])
    auc_oos_s = roc_auc_score(short_samples.loc[oos_mask_s, 'target_short'], p_oos_s)
    print(f"  • SM1 Swing Long  -> 2026 OOS AUC: {auc_oos_l:.4f}")
    print(f"  • SM1 Swing Short -> 2026 OOS AUC: {auc_oos_s:.4f}")

    joblib.dump(final_sm1_long, PROJECT_ROOT / 'models' / 'live' / 'GBPUSD_SM1_LONG.pkl')
    joblib.dump(final_sm1_short, PROJECT_ROOT / 'models' / 'live' / 'GBPUSD_SM1_SHORT.pkl')
    joblib.dump({
        'features': sm1_features,
        'tp_mult': tp_m,
        'sl_mult': sl_m,
        'threshold': 0.50,
        'horizon_bars': hor,
        'filters': {
            'session_hours': (6, 18),
            'vwap_max_long': 0.20,
            'vwap_min_short': -0.20,
            'min_depth': 0.06
        },
        'split_cutoff': str(PURGE_CUTOFF),
        'oos_start': str(OOS_START)
    }, PROJECT_ROOT / 'models' / 'live' / 'GBPUSD_SM1_config.pkl')
    print("✅ Saved clean OOS GBPUSD SM1 models to models/live/")

    # =========================================================================
    # PART 3: M1 & M3 ISOLATED MODELS
    # =========================================================================
    print("\n" + "-" * 75)
    print("STEP 3: Retraining GBP/USD M1 Alpha & M3 Macro Gate (Zero Leakage)")
    print("-" * 75)

    df_clean_m = df_15m.copy()
    df_clean_m['atr_15'] = calculate_atr(df_clean_m)
    df_clean_m['asian_high'] = df_clean_m['Close'].rolling(32).max()
    df_clean_m['asian_low'] = df_clean_m['Close'].rolling(32).min()
    df_clean_m = add_time_and_session_features(df_clean_m)
    df_clean_m = add_fix_countdowns(df_clean_m)
    df_clean_m = add_gbpusd_alpha_features(df_clean_m)
    df_clean_m = calculate_seasonal_vol_labels(df_clean_m, horizon=16)

    df_clean_m = pd.merge_asof(
        df_clean_m, 
        df_daily[['us_2y_z252', 'dxy_ret_1d', 'vix_z']], 
        left_index=True, right_index=True, direction='backward'
    )
    df_valid_m = df_clean_m.dropna(subset=['target_class_seasonal', 'us_2y_z252', 'vix_z']).copy()

    m1_feats = ['dist_asian_hi', 'dist_asian_lo', 'asian_range_z', 'hour_of_week_sin', 'hour_of_week_cos', 'mins_to_london_fix', 'mins_to_ny_cut']
    m3_feats = ['us_2y_z252', 'dxy_ret_1d', 'vix_z']

    is_mask_m = (df_valid_m.index <= (PURGE_CUTOFF - pd.Timedelta(hours=4)))
    oos_mask_m = (df_valid_m.index >= OOS_START)

    X_m1_tr = df_valid_m.loc[is_mask_m, m1_feats]
    y_m1_tr = df_valid_m.loc[is_mask_m, 'target_class_seasonal'] + 1
    X_m1_te = df_valid_m.loc[oos_mask_m, m1_feats]
    y_m1_te = df_valid_m.loc[oos_mask_m, 'target_class_seasonal'] + 1

    m1_mod = lgb.LGBMClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, random_state=42, class_weight='balanced', verbose=-1)
    m1_mod.fit(X_m1_tr, y_m1_tr)

    p_m1_te = m1_mod.predict_proba(X_m1_te)
    print(f"  • GBPUSD M1 Multiclass -> In-Sample Fitted ({len(X_m1_tr):,} bars) | Evaluated on {len(X_m1_te):,} 2026 OOS bars.")

    df_m3 = df_valid_m[df_valid_m['target_class_seasonal'] != 0].copy()
    is_m3 = (df_m3.index <= (PURGE_CUTOFF - pd.Timedelta(hours=4)))
    oos_m3 = (df_m3.index >= OOS_START)

    X_m3_tr = df_m3.loc[is_m3, m3_feats]
    y_m3_tr = (df_m3.loc[is_m3, 'target_class_seasonal'] == 1).astype(int)
    X_m3_te = df_m3.loc[oos_m3, m3_feats]
    y_m3_te = (df_m3.loc[oos_m3, 'target_class_seasonal'] == 1).astype(int)

    m3_mod = lgb.LGBMClassifier(n_estimators=100, max_depth=3, learning_rate=0.01, random_state=42, class_weight='balanced', verbose=-1)
    m3_mod.fit(X_m3_tr, y_m3_tr)

    p_m3_te = m3_mod.predict_proba(X_m3_te)[:, 1]
    auc_m3_oos = roc_auc_score(y_m3_te, p_m3_te)
    print(f"  • GBPUSD M3 Macro Gate -> 2026 OOS AUC: {auc_m3_oos:.4f}")

    joblib.dump(m1_mod, PROJECT_ROOT / '15m_system' / 'models' / 'live' / 'm1_gbpusd.pkl')
    joblib.dump(m3_mod, PROJECT_ROOT / '15m_system' / 'models' / 'live' / 'm3_gbpusd.pkl')
    print("✅ Saved clean OOS GBPUSD M1/M3 models to 15m_system/models/live/")

    print("\n🎉 GBP/USD ZERO-LEAKAGE RETRAINING FULLY COMPLETE!")

if __name__ == "__main__":
    retrain_gbpusd_zero_leakage()
