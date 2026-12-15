"""
Train Clean, Zero-Leakage Machine Learning Models for AUD/USD
==============================================================
Antigravity Forex Research (ANT_FOREX)
Models Trained (Strictly In-Sample <= 2025-10-02):
1. MTF TrendNet (D1, H4, H1, M15) -> AUDUSD_MTF_models.joblib
2. M1 Core Momentum Engine -> AUDUSD_M1.joblib
3. M3 Macro & China/Commodity Gate -> AUDUSD_M3.joblib
4. SM1 Swing Alpha (Long / Short) -> AUDUSD_SM1_LONG.pkl, AUDUSD_SM1_SHORT.pkl, AUDUSD_SM1_config.pkl
5. SM3 32-Bar Swing Expansion Gate -> AUDUSD_SM3.joblib

Walk-Forward Holdout: 2025-10-02 to 2026-10-02 (Evaluated strictly out-of-sample).
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import pickle
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "live"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def train_audusd_models():
    print("=" * 90)
    print("PHASE 2: TRAINING CLEAN, ZERO-LEAKAGE MACHINE LEARNING MODELS FOR AUD/USD")
    print("=" * 90)

    # 1. Load feature matrix
    parquet_path = PROCESSED_DIR / "audusd_mtf_features.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path}")

    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    embargo_cutoff = holdout_cutoff - pd.Timedelta(days=5)
    train_mask = (df["time"] < embargo_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"Data Loaded: {len(df):,} total bars.")
    print(f"In-Sample Split (Train) < {str(embargo_cutoff)[:10]}: {train_mask.sum():,} bars ({(train_mask.sum()/len(df))*100:.1f}%)")
    print(f"Purged Embargo Window: {((df['time'] >= embargo_cutoff) & (df['time'] < holdout_cutoff)).sum():,} bars (5 days)")
    print(f"Out-Of-Sample Holdout (Test) >= {str(holdout_cutoff)[:10]}: {test_mask.sum():,} bars ({(test_mask.sum()/len(df))*100:.1f}%)")

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_samples": 50,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    # -------------------------------------------------------------------------
    # 1. MTF TrendNet Models (D1, H4, H1, M15)
    # -------------------------------------------------------------------------
    print("\n[1] Training MTF TrendNet Models...")

    d1_feats = ["dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_ret_5b",
                "iron_ore_ret_5d", "copper_ret_5d", "commodity_basket_momentum", "risk_sentiment"]
    d1_feats = [c for c in d1_feats if c in df.columns]

    h4_feats = ["dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ret_6b", "cnh_ret_16b",
                "audnzd_ret_4b", "dxy_ret_4b", "commodity_basket_momentum", "risk_sentiment"]
    h4_feats = [c for c in h4_feats if c in df.columns]

    h1_feats = ["dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ret_4b", "cnh_ret_4b",
                "aud_nzd_diff", "aud_vs_dxy_flow", "atr_ratio", "bb_pct_b"]
    h1_feats = [c for c in h1_feats if c in df.columns]

    m15_feats = ["dist_m15_ema20_atr", "dist_m15_ema50_atr", "rsi_14", "macd_hist",
                 "candle_body_ratio", "close_loc", "cnh_ret_4b", "aud_hours_drift", "sin_time", "cos_time"]
    m15_feats = [c for c in m15_feats if c in df.columns]

    # Fit D1
    d1_tr_idx = train_mask & df["target_d1"].notnull()
    clf_d1 = lgb.LGBMClassifier(n_estimators=150, **lgb_params)
    clf_d1.fit(df.loc[d1_tr_idx, d1_feats].values, df.loc[d1_tr_idx, "target_d1"].values)
    d1_auc = roc_auc_score(df.loc[test_mask, "target_d1"].values, clf_d1.predict_proba(df.loc[test_mask, d1_feats].values)[:, 1])
    print(f"     ✅ D1 TrendNet Trained | OOS AUC: {d1_auc:.3f}")

    # Fit H4
    h4_tr_idx = train_mask & df["target_h4"].notnull()
    clf_h4 = lgb.LGBMClassifier(n_estimators=180, **lgb_params)
    clf_h4.fit(df.loc[h4_tr_idx, h4_feats].values, df.loc[h4_tr_idx, "target_h4"].values)
    h4_auc = roc_auc_score(df.loc[test_mask, "target_h4"].values, clf_h4.predict_proba(df.loc[test_mask, h4_feats].values)[:, 1])
    print(f"     ✅ H4 TrendNet Trained | OOS AUC: {h4_auc:.3f}")

    # Fit H1
    h1_tr_idx = train_mask & df["target_h1"].notnull()
    clf_h1 = lgb.LGBMClassifier(n_estimators=200, **lgb_params)
    clf_h1.fit(df.loc[h1_tr_idx, h1_feats].values, df.loc[h1_tr_idx, "target_h1"].values)
    h1_auc = roc_auc_score(df.loc[test_mask, "target_h1"].values, clf_h1.predict_proba(df.loc[test_mask, h1_feats].values)[:, 1])
    print(f"     ✅ H1 TrendNet Trained | OOS AUC: {h1_auc:.3f}")

    # Fit M15
    m15_tr_idx = train_mask & df["target_m15"].notnull()
    clf_m15 = lgb.LGBMClassifier(n_estimators=200, **lgb_params)
    clf_m15.fit(df.loc[m15_tr_idx, m15_feats].values, df.loc[m15_tr_idx, "target_m15"].values)
    m15_auc = roc_auc_score(df.loc[test_mask, "target_m15"].values, clf_m15.predict_proba(df.loc[test_mask, m15_feats].values)[:, 1])
    print(f"     ✅ M15 TrendNet Trained | OOS AUC: {m15_auc:.3f}")

    # Save MTF bundle
    mtf_bundle = {
        "clf_d1": clf_d1, "d1_features": d1_feats,
        "clf_h4": clf_h4, "h4_features": h4_feats,
        "clf_h1": clf_h1, "h1_features": h1_feats,
        "clf_m15": clf_m15, "m15_features": m15_feats
    }
    joblib.dump(mtf_bundle, MODELS_DIR / "AUDUSD_MTF_models.joblib")
    print(f"     💾 Saved MTF bundle to {MODELS_DIR / 'AUDUSD_MTF_models.joblib'}")

    # -------------------------------------------------------------------------
    # 2. M1 Core Momentum & M3 Macro/Commodities Gate
    # -------------------------------------------------------------------------
    print("\n[2] Training M1 Core Momentum & M3 Macro/China/Commodities Gate...")

    m1_feature_cols = [
        "ret_1", "ret_4", "ret_16", "cnh_ret_4b", "aud_nzd_diff", "aud_vs_dxy_flow",
        "dist_m15_ema20_atr", "dist_h1_ema50_atr", "dist_h4_ema50_atr",
        "rsi_14", "macd_hist", "candle_body_ratio", "close_loc",
        "atr_ratio", "aud_hours_drift", "sin_time", "cos_time"
    ]
    m1_feature_cols = [c for c in m1_feature_cols if c in df.columns]

    m1_tr_idx = train_mask & df["m1_target"].notnull()
    clf_m1 = lgb.LGBMClassifier(n_estimators=220, **lgb_params)
    clf_m1.fit(df.loc[m1_tr_idx, m1_feature_cols].values, df.loc[m1_tr_idx, "m1_target"].values)
    m1_te_idx = test_mask & df["m1_target"].notnull()
    m1_auc = roc_auc_score(df.loc[m1_te_idx, "m1_target"].values, clf_m1.predict_proba(df.loc[m1_te_idx, m1_feature_cols].values)[:, 1])
    print(f"     ✅ M1 Core Momentum Trained | OOS AUC: {m1_auc:.3f}")
    joblib.dump({"model": clf_m1, "feature_cols": m1_feature_cols}, MODELS_DIR / "AUDUSD_M1.joblib")

    # M3 Macro & China/Commodity Gate
    m3_feature_cols = [
        "cnh_ret_16b", "iron_ore_ret_1d", "iron_ore_ret_5d", "copper_ret_1d", "copper_ret_5d",
        "commodity_basket_momentum", "risk_sentiment", "us_2y", "us_10y", "us10y_diff_1d",
        "vix", "vix_diff_1d", "hy_oas", "atr_ratio", "d1_ema_spread_50_200", "dist_d1_ema200_atr"
    ]
    m3_feature_cols = [c for c in m3_feature_cols if c in df.columns]

    m3_tr_idx = train_mask & df["m3_target"].notnull()
    clf_m3 = lgb.LGBMClassifier(n_estimators=180, **lgb_params)
    clf_m3.fit(df.loc[m3_tr_idx, m3_feature_cols].values, df.loc[m3_tr_idx, "m3_target"].values)
    m3_te_idx = test_mask & df["m3_target"].notnull()
    m3_auc = roc_auc_score(df.loc[m3_te_idx, "m3_target"].values, clf_m3.predict_proba(df.loc[m3_te_idx, m3_feature_cols].values)[:, 1])
    print(f"     ✅ M3 Macro Gate Trained | OOS AUC: {m3_auc:.3f}")
    joblib.dump({"model": clf_m3, "feature_cols": m3_feature_cols}, MODELS_DIR / "AUDUSD_M3.joblib")

    # -------------------------------------------------------------------------
    # 3. SM1 Swing Alpha & SM3 Expansion Gate
    # -------------------------------------------------------------------------
    print("\n[3] Training SM1 Swing Alpha & SM3 Expansion Gate...")

    sm1_feats = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "asian_compressed",
        "asian_range_pips", "cnh_ret_4b", "aud_nzd_diff", "aud_vs_dxy_flow",
        "dist_h1_ema50_atr", "dist_h4_ema50_atr", "aud_hours_drift"
    ]
    sm1_feats = [c for c in sm1_feats if c in df.columns]

    sm1_tr_l = train_mask & df["sm1_target_l"].notnull()
    clf_sm1_l = lgb.LGBMClassifier(n_estimators=200, **lgb_params)
    clf_sm1_l.fit(df.loc[sm1_tr_l, sm1_feats].values, df.loc[sm1_tr_l, "sm1_target_l"].values)
    sm1_l_auc = roc_auc_score(df.loc[test_mask, "sm1_target_l"].values, clf_sm1_l.predict_proba(df.loc[test_mask, sm1_feats].values)[:, 1])

    clf_sm1_s = lgb.LGBMClassifier(n_estimators=200, **lgb_params)
    clf_sm1_s.fit(df.loc[sm1_tr_l, sm1_feats].values, df.loc[sm1_tr_l, "sm1_target_s"].values)
    sm1_s_auc = roc_auc_score(df.loc[test_mask, "sm1_target_s"].values, clf_sm1_s.predict_proba(df.loc[test_mask, sm1_feats].values)[:, 1])

    print(f"     ✅ SM1 Swing Alpha Trained | OOS Long AUC: {sm1_l_auc:.3f} | OOS Short AUC: {sm1_s_auc:.3f}")

    with open(MODELS_DIR / "AUDUSD_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(MODELS_DIR / "AUDUSD_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(MODELS_DIR / "AUDUSD_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm1_feats}, f)

    # SM3 32-Bar Swing Expansion Gate
    sm3_feature_cols = m3_feature_cols
    sm3_tr_idx = train_mask & df["sm3_target"].notnull()
    clf_sm3 = lgb.LGBMClassifier(n_estimators=180, **lgb_params)
    clf_sm3.fit(df.loc[sm3_tr_idx, sm3_feature_cols].values, df.loc[sm3_tr_idx, "sm3_target"].values)
    sm3_te_idx = test_mask & df["sm3_target"].notnull()
    sm3_auc = roc_auc_score(df.loc[sm3_te_idx, "sm3_target"].values, clf_sm3.predict_proba(df.loc[sm3_te_idx, sm3_feature_cols].values)[:, 1])
    print(f"     ✅ SM3 Expansion Gate Trained | OOS AUC: {sm3_auc:.3f}")
    joblib.dump({"model": clf_sm3, "feature_cols": sm3_feature_cols}, MODELS_DIR / "AUDUSD_SM3.joblib")

    print("\n" + "=" * 90)
    print("ALL CLEAN AUD/USD MODELS SUCCESSFULLY TRAINED AND PERSISTED TO models/live/")
    print("=" * 90)

if __name__ == "__main__":
    train_audusd_models()
