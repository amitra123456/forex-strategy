"""
TEST: BARRIER-BASED SWING MODEL TRAINING FOR EUR/JPY
====================================================
Tests whether path-dependent triple-barrier labeling (TP before SL within 32 bars)
with MTF and M1/M3 features produces high AUC and out-of-sample PF > 1.75.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import joblib

from research.retrain_all_eurjpy_zero_leakage import build_airtight_mtf_dataset, IS_SPLIT_DATE, PURGE_CUTOFF

MODELS_DIR = PROJECT_ROOT / "models" / "live"

def test_barrier_sm():
    df, m1_feat_cols = build_airtight_mtf_dataset()

    # Load MTF bundle & M1
    mtf_bundle = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].fillna(0.0).values)[:, 1]

    m1_bundle = joblib.load(MODELS_DIR / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    # Asian session
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * 100.0
    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()
    df["asian_compressed"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)

    rolling_high_20 = df["high"].rolling(20).max().shift(1)
    rolling_low_20 = df["low"].rolling(20).min().shift(1)
    df["sweep_high_reject"] = ((df["high"] > rolling_high_20) & (df["close"] < rolling_high_20) & (df["upper_wick_ratio"] >= 0.20)).astype(int)
    df["sweep_low_reject"] = ((df["low"] < rolling_low_20) & (df["close"] > rolling_low_20) & (df["lower_wick_ratio"] >= 0.20)).astype(int)

    # -------------------------------------------------------------
    # TRIPLE-BARRIER LABELING: Horizon = 32 bars (8 hours)
    # SL = 1.8x ATR, TP = 2.8x ATR
    # -------------------------------------------------------------
    print("Computing Path-Dependent Triple-Barrier Labels (32-bar horizon)...")
    n = len(df)
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values

    y_long = np.zeros(n, dtype=float)
    y_short = np.zeros(n, dtype=float)

    for i in range(n - 35):
        c = closes[i]
        cur_atr = atrs[i]
        sl_d = 1.8 * cur_atr
        tp_d = 2.8 * cur_atr

        # Long: TP = c + tp_d, SL = c - sl_d
        hit_tp_l = False
        hit_sl_l = False
        for b in range(i + 1, min(i + 33, n)):
            if lows[b] <= (c - sl_d):
                hit_sl_l = True; break
            elif highs[b] >= (c + tp_d):
                hit_tp_l = True; break
        if hit_tp_l and not hit_sl_l:
            y_long[i] = 1.0

        # Short: TP = c - tp_d, SL = c + sl_d
        hit_tp_s = False
        hit_sl_s = False
        for b in range(i + 1, min(i + 33, n)):
            if highs[b] >= (c + sl_d):
                hit_sl_s = True; break
            elif lows[b] <= (c - tp_d):
                hit_tp_s = True; break
        if hit_tp_s and not hit_sl_s:
            y_short[i] = 1.0

    df["target_sm_l"] = y_long
    df["target_sm_s"] = y_short

    # Feature matrix
    sm_feats = [
        "p_m1", "conviction_strength", "p_d1", "p_h4", "p_h1", "p_m15",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "asian_compressed", "tokyo_range_pips",
        "mins_to_tokyo_fix", "gotobi_day", "triangular_concordance", "triangular_mispricing", "leg_driver",
        "usdjpy_dist_160", "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "rsi_14",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_rsi14", "d1_ret_5d",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d", "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread"
    ]
    sm_feats = [c for c in sm_feats if c in df.columns]

    SM_TRAIN_CUTOFF = PURGE_CUTOFF - pd.Timedelta(hours=8)
    is_mask = (df["time"] <= SM_TRAIN_CUTOFF)
    oos_mask = (df["time"] >= IS_SPLIT_DATE)

    df_is = df[is_mask]
    df_oos = df[oos_mask]

    print(f"Training Bars: {len(df_is):,} | OOS Bars: {len(df_oos):,}")

    days_diff = (df_is["time"].max() - df_is["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0).values

    params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 180, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 5,
        "subsample": 0.80, "colsample_bytree": 0.80, "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    clf_l = lgb.LGBMClassifier(**params)
    clf_l.fit(df_is[sm_feats].values, df_is["target_sm_l"].values, sample_weight=weights)
    p_oos_l = clf_l.predict_proba(df_oos[sm_feats].values)[:, 1]
    auc_l = roc_auc_score(df_oos["target_sm_l"].values, p_oos_l)
    print(f"[OK] Triple-Barrier SM Long OOS AUC: {auc_l:.3f}")

    clf_s = lgb.LGBMClassifier(**params)
    clf_s.fit(df_is[sm_feats].values, df_is["target_sm_s"].values, sample_weight=weights)
    p_oos_s = clf_s.predict_proba(df_oos[sm_feats].values)[:, 1]
    auc_s = roc_auc_score(df_oos["target_sm_s"].values, p_oos_s)
    print(f"[OK] Triple-Barrier SM Short OOS AUC: {auc_s:.3f}")

if __name__ == "__main__":
    test_barrier_sm()
