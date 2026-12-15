"""
TRAIN & EVALUATE: EUR/JPY 12-YEAR 5-TIER HYBRID MTF BUNDLE (2014-2026)
======================================================================
Architecture:
  - Tier 1 (W1): Macro Structural Framework (Weekly EMA 20/50, RSI, MACD, Ret4w)
  - Tier 2 (D1): XGBoost Daily Regime Classifier
  - Tier 3 (H4): CatBoost 4-Hour Swing Classifier
  - Tier 4 (H1): CatBoost 1-Hour Trend & Pullback Classifier
  - Tier 5 (M15): CatBoost 15-Minute Micro-Turn Sniper Classifier

Validation Split:
  - Train: 2014-01-01 to 2021-12-31 (8.0 Years / ~198,000 M15 bars)
  - Purge Gap: 5 Days (480 bars) to guarantee zero target leakage
  - Blind OOS Test: 2022-01-01 to 2026-10-05 (4.8 Years / ~119,000 M15 bars)

Serializes model bundle to research/models/EURJPY_MTF_5TIER_12Y_models.joblib
"""

import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

def main():
    start_t = time.time()
    print("=" * 90)
    print("PHASE 2: TRAINING 12-YEAR 5-TIER HYBRID BUNDLE ON EUR/JPY (2014-2026)")
    print("=" * 90)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing processed data file: {data_path}")

    print(f"Loading 12-year processed feature dataset from {data_path.name}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loaded {len(df):,} M15 bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # Feature definitions
    w1_features = [
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50",
        "w1_rsi14", "w1_macd_hist", "w1_ret_4w"
    ]

    d1_features = [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "w1_rsi14", "w1_macd_hist",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]

    h4_features = [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14", "dist_w1_ema50_atr",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]

    h1_features = [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14", "dist_d1_ema50_atr",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]

    m15_features = [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr", "dist_d1_ema50_atr"
    ]

    # Split: Train 2014-2021 (8.0 years), 5-day purge gap, Test 2022-2026 (4.8 years)
    split_date = pd.Timestamp("2022-01-01", tz="UTC")
    train_mask = df["time"] < (split_date - pd.Timedelta(days=5))  # 5-day purge gap
    test_mask = df["time"] >= split_date

    print(f"\n[Split Definition]:")
    print(f"  - Training Set:   {df.loc[train_mask, 'time'].iloc[0]} to {df.loc[train_mask, 'time'].iloc[-1]} ({train_mask.sum():,} bars / 8.0 years)")
    print(f"  - Purge Gap:      5 Days (480 bars) to guarantee zero target leakage")
    print(f"  - Blind OOS Test: {df.loc[test_mask, 'time'].iloc[0]} to {df.loc[test_mask, 'time'].iloc[-1]} ({test_mask.sum():,} bars / 4.8 years)")

    print("\n" + "=" * 90)
    print("TRAINING & EVALUATING TIER MODELS ACROSS 2022-2026 BLIND OUT-OF-SAMPLE TEST")
    print("=" * 90)

    # 1. Tier 2 (D1) XGBoost
    print("\n[Tier 2 - D1] Training Daily XGBoost Classifier...")
    d1_df = df.dropna(subset=["target_d1"] + d1_features).copy()
    X_d1_tr = d1_df.loc[d1_df["time"] < (split_date - pd.Timedelta(days=5)), d1_features].values
    y_d1_tr = d1_df.loc[d1_df["time"] < (split_date - pd.Timedelta(days=5)), "target_d1"].values.astype(int)
    X_d1_te = d1_df.loc[d1_df["time"] >= split_date, d1_features].values
    y_d1_te = d1_df.loc[d1_df["time"] >= split_date, "target_d1"].values.astype(int)

    clf_d1 = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42, eval_metric="logloss", n_jobs=-1
    )
    clf_d1.fit(X_d1_tr, y_d1_tr)
    p_d1_te = clf_d1.predict_proba(X_d1_te)[:, 1]
    auc_d1 = roc_auc_score(y_d1_te, p_d1_te)
    acc_d1 = accuracy_score(y_d1_te, (p_d1_te >= 0.50).astype(int))
    brier_d1 = brier_score_loss(y_d1_te, p_d1_te)
    print(f"   ✓ D1 XGBoost (8Y Train -> 4.8Y Blind OOS): ROC-AUC: {auc_d1:.4f} | Accuracy: {acc_d1*100:.2f}% | Brier: {brier_d1:.4f}")

    # 2. Tier 3 (H4) CatBoost
    print("\n[Tier 3 - H4] Training 4-Hour CatBoost Classifier...")
    h4_df = df.dropna(subset=["target_h4"] + h4_features).copy()
    X_h4_tr = h4_df.loc[h4_df["time"] < (split_date - pd.Timedelta(days=5)), h4_features].values
    y_h4_tr = h4_df.loc[h4_df["time"] < (split_date - pd.Timedelta(days=5)), "target_h4"].values.astype(int)
    X_h4_te = h4_df.loc[h4_df["time"] >= split_date, h4_features].values
    y_h4_te = h4_df.loc[h4_df["time"] >= split_date, "target_h4"].values.astype(int)

    clf_h4 = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.03, l2_leaf_reg=4.0, random_seed=42, verbose=0, thread_count=-1
    )
    clf_h4.fit(X_h4_tr, y_h4_tr)
    p_h4_te = clf_h4.predict_proba(X_h4_te)[:, 1]
    auc_h4 = roc_auc_score(y_h4_te, p_h4_te)
    acc_h4 = accuracy_score(y_h4_te, (p_h4_te >= 0.50).astype(int))
    brier_h4 = brier_score_loss(y_h4_te, p_h4_te)
    print(f"   ✓ H4 CatBoost (8Y Train -> 4.8Y Blind OOS): ROC-AUC: {auc_h4:.4f} | Accuracy: {acc_h4*100:.2f}% | Brier: {brier_h4:.4f}")

    # 3. Tier 4 (H1) CatBoost
    print("\n[Tier 4 - H1] Training 1-Hour CatBoost Classifier...")
    h1_df = df.dropna(subset=["target_h1"] + h1_features).copy()
    X_h1_tr = h1_df.loc[h1_df["time"] < (split_date - pd.Timedelta(days=5)), h1_features].values
    y_h1_tr = h1_df.loc[h1_df["time"] < (split_date - pd.Timedelta(days=5)), "target_h1"].values.astype(int)
    X_h1_te = h1_df.loc[h1_df["time"] >= split_date, h1_features].values
    y_h1_te = h1_df.loc[h1_df["time"] >= split_date, "target_h1"].values.astype(int)

    clf_h1 = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.03, l2_leaf_reg=4.0, random_seed=42, verbose=0, thread_count=-1
    )
    clf_h1.fit(X_h1_tr, y_h1_tr)
    p_h1_te = clf_h1.predict_proba(X_h1_te)[:, 1]
    auc_h1 = roc_auc_score(y_h1_te, p_h1_te)
    acc_h1 = accuracy_score(y_h1_te, (p_h1_te >= 0.50).astype(int))
    brier_h1 = brier_score_loss(y_h1_te, p_h1_te)
    print(f"   ✓ H1 CatBoost (8Y Train -> 4.8Y Blind OOS): ROC-AUC: {auc_h1:.4f} | Accuracy: {acc_h1*100:.2f}% | Brier: {brier_h1:.4f}")

    # 4. Tier 5 (M15) CatBoost
    print("\n[Tier 5 - M15] Training 15-Minute CatBoost Classifier...")
    m15_df = df.dropna(subset=["target_m15"] + m15_features).copy()
    X_m15_tr = m15_df.loc[m15_df["time"] < (split_date - pd.Timedelta(days=5)), m15_features].values
    y_m15_tr = m15_df.loc[m15_df["time"] < (split_date - pd.Timedelta(days=5)), "target_m15"].values.astype(int)
    X_m15_te = m15_df.loc[m15_df["time"] >= split_date, m15_features].values
    y_m15_te = m15_df.loc[m15_df["time"] >= split_date, "target_m15"].values.astype(int)

    clf_m15 = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.03, l2_leaf_reg=4.0, random_seed=42, verbose=0, thread_count=-1
    )
    clf_m15.fit(X_m15_tr, y_m15_tr)
    p_m15_te = clf_m15.predict_proba(X_m15_te)[:, 1]
    auc_m15 = roc_auc_score(y_m15_te, p_m15_te)
    acc_m15 = accuracy_score(y_m15_te, (p_m15_te >= 0.50).astype(int))
    brier_m15 = brier_score_loss(y_m15_te, p_m15_te)
    print(f"   ✓ M15 CatBoost (8Y Train -> 4.8Y Blind OOS): ROC-AUC: {auc_m15:.4f} | Accuracy: {acc_m15*100:.2f}% | Brier: {brier_m15:.4f}")

    # Assemble Bundle
    out_bundle_path = PROJECT_ROOT / "research" / "models" / "EURJPY_MTF_5TIER_12Y_models.joblib"
    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "clf_d1": clf_d1,
        "clf_h4": clf_h4,
        "clf_h1": clf_h1,
        "clf_m15": clf_m15,
        "w1_features": w1_features,
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features,
        "symbol": "EURJPY",
        "trained_date": datetime.now(timezone.utc).isoformat(),
        "train_period": "2014-01-01 to 2021-12-31 (8.0 Years)",
        "oos_period": "2022-01-01 to 2026-10-05 (4.8 Years)",
        "oos_metrics": {
            "d1_auc": float(auc_d1),
            "h4_auc": float(auc_h4),
            "h1_auc": float(auc_h1),
            "m15_auc": float(auc_m15),
            "d1_acc": float(acc_d1),
            "h4_acc": float(acc_h4),
            "h1_acc": float(acc_h1),
            "m15_acc": float(acc_m15),
            "d1_brier": float(brier_d1),
            "h4_brier": float(brier_h4),
            "h1_brier": float(brier_h1),
            "m15_brier": float(brier_m15),
        }
    }

    joblib.dump(bundle, out_bundle_path, compress=3)
    elapsed = time.time() - start_t
    print("\n" + "=" * 90)
    print(f"✓ EUR/JPY 12-Year 5-Tier Hybrid Bundle Serialized: {out_bundle_path}")
    print(f"  Total Pipeline Time: {elapsed:.1f}s")
    print("=" * 90)

if __name__ == "__main__":
    main()
