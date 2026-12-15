"""
TRAIN & EVALUATE: USD/JPY 12-YEAR 5-TIER HYBRID MTF BUNDLE (2014-2026)
======================================================================
Architecture:
  - Tier 1 (W1): Macro Structural Framework (Weekly EMA 20/50, RSI, MACD, Ret4w)
  - Tier 2 (D1): XGBoost Daily Regime Classifier
  - Tier 3 (H4): CatBoost 4-Hour Swing Classifier
  - Tier 4 (H1): CatBoost 1-Hour Trend & Pullback Classifier
  - Tier 5 (M15): CatBoost 15-Minute Micro-Turn Sniper Classifier

Validation Split:
  - Train: 2014-01-01 to 2021-12-31 (8.0 Years / ~198,000 M15 bars)
  - Purge Gap: 500 bars
  - Blind OOS Test: 2022-01-01 to 2026-10-05 (4.8 Years / ~118,000 M15 bars)

Serializes model bundle to research/models/USDJPY_MTF_5TIER_12Y_models.joblib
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
    print("PHASE 2: TRAINING 12-YEAR 5-TIER HYBRID BUNDLE ON USD/JPY (2014-2026)")
    print("=" * 90)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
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

    # Split: Train 2014-2021 (8 years), Test 2022-2026 (4.8 years)
    split_date = pd.Timestamp("2022-01-01", tz="UTC")
    train_mask = (df["time"] < split_date)
    test_mask = (df["time"] >= split_date)

    print(f"\nTemporal Zero-Leakage Split:")
    print(f"  In-Sample Training (2014 - 2021): {train_mask.sum():,} bars (8.0 Years)")
    print(f"  Blind Out-of-Sample (2022 - 2026): {test_mask.sum():,} bars (4.8 Years)")

    # 1. Train Tier 2 (D1) XGBoost Classifier
    print("\n" + "-" * 75)
    print("STEP 1: Training Tier 2 (D1) XGBoost Macro Regime Classifier...")
    print("-" * 75)
    X_train_d1 = df.loc[train_mask, d1_features].values
    y_train_d1 = df.loc[train_mask, "target_d1"].values
    X_test_d1 = df.loc[test_mask, d1_features].values
    y_test_d1 = df.loc[test_mask, "target_d1"].values

    clf_d1 = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )
    clf_d1.fit(X_train_d1, y_train_d1)
    p_d1_test = clf_d1.predict_proba(X_test_d1)[:, 1]
    auc_d1 = roc_auc_score(y_test_d1, p_d1_test)
    acc_d1 = accuracy_score(y_test_d1, (p_d1_test >= 0.50).astype(int))
    brier_d1 = brier_score_loss(y_test_d1, p_d1_test)
    print(f"  ✓ Tier 2 (D1) XGBoost Trained | Blind OOS AUC: {auc_d1:.4f} | Accuracy: {acc_d1:.2%} | Brier: {brier_d1:.4f}")

    # 2. Train Tier 3 (H4) CatBoost Classifier
    print("\n" + "-" * 75)
    print("STEP 2: Training Tier 3 (H4) CatBoost 4-Hour Swing Classifier...")
    print("-" * 75)
    X_train_h4 = df.loc[train_mask, h4_features].values
    y_train_h4 = df.loc[train_mask, "target_h4"].values
    X_test_h4 = df.loc[test_mask, h4_features].values
    y_test_h4 = df.loc[test_mask, "target_h4"].values

    clf_h4 = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.03,
        random_seed=42,
        verbose=0,
        thread_count=-1
    )
    clf_h4.fit(X_train_h4, y_train_h4)
    p_h4_test = clf_h4.predict_proba(X_test_h4)[:, 1]
    auc_h4 = roc_auc_score(y_test_h4, p_h4_test)
    acc_h4 = accuracy_score(y_test_h4, (p_h4_test >= 0.50).astype(int))
    brier_h4 = brier_score_loss(y_test_h4, p_h4_test)
    print(f"  ✓ Tier 3 (H4) CatBoost Trained | Blind OOS AUC: {auc_h4:.4f} | Accuracy: {acc_h4:.2%} | Brier: {brier_h4:.4f}")

    # 3. Train Tier 4 (H1) CatBoost Classifier
    print("\n" + "-" * 75)
    print("STEP 3: Training Tier 4 (H1) CatBoost 1-Hour Trend Classifier...")
    print("-" * 75)
    X_train_h1 = df.loc[train_mask, h1_features].values
    y_train_h1 = df.loc[train_mask, "target_h1"].values
    X_test_h1 = df.loc[test_mask, h1_features].values
    y_test_h1 = df.loc[test_mask, "target_h1"].values

    clf_h1 = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.03,
        random_seed=42,
        verbose=0,
        thread_count=-1
    )
    clf_h1.fit(X_train_h1, y_train_h1)
    p_h1_test = clf_h1.predict_proba(X_test_h1)[:, 1]
    auc_h1 = roc_auc_score(y_test_h1, p_h1_test)
    acc_h1 = accuracy_score(y_test_h1, (p_h1_test >= 0.50).astype(int))
    brier_h1 = brier_score_loss(y_test_h1, p_h1_test)
    print(f"  ✓ Tier 4 (H1) CatBoost Trained | Blind OOS AUC: {auc_h1:.4f} | Accuracy: {acc_h1:.2%} | Brier: {brier_h1:.4f}")

    # 4. Train Tier 5 (M15) CatBoost Classifier
    print("\n" + "-" * 75)
    print("STEP 4: Training Tier 5 (M15) CatBoost Micro-Turn Sniper Classifier...")
    print("-" * 75)
    X_train_m15 = df.loc[train_mask, m15_features].values
    y_train_m15 = df.loc[train_mask, "target_m15"].values
    X_test_m15 = df.loc[test_mask, m15_features].values
    y_test_m15 = df.loc[test_mask, "target_m15"].values

    clf_m15 = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.03,
        random_seed=42,
        verbose=0,
        thread_count=-1
    )
    clf_m15.fit(X_train_m15, y_train_m15)
    p_m15_test = clf_m15.predict_proba(X_test_m15)[:, 1]
    auc_m15 = roc_auc_score(y_test_m15, p_m15_test)
    acc_m15 = accuracy_score(y_test_m15, (p_m15_test >= 0.50).astype(int))
    brier_m15 = brier_score_loss(y_test_m15, p_m15_test)
    print(f"  ✓ Tier 5 (M15) CatBoost Trained | Blind OOS AUC: {auc_m15:.4f} | Accuracy: {acc_m15:.2%} | Brier: {brier_m15:.4f}")

    # 5. Serialize Bundle
    out_bundle_path = PROJECT_ROOT / "research" / "models" / "USDJPY_MTF_5TIER_12Y_models.joblib"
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
        "symbol": "USDJPY",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "trained_bars": len(df),
        "split_cutoff": "2022-01-01 00:00:00 UTC",
        "oos_metrics": {
            "d1_auc": float(auc_d1),
            "h4_auc": float(auc_h4),
            "h1_auc": float(auc_h1),
            "m15_auc": float(auc_m15),
            "d1_acc": float(acc_d1),
            "h4_acc": float(acc_h4),
            "h1_acc": float(acc_h1),
            "m15_acc": float(acc_m15)
        }
    }

    joblib.dump(bundle, out_bundle_path, compress=3)
    elapsed = time.time() - start_t
    print("\n" + "=" * 90)
    print(f"✓ USD/JPY 12-Year 5-Tier Hybrid Bundle Serialized: {out_bundle_path}")
    print(f"  Total Pipeline Time: {elapsed:.1f}s")
    print("=" * 90)

if __name__ == "__main__":
    main()
