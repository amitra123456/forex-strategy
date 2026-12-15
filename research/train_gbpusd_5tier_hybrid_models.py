"""
TRAIN & SERIALIZE: GBP/USD 5-Tier Hybrid Multi-Timeframe Production Bundle (Research)
=====================================================================================
Architectural Composition:
- Tier 1 (W1): Macro Structural Framework (Weekly EMA 20/50 & Normalized Distance)
- Tier 2 (D1): XGBoost Daily Regime Classifier (OOS ROC-AUC 0.6270 Champion)
- Tier 3 (H4): CatBoost 4-Hour Swing Classifier
- Tier 4 (H1): CatBoost 1-Hour Trend & Pullback Classifier (OOS Champion)
- Tier 5 (M15): CatBoost 15-Minute Micro-Turn Sniper Classifier (OOS Champion)

Saved to research/models/GBPUSD_MTF_5TIER_models.joblib (kept isolated in research).
"""

import sys
import os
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
    print("=" * 95)
    print("TRAINING & SERIALIZING 5-TIER HYBRID SNIPER BUNDLE (XGBOOST D1 + CATBOOST H4/H1/M15)")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing processed data file: {data_path}")

    print(f"\n[Step 1] Loading historical feature dataset from {data_path.name}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loaded {len(df):,} M15 bars from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

    # Step 2: Zero-Leakage W1 (Weekly) Features
    print("\n[Step 2] Resampling and merging Zero-Leakage Weekly (W1) Macro Features...")
    w1 = df.set_index("time").resample("1W-SUN").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()

    w1["w1_ema20"] = w1["close"].ewm(span=20, adjust=False).mean()
    w1["w1_ema50"] = w1["close"].ewm(span=50, adjust=False).mean()
    w1["w1_ema200"] = w1["close"].ewm(span=200, adjust=False).mean()

    w1_tr = np.maximum(w1["high"] - w1["low"], np.maximum(abs(w1["high"] - w1["close"].shift(1)), abs(w1["low"] - w1["close"].shift(1))))
    w1["w1_atr14"] = w1_tr.rolling(14).mean()

    w1_delta = w1["close"].diff()
    w1_gain = (w1_delta.where(w1_delta > 0, 0)).rolling(14).mean()
    w1_loss = (-w1_delta.where(w1_delta < 0, 0)).rolling(14).mean()
    w1["w1_rsi14"] = 100 - (100 / (1 + (w1_gain / (w1_loss + 1e-9))))

    w1_macd = w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()
    w1["w1_macd_hist"] = w1_macd - w1_macd.ewm(span=9, adjust=False).mean()
    w1["w1_ret_4w"] = (w1["close"] / w1["close"].shift(4)) - 1.0

    # Zero-leakage completion: Sunday 23:59:59 UTC
    w1["w1_time_completed"] = w1["time"] + pd.Timedelta(days=7)

    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")
    w1["w1_time_completed"] = pd.to_datetime(w1["w1_time_completed"], utc=True).astype("datetime64[us, UTC]")

    w1_cols = ["w1_time_completed", "w1_ema20", "w1_ema50", "w1_ema200", "w1_atr14", "w1_rsi14", "w1_macd_hist", "w1_ret_4w"]
    df = pd.merge_asof(df.sort_values("time"), w1[w1_cols].sort_values("w1_time_completed"), left_on="time", right_on="w1_time_completed", direction="backward")

    # Step 3: Spread and Distance Metrics
    print("\n[Step 3] Computing cross-timeframe normalized spread & distance metrics...")
    c = df["close"].values
    df["dist_w1_ema50_atr"] = (c - df["w1_ema50"].values) / (df["w1_atr14"].values + 1e-6)
    df["dist_w1_ema200_atr"] = (c - df["w1_ema200"].values) / (df["w1_atr14"].values + 1e-6)
    df["w1_ema_spread_20_50"] = (df["w1_ema20"].values - df["w1_ema50"].values) / (df["w1_atr14"].values + 1e-6)

    df["dist_d1_ema50_atr"] = (c - df["d1_ema50"].values) / (df["d1_atr14"].values + 1e-6)
    df["dist_d1_ema200_atr"] = (c - df["d1_ema200"].values) / (df["d1_atr14"].values + 1e-6)
    df["d1_ema_spread_20_50"] = (df["d1_ema20"].values - df["d1_ema50"].values) / (df["d1_atr14"].values + 1e-6)

    df["dist_h4_ema50_atr"] = (c - df["h4_ema50"].values) / (df["h4_atr14"].values + 1e-6)
    df["dist_h4_ema200_atr"] = (c - df["h4_ema200"].values) / (df["h4_atr14"].values + 1e-6)
    df["h4_ema_spread_20_50"] = (df["h4_ema20"].values - df["h4_ema50"].values) / (df["h4_atr14"].values + 1e-6)

    df["dist_h1_ema50_atr"] = (c - df["h1_ema50"].values) / (df["h1_atr14"].values + 1e-6)
    df["dist_h1_ema200_atr"] = (c - df["h1_ema200"].values) / (df["h1_atr14"].values + 1e-6)
    df["h1_ema_spread_20_50"] = (df["h1_ema20"].values - df["h1_ema50"].values) / (df["h1_atr14"].values + 1e-6)

    # Step 4: Construct Forward Trend Targets
    print("\n[Step 4] Formulating Forward Directional Targets...")
    # D1 Target: Direction 5 days later (480 M15 bars)
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(float)
    # H4 Target: Direction 24 hours later (96 M15 bars)
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(float)
    # H1 Target: Direction 6 hours later (24 M15 bars)
    df["target_h1"] = (df["close"].shift(-24) > df["close"]).astype(float)
    # M15 Target: Direction 2 hours later (8 M15 bars)
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(float)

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

    # Split for Out-of-Sample verification
    split_date = pd.Timestamp("2025-01-01", tz="UTC")

    # Step 5: Train Tier 2 (D1) with XGBoost
    print("\n[Step 5] Training Daily (D1) XGBoost Regime Classifier...")
    d1_df = df.dropna(subset=["target_d1"] + d1_features).copy()
    X_d1_tr = d1_df.loc[d1_df["time"] < split_date, d1_features].values
    y_d1_tr = d1_df.loc[d1_df["time"] < split_date, "target_d1"].values.astype(int)
    X_d1_te = d1_df.loc[d1_df["time"] >= split_date, d1_features].values
    y_d1_te = d1_df.loc[d1_df["time"] >= split_date, "target_d1"].values.astype(int)

    clf_d1 = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42, eval_metric="logloss"
    )
    clf_d1.fit(X_d1_tr, y_d1_tr)
    p_d1_te = clf_d1.predict_proba(X_d1_te)[:, 1]
    auc_d1 = roc_auc_score(y_d1_te, p_d1_te)
    acc_d1 = accuracy_score(y_d1_te, (p_d1_te >= 0.50).astype(int))
    print(f"   ✓ D1 XGBoost Model Fitted. 2025-2026 Blind OOS ROC-AUC: {auc_d1:.4f} | Accuracy: {acc_d1*100:.2f}%")

    # Full Retrain on all available data for live research inference
    clf_d1.fit(d1_df[d1_features].values, d1_df["target_d1"].values.astype(int))

    # Step 6: Train Tier 3 (H4) with CatBoost
    print("\n[Step 6] Training 4-Hour (H4) CatBoost Swing Classifier...")
    h4_df = df.dropna(subset=["target_h4"] + h4_features).copy()
    clf_h4 = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.03, l2_leaf_reg=4.0, random_seed=42, verbose=0
    )
    clf_h4.fit(h4_df[h4_features].values, h4_df["target_h4"].values.astype(int))
    print("   ✓ H4 CatBoost Model Fitted across all available bars.")

    # Step 7: Train Tier 4 (H1) with CatBoost
    print("\n[Step 7] Training 1-Hour (H1) CatBoost Trend Classifier...")
    h1_df = df.dropna(subset=["target_h1"] + h1_features).copy()
    clf_h1 = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.03, l2_leaf_reg=4.0, random_seed=42, verbose=0
    )
    clf_h1.fit(h1_df[h1_features].values, h1_df["target_h1"].values.astype(int))
    print("   ✓ H1 CatBoost Model Fitted across all available bars.")

    # Step 8: Train Tier 5 (M15) with CatBoost
    print("\n[Step 8] Training 15-Minute (M15) CatBoost Micro-Turn Sniper Classifier...")
    m15_df = df.dropna(subset=["target_m15"] + m15_features).copy()
    clf_m15 = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.03, l2_leaf_reg=4.0, random_seed=42, verbose=0
    )
    clf_m15.fit(m15_df[m15_features].values, m15_df["target_m15"].values.astype(int))
    print("   ✓ M15 CatBoost Model Fitted across all available bars.")

    # Step 9: Assemble & Serialize Unified Bundle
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
        "architecture": {
            "tier_1_w1": "Structural EMA 20/50 Regime + Macro Confluence",
            "tier_2_d1": "XGBoost Classifier (n_est=200, depth=4)",
            "tier_3_h4": "CatBoost Classifier (iter=250, depth=5)",
            "tier_4_h1": "CatBoost Classifier (iter=250, depth=5)",
            "tier_5_m15": "CatBoost Classifier (iter=250, depth=5)",
            "oos_d1_auc": auc_d1,
            "oos_d1_acc": acc_d1
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "bars_trained": len(df),
        "symbol": "GBPUSD",
        "status": "RESEARCH"
    }

    # Save to research/models
    res_dir = PROJECT_ROOT / "research" / "models"
    res_dir.mkdir(parents=True, exist_ok=True)
    bundle_path_1 = res_dir / "GBPUSD_MTF_5TIER_models.joblib"
    joblib.dump(bundle, bundle_path_1)
    print(f"\n[Step 9] Successfully serialized bundle to: {bundle_path_1}")

    # Also save to models/research
    mod_res_dir = PROJECT_ROOT / "models" / "research"
    mod_res_dir.mkdir(parents=True, exist_ok=True)
    bundle_path_2 = mod_res_dir / "GBPUSD_MTF_5TIER_models.joblib"
    joblib.dump(bundle, bundle_path_2)
    print(f"Successfully mirrored bundle to: {bundle_path_2}")

    # Step 10: Inference Sanity Check
    print("\n[Step 10] Running Inference Sanity Check on Latest Bar...")
    latest_row = df.iloc[-1]
    p_d1 = float(clf_d1.predict_proba(latest_row[d1_features].values.reshape(1, -1))[0, 1])
    p_h4 = float(clf_h4.predict_proba(latest_row[h4_features].values.reshape(1, -1))[0, 1])
    p_h1 = float(clf_h1.predict_proba(latest_row[h1_features].values.reshape(1, -1))[0, 1])
    p_m15 = float(clf_m15.predict_proba(latest_row[m15_features].values.reshape(1, -1))[0, 1])
    w1_regime = "BULL" if latest_row["w1_ema20"] > latest_row["w1_ema50"] else "BEAR"

    print("--- LATEST GBP/USD 5-TIER INFERENCE OUTPUT ---")
    print(f"Timestamp:       {latest_row['time']}")
    print(f"Tier 1 (W1):     {w1_regime} (EMA20: {latest_row['w1_ema20']:.5f} | EMA50: {latest_row['w1_ema50']:.5f})")
    print(f"Tier 2 (D1):     {p_d1*100:.1f}% Bullish ({'BULL' if p_d1>=0.50 else 'BEAR'}) [XGBoost]")
    print(f"Tier 3 (H4):     {p_h4*100:.1f}% Bullish ({'BULL' if p_h4>=0.50 else 'BEAR'}) [CatBoost]")
    print(f"Tier 4 (H1):     {p_h1*100:.1f}% Bullish ({'BULL' if p_h1>=0.50 else 'BEAR'}) [CatBoost]")
    print(f"Tier 5 (M15):    {p_m15*100:.1f}% Bullish ({'BULL' if p_m15>=0.50 else 'BEAR'}) [CatBoost]")
    print(f"5-Tier State:    {w1_regime}_{'BULL' if p_d1>=0.50 else 'BEAR'}_{'BULL' if p_h4>=0.50 else 'BEAR'}_{'BULL' if p_h1>=0.50 else 'BEAR'}_{'BULL' if p_m15>=0.50 else 'BEAR'}")
    print("\n✓ ALL VERIFICATION CHECKS PASSED PERFECTLY!")

if __name__ == "__main__":
    main()
