"""
TRAIN & DEPLOY: USD/CAD Multi-Timeframe Trend Classifiers (D1 / H4 / H1 / M15)
=============================================================================
Trains 4 causal LightGBM classifiers for USD/CAD on 12.75 years of M15 data:
  1. D1 Trend Classifier: 5-Day Horizon
  2. H4 Tide Classifier: 24-Hour Horizon
  3. H1 Wave Classifier: 6-Hour Horizon
  4. M15 Turn Trigger Classifier: 2-Hour Horizon

Saves bundle to models/live/USDCAD_MTF_models.joblib.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main():
    print("=" * 80)
    print("TRAINING USD/CAD PURE TECHNICAL MULTI-TIMEFRAME (D1 / H4 / H1 / M15) MODELS")
    print("=" * 80)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    print(f"Loading {data_path.name}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    years = df["time"].dt.year.values
    train_mask = (years <= 2021)
    test_mask = (years >= 2022)

    d1_features = [
        'dist_d1_ema50_atr', 'dist_d1_ema200_atr', 'd1_ema_spread_20_50',
        'd1_rsi14', 'd1_ret_5d', 'd1_ret_20d', 'dist_w1_ema50_atr'
    ]
    h4_features = [
        'dist_h4_ema50_atr', 'dist_h4_ema200_atr', 'h4_ema_spread_20_50',
        'h4_rsi14', 'h4_ret_6b', 'dist_d1_ema50_atr', 'dist_w1_ema50_atr'
    ]
    h1_features = [
        'dist_h1_ema50_atr', 'dist_h1_ema200_atr', 'h1_ema_spread_20_50',
        'h1_rsi14', 'h1_ret_4b', 'dist_h4_ema50_atr', 'dist_d1_ema50_atr'
    ]
    m15_features = [
        'dist_ema20_atr', 'dist_ema50_atr', 'dist_ema200_atr', 'ema_spread_20_50',
        'rsi_14', 'atr_ratio', 'candle_body_ratio', 'upper_wick_ratio', 'lower_wick_ratio',
        'close_loc', 'ret_1', 'ret_3', 'ret_5', 'ret_8'
    ]

    models = {}

    configs = [
        ("clf_d1", "target_d1", d1_features, "D1 (Daily) TrendNet"),
        ("clf_h4", "target_h4", h4_features, "H4 (4-Hour) TrendNet"),
        ("clf_h1", "target_h1", h1_features, "H1 (1-Hour) TrendNet"),
        ("clf_m15", "target_m15", m15_features, "M15 TurnNet")
    ]

    for m_name, target_col, feat_list, label in configs:
        print(f"\nTraining {label} on {len(feat_list)} features...")
        X = df[feat_list].fillna(0.0).values
        y = df[target_col].values

        # Remove trailing NaNs from target shift
        valid_mask = ~np.isnan(y)
        tr_m = train_mask & valid_mask
        te_m = test_mask & valid_mask

        X_tr, y_tr = X[tr_m], y[tr_m].astype(int)
        X_te, y_te = X[te_m], y[te_m].astype(int)

        clf = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=24,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            random_state=42,
            verbosity=-1
        )
        clf.fit(X_tr, y_tr)

        preds_te = clf.predict_proba(X_te)[:, 1]
        auc_te = roc_auc_score(y_te, preds_te)
        acc_te = accuracy_score(y_te, (preds_te >= 0.50).astype(int))
        print(f"  ✓ {label} - Blind OOS (2022-2026): AUC = {auc_te:.4f} | Accuracy = {acc_te*100:.1f}%")

        models[m_name] = clf

    # Bundle saving
    out_dir = PROJECT_ROOT / "models" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "USDCAD_MTF_models.joblib"

    # Backup existing if not backed up
    bak_path = out_dir / "USDCAD_MTF_models.joblib.bak_intermarket"
    if out_path.exists() and not bak_path.exists():
        shutil.copyfile(out_path, bak_path)
        print(f"\nBacked up original intermarket bundle to: {bak_path.name}")

    bundle = {
        "clf_d1": models["clf_d1"],
        "clf_h4": models["clf_h4"],
        "clf_h1": models["clf_h1"],
        "clf_m15": models["clf_m15"],
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features,
        "symbol": "USDCAD",
        "description": "USDCAD 12.75Y Pure Technical MTF TrendNet Classifiers (Zero Macro Dependency)"
    }
    joblib.dump(bundle, out_path)
    print(f"\nSaved MTF bundle to: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
