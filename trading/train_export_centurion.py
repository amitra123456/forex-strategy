"""
Centurion Alpha (CFM-100) Production Model Trainer & Exporter
Trains the 12 dual-headed LightGBM models for the 6 core pairs:
AUDJPY, GBPJPY, USDCAD, AUDUSD, GBPUSD, EURUSD
Saves model artifacts and calibrated thresholds to trading/centurion_models/
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.new_100pips_system.data_harness import load_pair_data, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.atr_adaptive_engine import engineer_features, generate_triple_barrier_labels

MODEL_DIR = PROJECT_ROOT / "trading" / "centurion_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PAIRS_CONFIG = {
    "AUDJPY": {"magic": 999010, "tp_mult": 1.3, "sl_mult": 1.0, "pct_cutoff": 98.5},
    "GBPJPY": {"magic": 999020, "tp_mult": 1.3, "sl_mult": 1.0, "pct_cutoff": 98.5},
    "USDCAD": {"magic": 999030, "tp_mult": 1.3, "sl_mult": 1.0, "pct_cutoff": 98.5},
    "AUDUSD": {"magic": 999040, "tp_mult": 1.3, "sl_mult": 1.0, "pct_cutoff": 98.5},
    "GBPUSD": {"magic": 999050, "tp_mult": 1.3, "sl_mult": 1.0, "pct_cutoff": 98.5},
    "EURUSD": {"magic": 999060, "tp_mult": 1.3, "sl_mult": 1.0, "pct_cutoff": 98.5},
}


def train_and_export():
    print("=" * 80)
    print("TRAINING & EXPORTING CENTURION ALPHA PRODUCTION MODELS (6 PAIRS)")
    print("=" * 80)

    metadata = {}

    for sym, cfg in PAIRS_CONFIG.items():
        print(f"\nTraining dedicated models for {sym}...")
        df = load_pair_data(sym, "M15")
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
        atr_p = float(df["atr_pips"].mean())

        sl_pips = round(atr_p * cfg["sl_mult"], 1)
        tp_pips = round(atr_p * cfg["tp_mult"], 1)

        X_df = engineer_features(df, sym)
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_pips, sl_pips=sl_pips, max_hold_bars=16)

        X = X_df.values
        feature_names = list(X_df.columns)

        # 1. Train Long Model
        clf_long = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1, n_jobs=-1
        )
        clf_long.fit(X, y_l)
        p_l = clf_long.predict_proba(X)[:, 1]
        th_long = float(np.percentile(p_l, cfg["pct_cutoff"]))

        # 2. Train Short Model
        clf_short = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1, n_jobs=-1
        )
        clf_short.fit(X, y_s)
        p_s = clf_short.predict_proba(X)[:, 1]
        th_short = float(np.percentile(p_s, cfg["pct_cutoff"]))

        # Save model binaries
        long_model_path = MODEL_DIR / f"{sym}_long.joblib"
        short_model_path = MODEL_DIR / f"{sym}_short.joblib"
        joblib.dump(clf_long, long_model_path)
        joblib.dump(clf_short, short_model_path)

        metadata[sym] = {
            "magic": cfg["magic"],
            "tp_pips": tp_pips,
            "sl_pips": sl_pips,
            "tp_mult": cfg["tp_mult"],
            "sl_mult": cfg["sl_mult"],
            "threshold_long": th_long,
            "threshold_short": th_short,
            "pct_cutoff": cfg["pct_cutoff"],
            "pip_mult": pip_m,
            "spread_pips": spread,
            "m15_atr_mean": round(atr_p, 2),
            "feature_names": feature_names,
        }
        print(f"  [OK] {sym} -> TP: {tp_pips}p, SL: {sl_pips}p | Thresh Long: {th_long:.3f}, Short: {th_short:.3f}")
        print(f"       Saved: {long_model_path.name}, {short_model_path.name}")

    meta_file = MODEL_DIR / "centurion_metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"\nSaved metadata configuration to {meta_file}")
    print("=" * 80)
    print("TRAINING & EXPORT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    train_and_export()
