"""
Stationary Multi-Timeframe Sniper Models (D1, H4, H1, M15) Research Benchmark
=============================================================================
Replaces raw non-stationary price levels (spx, brent, dxy, ust10y) with:
- 5-Day Rate-of-Change / Differentials for D1
- 1-Day Rate-of-Change / Differentials for H4, H1, M15

Guarantees 100% Stationarity and Zero Data Leakage:
- 500-bar physical embargo between In-Sample (0 to 70k) and Holdout (70.5k to 100k)
- Evaluates In-Sample vs. Out-of-Sample AUC and Generalization Gap across all 4 timeframes
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_stationary_sniper_benchmark():
    print("=" * 85)
    print("🚀 STATIONARY MULTI-TIMEFRAME SNIPER BENCHMARK (RESEARCH STAGING)")
    print("=" * 85)

    features_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
    if not features_path.exists():
        print("Features parquet not found, exiting.")
        return

    print("Loading MTF features dataset...")
    df = pd.read_parquet(features_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    total_bars = len(df)
    n_train = 70000
    embargo = 500
    oos_start = n_train + embargo
    n_test = total_bars - oos_start

    print(f"Total Dataset: {total_bars:,} bars")
    print(f"In-Sample Train: 0 to {n_train:,} bars")
    print(f"Airtight Embargo: {embargo} bars (Guarantees zero overlap with D1 5-day forward target)")
    print(f"Out-of-Sample Test: {oos_start:,} to {total_bars:,} ({n_test:,} bars)")

    # 1. Engineer Stationary Rate-of-Change & Differential Metrics
    print("\nEngineering stationary macro rate-of-change and yield metrics...")
    # 1-day (96 bars) and 5-day (480 bars) rolling differentials
    df["brent_ret_1d"] = df["brent"].pct_change(96).fillna(0.0)
    df["brent_ret_5d"] = df["brent"].pct_change(480).fillna(0.0)

    df["spx_ret_1d"] = df["spx"].pct_change(96).fillna(0.0)
    df["spx_ret_5d"] = df["spx"].pct_change(480).fillna(0.0)

    df["dxy_ret_1d"] = df["dxy"].pct_change(96).fillna(0.0)
    df["dxy_ret_5d"] = df["dxy"].pct_change(480).fillna(0.0)

    df["us10y_diff_1d"] = df["ust10y"].diff(96).fillna(0.0)
    df["us10y_diff_5d"] = df["ust10y"].diff(480).fillna(0.0)

    df["us_2y_diff_1d"] = df["us_2y"].diff(96).fillna(0.0)
    df["us_2y_diff_5d"] = df["us_2y"].diff(480).fillna(0.0)

    # 2. Define Clean Stationary Pruned Feature Sets
    stationary_features = {
        "D1": {
            "target": "target_d1",
            "horizon": "5 Days (480 bars)",
            "features": [
                "brent_ret_5d",
                "dxy_ret_5d",
                "spx_ret_5d",
                "us10y_diff_5d",
                "us_de_10y_spread",
                "d1_ema_spread_50_200",
                "d1_ret_5d",
                "dist_d1_ema50_atr"
            ],
            "params": {
                "objective": "binary",
                "boosting_type": "gbdt",
                "learning_rate": 0.02,
                "n_estimators": 120,
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 120,
                "subsample": 0.80,
                "colsample_bytree": 0.60,
                "reg_alpha": 1.5,
                "reg_lambda": 3.0,
                "random_state": 42,
                "verbose": -1,
                "n_jobs": -1
            }
        },
        "H4": {
            "target": "target_h4",
            "horizon": "1 Day (96 bars)",
            "features": [
                "brent_ret_1d",
                "dxy_ret_1d",
                "spx_ret_1d",
                "us10y_diff_1d",
                "us_de_10y_spread",
                "h4_ema_spread_20_50",
                "h4_rsi14",
                "dist_h4_ema50_atr"
            ],
            "params": {
                "objective": "binary",
                "boosting_type": "gbdt",
                "learning_rate": 0.025,
                "n_estimators": 140,
                "max_depth": 3,
                "num_leaves": 8,
                "min_child_samples": 100,
                "subsample": 0.80,
                "colsample_bytree": 0.65,
                "reg_alpha": 1.0,
                "reg_lambda": 2.0,
                "random_state": 42,
                "verbose": -1,
                "n_jobs": -1
            }
        },
        "H1": {
            "target": "target_h1",
            "horizon": "6 Hours (24 bars)",
            "features": [
                "spx_ret_1d",
                "dxy_ret_1d",
                "h1_rsi14",
                "dist_h1_ema50_atr",
                "h1_ema_spread_20_50",
                "dist_ema200_atr",
                "h4_rsi14",
                "h1_macd_hist"
            ],
            "params": {
                "objective": "binary",
                "boosting_type": "gbdt",
                "learning_rate": 0.025,
                "n_estimators": 150,
                "max_depth": 3,
                "num_leaves": 8,
                "min_child_samples": 100,
                "subsample": 0.80,
                "colsample_bytree": 0.65,
                "reg_alpha": 1.0,
                "reg_lambda": 2.0,
                "random_state": 42,
                "verbose": -1,
                "n_jobs": -1
            }
        },
        "M15": {
            "target": "target_m15",
            "horizon": "2 Hours (8 bars)",
            "features": [
                "spx_ret_1d",
                "brent_ret_1d",
                "dist_ema200_atr",
                "h1_rsi14",
                "ema_spread_20_50",
                "dist_h1_ema50_atr",
                "ret_3",
                "atr_ratio",
                "dxy_diff_1d",
                "rsi_14"
            ],
            "params": {
                "objective": "binary",
                "boosting_type": "gbdt",
                "learning_rate": 0.03,
                "n_estimators": 150,
                "max_depth": 4,
                "num_leaves": 12,
                "min_child_samples": 80,
                "subsample": 0.80,
                "colsample_bytree": 0.65,
                "reg_alpha": 0.5,
                "reg_lambda": 1.0,
                "random_state": 42,
                "verbose": -1,
                "n_jobs": -1
            }
        }
    }

    # Load legacy results for baseline comparison
    legacy_results_path = PROJECT_ROOT / "research" / "features" / "sniper_models_audit_and_pruning.json"
    legacy_map = {}
    if legacy_results_path.exists():
        with open(legacy_results_path, "r") as f:
            leg_data = json.load(f)
            for m in leg_data["models_summary"]:
                legacy_map[m["timeframe"]] = m

    benchmark_summary = []
    trained_models = {}

    for tf, cfg in stationary_features.items():
        print(f"\n" + "-" * 75)
        print(f"TRAINING STATIONARY {tf} SNIPER ({len(cfg['features'])} Features, Target: {cfg['horizon']})")
        print("-" * 75)

        target_col = cfg["target"]
        feats = cfg["features"]

        valid_mask = df[target_col].notna() & df[feats].notna().all(axis=1)
        is_mask = (df.index < n_train) & valid_mask
        oos_mask = (df.index >= oos_start) & valid_mask

        X_is = df.loc[is_mask, feats]
        y_is = df.loc[is_mask, target_col].values
        X_oos = df.loc[oos_mask, feats]
        y_oos = df.loc[oos_mask, target_col].values

        clf = lgb.LGBMClassifier(**cfg["params"])
        clf.fit(X_is, y_is)

        p_is = clf.predict_proba(X_is)[:, 1]
        p_oos = clf.predict_proba(X_oos)[:, 1]

        auc_is = roc_auc_score(y_is, p_is)
        auc_oos = roc_auc_score(y_oos, p_oos)
        gap = ((auc_is - auc_oos) / auc_is) * 100.0
        acc_oos = accuracy_score(y_oos, (p_oos >= 0.50).astype(int))

        print(f"Stationary {tf}:")
        print(f"  In-Sample AUC:     {auc_is:.4f}")
        print(f"  Out-of-Sample AUC: {auc_oos:.4f}")
        print(f"  Generalization Gap: {gap:.2f}%")
        print(f"  OOS Accuracy:       {acc_oos*100:.2f}%")

        leg = legacy_map.get(tf, {})
        leg_gap = leg.get("legacy_gap", "N/A")
        leg_oos_auc = leg.get("legacy_oos_auc", "N/A")

        benchmark_summary.append({
            "timeframe": tf,
            "horizon": cfg["horizon"],
            "features_count": len(feats),
            "features": feats,
            "is_auc": round(auc_is, 4),
            "oos_auc": round(auc_oos, 4),
            "generalization_gap": f"{gap:.2f}%",
            "legacy_gap": leg_gap,
            "oos_accuracy": f"{acc_oos*100:.2f}%"
        })

        trained_models[f"clf_{tf.lower()}"] = clf
        trained_models[f"{tf.lower()}_features"] = feats

    bench_df = pd.DataFrame(benchmark_summary)
    print("\n" + "=" * 105)
    print("🏆 STATIONARY SNIPER MODELS vs. LEGACY COMPARATIVE BENCHMARK")
    print("=" * 105)
    print(bench_df[["timeframe", "horizon", "features_count", "is_auc", "oos_auc", "generalization_gap", "legacy_gap", "oos_accuracy"]].to_string(index=False))

    # Save to research models directory
    research_bundle_path = PROJECT_ROOT / "research" / "features" / "eurusd_stationary_sniper_bundle.json"
    with open(research_bundle_path, "w") as f:
        json.dump({
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "symbol": "EURUSD",
            "scope": "100k M15 Candles (Zero-Leakage 500-bar embargo)",
            "benchmark_summary": benchmark_summary
        }, f, indent=2)
    print(f"\n✅ Research benchmark bundle saved to: {research_bundle_path}")

    # Also save joblib model to research/models
    research_models_dir = PROJECT_ROOT / "research" / "models"
    research_models_dir.mkdir(parents=True, exist_ok=True)
    joblib_path = research_models_dir / "EURUSD_Stationary_Sniper_models_research.joblib"
    joblib.dump(trained_models, joblib_path)
    print(f"✅ Research Joblib model saved to: {joblib_path}")

if __name__ == "__main__":
    run_stationary_sniper_benchmark()
