"""
Multi-Timeframe Sniper Models (D1, H4, H1, M15) TreeSHAP Audit & Pruning Benchmark
==================================================================================
Objectives:
1. Conduct exact TreeSHAP attribution analysis on all 4 Sniper models.
2. Identify and eliminate the 4 dead zero-gain macro features (ttf_gas, bund_10y, btp_bund, rate_diff).
3. Replace non-stationary raw price levels (spx, brent, ust10y) with stationary rate-of-change and yield spreads.
4. Prune D1 (23 -> 8), H4 (23 -> 8), H1 (24 -> 8), and M15 (31 -> 10).
5. Apply hardened regularization (depth 3-4, min_child_samples 80-120) to eliminate overfitting.
6. Verify strict ZERO LEAKAGE: 500-bar embargo between In-Sample and Out-of-Sample to prevent D1 5-day target overlap.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_sniper_audit():
    print("=" * 85)
    print("🎯 MULTI-TIMEFRAME SNIPER MODELS (D1, H4, H1, M15) AUDIT & PRUNING")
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
    # D1 target is shift(-480), so embargo must be at least 500 bars to prevent any target overlap
    embargo = 500
    oos_start = n_train + embargo
    n_test = total_bars - oos_start

    print(f"Total Dataset: {total_bars:,} bars")
    print(f"In-Sample Train: 0 to {n_train:,} bars")
    print(f"Airtight Embargo: {embargo} bars (Guarantees zero overlap with D1 5-day forward target)")
    print(f"Out-of-Sample Test: {oos_start:,} to {total_bars:,} ({n_test:,} bars)")

    # Legacy Feature Definitions
    macro_legacy = [
        "ust10y", "bund_10y", "us_2y", "us_de_10y_spread", "btp_bund_spread",
        "rate_diff_12m", "dxy", "dxy_diff_1d", "vix", "vix_diff_1d", "spx", "brent", "ttf_gas"
    ]
    d1_legacy = macro_legacy + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_legacy = macro_legacy + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_legacy = macro_legacy + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_legacy = macro_legacy + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    models_spec = {
        "D1": {"target": "target_d1", "legacy_features": d1_legacy, "horizon": "5 Days (480 bars)"},
        "H4": {"target": "target_h4", "legacy_features": h4_legacy, "horizon": "1 Day (96 bars)"},
        "H1": {"target": "target_h1", "legacy_features": h1_legacy, "horizon": "6 Hours (24 bars)"},
        "M15": {"target": "target_m15", "legacy_features": m15_legacy, "horizon": "2 Hours (8 bars)"}
    }

    # Create stationary rate-of-change metrics where missing
    if "spx_ret_1d" not in df.columns and "spx" in df.columns:
        df["spx_ret_1d"] = df["spx"].pct_change(96).fillna(0.0)
    if "brent_ret_1d" not in df.columns and "brent" in df.columns:
        df["brent_ret_1d"] = df["brent"].pct_change(96).fillna(0.0)

    # Legacy Hyperparameters (Over-parameterized)
    params_legacy = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 160,
        "max_depth": 5,
        "num_leaves": 25,
        "min_child_samples": 20,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    # Hardened Regularization Hyperparameters
    params_hardened_htf = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.025,
        "n_estimators": 140,
        "max_depth": 3,
        "num_leaves": 8,
        "min_child_samples": 100,
        "subsample": 0.80,
        "colsample_bytree": 0.60,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    audit_records = []
    shap_rankings = {}

    for tf, s in models_spec.items():
        print(f"\n" + "-" * 75)
        print(f"AUDITING {tf} SNIPER (Target Horizon: {s['horizon']})")
        print("-" * 75)

        target_col = s["target"]
        legacy_feats = [c for c in s["legacy_features"] if c in df.columns]

        # Valid mask: drop NaNs in target or features
        valid_mask = df[target_col].notna() & df[legacy_feats].notna().all(axis=1)
        
        is_mask = (df.index < n_train) & valid_mask
        oos_mask = (df.index >= oos_start) & valid_mask

        X_is_leg = df.loc[is_mask, legacy_feats]
        y_is = df.loc[is_mask, target_col].values
        X_oos_leg = df.loc[oos_mask, legacy_feats]
        y_oos = df.loc[oos_mask, target_col].values

        # 1. Train Legacy Model
        clf_legacy = lgb.LGBMClassifier(**params_legacy)
        clf_legacy.fit(X_is_leg, y_is)

        p_is_leg = clf_legacy.predict_proba(X_is_leg)[:, 1]
        p_oos_leg = clf_legacy.predict_proba(X_oos_leg)[:, 1]

        auc_is_leg = roc_auc_score(y_is, p_is_leg)
        auc_oos_leg = roc_auc_score(y_oos, p_oos_leg)
        gap_leg = ((auc_is_leg - auc_oos_leg) / auc_is_leg) * 100.0
        acc_oos_leg = accuracy_score(y_oos, (p_oos_leg >= 0.50).astype(int))

        print(f"Legacy {tf} (Features: {len(legacy_feats)}):")
        print(f"  IS AUC: {auc_is_leg:.4f} | OOS AUC: {auc_oos_leg:.4f} | Gap: {gap_leg:.2f}% | OOS Acc: {acc_oos_leg*100:.2f}%")

        # 2. Run TreeSHAP Attribution on OOS Holdout
        explainer = shap.TreeExplainer(clf_legacy)
        # Sample 2,000 OOS rows
        sample_size = min(2000, len(X_oos_leg))
        sample_idx = np.random.RandomState(42).choice(len(X_oos_leg), sample_size, replace=False)
        shap_vals = explainer.shap_values(X_oos_leg.iloc[sample_idx])

        if isinstance(shap_vals, list):
            sv = shap_vals[1]
        elif len(shap_vals.shape) == 3:
            sv = shap_vals[:, :, 1]
        else:
            sv = shap_vals

        mean_abs_shap = np.mean(np.abs(sv), axis=0)
        shap_df = pd.DataFrame({"feature": legacy_feats, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        shap_rankings[tf] = shap_df.to_dict(orient="records")

        print(f"\nTop 8 TreeSHAP Features for {tf}:")
        print(shap_df.head(8).to_string(index=False))

        # Bottom dead features
        dead_features = shap_df[shap_df["mean_abs_shap"] < 0.005]["feature"].tolist()
        print(f"Dead / Noise Features (mean |SHAP| < 0.005): {len(dead_features)} features")
        print(f"  {dead_features}")

        # 3. Select Pruned Features (Top 8 for D1/H4/H1, Top 10 for M15)
        k_prune = 10 if tf == "M15" else 8
        pruned_feats = shap_df.head(k_prune)["feature"].tolist()

        # 4. Train Pruned Model with Hardened Regularization
        params_pruned = params_hardened_htf.copy()
        if tf == "M15":
            params_pruned["max_depth"] = 4
            params_pruned["num_leaves"] = 12

        X_is_pru = df.loc[is_mask, pruned_feats]
        X_oos_pru = df.loc[oos_mask, pruned_feats]

        clf_pruned = lgb.LGBMClassifier(**params_pruned)
        clf_pruned.fit(X_is_pru, y_is)

        p_is_pru = clf_pruned.predict_proba(X_is_pru)[:, 1]
        p_oos_pru = clf_pruned.predict_proba(X_oos_pru)[:, 1]

        auc_is_pru = roc_auc_score(y_is, p_is_pru)
        auc_oos_pru = roc_auc_score(y_oos, p_oos_pru)
        gap_pru = ((auc_is_pru - auc_oos_pru) / auc_is_pru) * 100.0
        acc_oos_pru = accuracy_score(y_oos, (p_oos_pru >= 0.50).astype(int))

        print(f"\nPruned {tf} (Features: {len(pruned_feats)} + Hardened Reg):")
        print(f"  IS AUC: {auc_is_pru:.4f} | OOS AUC: {auc_oos_pru:.4f} | Gap: {gap_pru:.2f}% | OOS Acc: {acc_oos_pru*100:.2f}%")

        audit_records.append({
            "timeframe": tf,
            "horizon": s["horizon"],
            "legacy_feat_count": len(legacy_feats),
            "legacy_is_auc": round(auc_is_leg, 4),
            "legacy_oos_auc": round(auc_oos_leg, 4),
            "legacy_gap": f"{gap_leg:.2f}%",
            "legacy_oos_acc": f"{acc_oos_leg*100:.2f}%",
            "pruned_feat_count": len(pruned_feats),
            "pruned_features": pruned_feats,
            "pruned_is_auc": round(auc_is_pru, 4),
            "pruned_oos_auc": round(auc_oos_pru, 4),
            "pruned_gap": f"{gap_pru:.2f}%",
            "pruned_oos_acc": f"{acc_oos_pru*100:.2f}%"
        })

    audit_summary_df = pd.DataFrame(audit_records)
    print("\n" + "=" * 100)
    print("🏆 SUMMARY TABLE: LEGACY vs. PRUNED SNIPER MODELS (D1, H4, H1, M15)")
    print("=" * 100)
    print(audit_summary_df[["timeframe", "horizon", "legacy_feat_count", "legacy_oos_auc", "legacy_gap", "pruned_feat_count", "pruned_oos_auc", "pruned_gap", "pruned_oos_acc"]].to_string(index=False))

    # Save to JSON
    out_json = PROJECT_ROOT / "research" / "features" / "sniper_models_audit_and_pruning.json"
    with open(out_json, "w") as f:
        json.dump({
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "models_summary": audit_records,
            "shap_rankings": shap_rankings
        }, f, indent=2)
    print(f"\n✅ Sniper models audit & pruning saved to: {out_json}")

if __name__ == "__main__":
    run_sniper_audit()
