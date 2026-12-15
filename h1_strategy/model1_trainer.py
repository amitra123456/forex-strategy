"""
H1 Strategy Model 1 Trainer (Directional LightGBM with Exponential Decay)
Grid searches candidate half-lives across 5-fold TimeSeries cross-validation
to identify the optimal exponential decay sweet spot on 1-Hour candles.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
import joblib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
H1_DIR = Path(__file__).resolve().parent
DATA_DIR = H1_DIR / "data"
MODELS_DIR = H1_DIR / "models"
RESULTS_DIR = H1_DIR / "results"

for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

from features import build_h1_features

CANDIDATE_HALF_LIVES = [60, 90, 120, 180, 270, 365, 540, 730, 1080, None]
FORWARD_HORIZON_BARS = 4  # 4-hour forward drift


def compute_fold_sample_weights(timestamps: pd.Series, half_life_days: Optional[float], fold_end_ts: pd.Timestamp) -> np.ndarray:
    """Computes exponential decay weights relative to a specific fold's training end."""
    if half_life_days is None:
        return np.ones(len(timestamps), dtype=np.float32)
    age_days = (fold_end_ts - timestamps).dt.total_seconds().values / 86400.0
    age_days = np.maximum(0.0, age_days)
    weights = np.exp(-np.log(2.0) * age_days / float(half_life_days))
    return np.asarray(weights, dtype=np.float32)


def run_half_life_grid_search(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_cols: List[str],
    n_splits: int = 5
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Executes 5-fold TimeSeries CV across all candidate half-lives."""
    print(f"\n========================================================")
    print(f"🔬 [MODEL 1 DECAY OPTIMIZATION] Grid Search Across {len(CANDIDATE_HALF_LIVES)} Half-Life Configurations")
    print(f"   Dataset Size: {len(X):,} bars | Features: {len(feature_cols)} | Folds: {n_splits}")
    print(f"   Candidates: {[f'{hl}d' if hl else 'Uniform' for hl in CANDIDATE_HALF_LIVES]}")
    print(f"========================================================\n")

    tscv = TimeSeriesSplit(n_splits=n_splits)
    results = {}
    timestamps = pd.to_datetime(df["time"], utc=True)

    for hl in CANDIDATE_HALF_LIVES:
        hl_label = f"{hl}d" if hl is not None else "uniform"
        fold_aucs = []
        fold_losses = []
        fold_accs = []

        start_t = time.time()
        for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, y_train = X.iloc[train_idx], y[train_idx]
            X_val, y_val = X.iloc[val_idx], y[val_idx]
            
            fold_end_ts = timestamps.iloc[train_idx[-1]]
            sample_weights = compute_fold_sample_weights(timestamps.iloc[train_idx], hl, fold_end_ts)

            # Fast LightGBM Classifier
            clf = lgb.LGBMClassifier(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=5,
                num_leaves=24,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbosity=-1,
                n_jobs=-1
            )
            clf.fit(X_train, y_train, sample_weight=sample_weights)

            val_preds_prob = clf.predict_proba(X_val)[:, 1]
            val_preds_class = (val_preds_prob >= 0.5).astype(int)

            fold_aucs.append(roc_auc_score(y_val, val_preds_prob))
            fold_losses.append(log_loss(y_val, val_preds_prob))
            fold_accs.append(accuracy_score(y_val, val_preds_class))

        mean_auc = float(np.mean(fold_aucs))
        mean_loss = float(np.mean(fold_losses))
        mean_acc = float(np.mean(fold_accs))
        elapsed = time.time() - start_t

        results[hl_label] = {
            "half_life_days": hl,
            "mean_auc": round(mean_auc, 4),
            "mean_logloss": round(mean_loss, 4),
            "mean_accuracy_pct": round(mean_acc * 100.0, 2),
            "fold_aucs": [round(a, 4) for a in fold_aucs],
            "elapsed_s": round(elapsed, 2)
        }

        print(f"   [{hl_label:>8}] AUC: {mean_auc:.4f} | LogLoss: {mean_loss:.4f} | Acc: {mean_acc*100.0:.2f}% | Time: {elapsed:.1f}s")

    # Select best half-life prioritizing Out-of-Sample ROC-AUC, then LogLoss
    sorted_candidates = sorted(results.items(), key=lambda kv: (-kv[1]["mean_auc"], kv[1]["mean_logloss"]))
    best_label, best_stats = sorted_candidates[0]
    best_hl = best_stats["half_life_days"]

    print(f"\n========================================================")
    print(f"🏆 [DECAY SWEET SPOT IDENTIFIED]")
    print(f"   Optimal Half-Life: {best_label.upper()} (AUC: {best_stats['mean_auc']:.4f}, Acc: {best_stats['mean_accuracy_pct']}%)")
    print(f"========================================================\n")

    return results, best_hl


def train_champion_model1(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_cols: List[str],
    best_hl: Optional[int]
) -> Path:
    """Trains final champion Model 1 on the full dataset with the winning half-life."""
    hl_label = f"{best_hl}d" if best_hl is not None else "uniform"
    print(f"🚀 Training Final Champion Model 1 using Half-Life: {hl_label.upper()}...")

    timestamps = pd.to_datetime(df["time"], utc=True)
    latest_ts = timestamps.max()
    final_weights = compute_fold_sample_weights(timestamps, best_hl, latest_ts)

    champion_lgb = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        max_depth=6,
        num_leaves=31,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbosity=-1,
        n_jobs=-1
    )
    champion_lgb.fit(X, y, sample_weight=final_weights)

    # Save artifact
    model_path = MODELS_DIR / "lgbm_model1_h1.joblib"
    payload = {
        "model": champion_lgb,
        "feature_cols": feature_cols,
        "symbol": "EURUSD",
        "timeframe": "H1",
        "best_half_life_days": best_hl,
        "forward_horizon_bars": FORWARD_HORIZON_BARS,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "training_bars": len(X),
        "start_date": str(timestamps.min()),
        "end_date": str(timestamps.max())
    }
    joblib.dump(payload, model_path)
    print(f"💾 Saved Champion Model 1 to: {model_path}")
    return model_path


def main():
    parquet_path = DATA_DIR / "EURUSD_H1.parquet"
    if not parquet_path.exists():
        print(f"❌ Dataset not found at {parquet_path}. Running data pipeline first...")
        from data_pipeline import download_max_h1_data
        download_max_h1_data()

    print(f"📖 Loading {parquet_path.name}...")
    df = pd.read_parquet(parquet_path)
    print(f"   Loaded {len(df):,} H1 candles.")

    # Target: 4-Hour forward drift
    fwd_ret = df["close"].shift(-FORWARD_HORIZON_BARS) - df["close"]
    y_raw = (fwd_ret > 0).astype(int).values

    # Feature Engineering
    X_raw, feature_cols = build_h1_features(df, include_macro=True)

    # Valid mask (drop warm-up bars and end forecast horizon)
    valid_mask = (~np.isnan(fwd_ret)) & (np.arange(len(df)) >= 50)
    X = X_raw[valid_mask].reset_index(drop=True)
    y = y_raw[valid_mask]
    df_valid = df[valid_mask].reset_index(drop=True)

    # Run Grid Search
    grid_results, best_hl = run_half_life_grid_search(df_valid, X, y, feature_cols, n_splits=5)

    # Save Grid Search Results
    grid_file = RESULTS_DIR / "model1_half_life_grid.json"
    with open(grid_file, "w", encoding="utf-8") as f:
        json.dump(grid_results, f, indent=2)
    print(f"📊 Saved grid search telemetry to: {grid_file}")

    # Train Champion Model
    train_champion_model1(df_valid, X, y, feature_cols, best_hl)


if __name__ == "__main__":
    main()
