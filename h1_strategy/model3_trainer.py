"""
H1 Strategy Model 3 Trainer (Cross-Asset & Triangular Confluence Gate)
Constructs orthogonal triangular flow and synthetic dollar index dynamics
to train a Confluence Arbiter that vetoes trades moving against macro currency flows.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, log_loss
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

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(H1_DIR) not in sys.path:
    sys.path.insert(0, str(H1_DIR))

from features import build_h1_features
from model2_trainer import extract_meta_features
from data.triangular_features import build_triangular_features

PIP_MULT = 10000.0
SL_ATR_MULT = 3.5
TP_ATR_MULT = 5.0
MAX_HOLD_BARS = 24
SPREAD_PIPS = 1.0


def extract_model3_candidates(
    df: pd.DataFrame,
    m1_probs: np.ndarray,
    m2_probs: np.ndarray,
    meta_cutoff: float = 0.15
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Identifies candidates that satisfy Model 1 directional trigger AND Model 2 quality gate,
    and computes true trade outcome labels.
    """
    high_arr = df["high"].values
    low_arr = df["low"].values
    open_arr = df["open"].values
    close_arr = df["close"].values
    spread = SPREAD_PIPS / PIP_MULT

    prev_close = df["close"].shift(1)
    tr = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())) * PIP_MULT
    atr_arr = tr.ewm(span=14).mean().fillna(15.0).values

    indices = []
    directions = []
    labels = []

    n = len(df)
    for i in range(50, n - MAX_HOLD_BARS - 2):
        p1 = m1_probs[i]
        direction = 1 if p1 >= 0.52 else (-1 if p1 <= 0.48 else 0)
        if direction == 0:
            continue

        # Model 2 Quality Gate
        if m2_probs[i] < meta_cutoff:
            continue

        entry_idx = i + 1
        entry_price = open_arr[entry_idx]
        cur_atr = max(atr_arr[i], 3.0)
        sl_dist = (SL_ATR_MULT * cur_atr) / PIP_MULT
        tp_dist = (TP_ATR_MULT * cur_atr) / PIP_MULT

        if direction == 1:
            sl_price = entry_price - sl_dist - spread
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist + spread
            tp_price = entry_price - tp_dist

        held_bars = MAX_HOLD_BARS
        exit_price = None

        for h in range(1, MAX_HOLD_BARS + 1):
            bar = entry_idx + h
            h_p = high_arr[bar]
            l_p = low_arr[bar]

            if direction == 1:
                if l_p <= sl_price:
                    exit_price = sl_price
                    break
                elif h_p >= tp_price:
                    exit_price = tp_price
                    break
            else:
                if h_p >= sl_price:
                    exit_price = sl_price
                    break
                elif l_p <= tp_price:
                    exit_price = tp_price
                    break
        else:
            exit_price = close_arr[entry_idx + MAX_HOLD_BARS]

        if direction == 1:
            raw_pips = (exit_price - entry_price) * PIP_MULT
        else:
            raw_pips = (entry_price - exit_price) * PIP_MULT

        net_pips = raw_pips - SPREAD_PIPS
        win_label = 1 if net_pips > 0 else 0

        indices.append(i)
        directions.append(direction)
        labels.append(win_label)

    return np.array(indices), np.array(directions), np.array(labels)


def train_model3(X_m3: pd.DataFrame, y_m3: np.ndarray, feature_cols: List[str]) -> Tuple[lgb.LGBMClassifier, Dict[str, Any]]:
    """Trains Model 3 Confluence Gate via 5-Fold TimeSeries CV."""
    print(f"\n========================================================")
    print(f"🔬 [MODEL 3 CONFLUENCE GATE] Training Cross-Asset Flow Arbiter")
    print(f"   Candidate Trades: {len(y_m3):,} | Features: {len(feature_cols)}")
    print(f"   Baseline Win Rate: {y_m3.mean()*100.0:.2f}%")
    print(f"========================================================\n")

    tscv = TimeSeriesSplit(n_splits=5)
    aucs = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X_m3)):
        X_train, y_train = X_m3.iloc[train_idx], y_m3[train_idx]
        X_val, y_val = X_m3.iloc[val_idx], y_m3[val_idx]

        clf = lgb.LGBMClassifier(
            n_estimators=180,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=20,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=-1,
            n_jobs=-1
        )
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1]

        auc = roc_auc_score(y_val, probs)
        aucs.append(auc)
        print(f"   Fold {fold_idx+1}: Confluence ROC-AUC = {auc:.4f}")

    mean_auc = float(np.mean(aucs))
    print(f"\n   -> Mean Confluence ROC-AUC: {mean_auc:.4f}")

    # Train final Model 3
    final_m3_clf = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbosity=-1,
        n_jobs=-1
    )
    final_m3_clf.fit(X_m3, y_m3)

    metrics = {
        "mean_auc": round(mean_auc, 4),
        "fold_aucs": [round(a, 4) for a in aucs],
        "training_candidates": len(y_m3),
        "baseline_win_rate_pct": round(float(y_m3.mean() * 100.0), 2)
    }

    return final_m3_clf, metrics


def main():
    # 1. Load Model 1 and Model 2
    m1_path = MODELS_DIR / "lgbm_model1_h1.joblib"
    m2_path = MODELS_DIR / "lgbm_model2_h1.joblib"

    if not m1_path.exists() or not m2_path.exists():
        raise FileNotFoundError("Model 1 or Model 2 not found. Run previous trainers first.")

    m1_payload = joblib.load(m1_path)
    m2_payload = joblib.load(m2_path)

    m1_model = m1_payload["model"]
    m1_cols = m1_payload["feature_cols"]
    m2_model = m2_payload["model"]
    m2_cols = m2_payload["feature_cols"]

    # 2. Load H1 Dataset
    parquet_path = DATA_DIR / "EURUSD_H1.parquet"
    df = pd.read_parquet(parquet_path)

    # 3. Generate Model 1 and Model 2 Probabilities
    X_primary, _ = build_h1_features(df, include_macro=True)
    m1_probs = m1_model.predict_proba(X_primary[m1_cols])[:, 1]

    meta_df, _ = extract_meta_features(df, m1_probs, X_primary)
    m2_probs = m2_model.predict_proba(meta_df[m2_cols])[:, 1]

    # 4. Extract Approved Candidates
    indices, directions, labels = extract_model3_candidates(df, m1_probs, m2_probs, meta_cutoff=0.15)

    # 5. Build Triangular & Cross-Asset Features
    tri_df, tri_cols = build_triangular_features(df, symbol="EURUSD", timeframe="H1")

    X_m3 = tri_df.iloc[indices].copy()
    X_m3["trade_direction"] = directions
    feature_cols = tri_cols + ["trade_direction"]
    X_m3 = X_m3[feature_cols].fillna(0.0).reset_index(drop=True)

    # 6. Train Model 3
    m3_model, metrics = train_model3(X_m3, labels, feature_cols)

    # 7. Save Model 3 Artifact
    m3_path = MODELS_DIR / "lgbm_model3_h1.joblib"
    m3_payload = {
        "model": m3_model,
        "feature_cols": feature_cols,
        "symbol": "EURUSD",
        "timeframe": "H1",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "metrics": metrics
    }
    joblib.dump(m3_payload, m3_path)
    print(f"💾 Saved Champion Model 3 to: {m3_path}")

    with open(RESULTS_DIR / "model3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"📊 Saved Model 3 metrics to: {RESULTS_DIR / 'model3_metrics.json'}")


if __name__ == "__main__":
    main()
