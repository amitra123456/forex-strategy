"""
H1 Strategy Model 2 Trainer (Meta-Gate Quality Classifier)
Simulates Model 1 trade setups across historical H1 candles with institutional
3.5x ATR SL / 5.0x ATR TP risk guards and trains a calibrated classifier
to estimate the true probability of trade success: P(Success).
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
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
import joblib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
H1_DIR = Path(__file__).resolve().parent
DATA_DIR = H1_DIR / "data"
MODELS_DIR = H1_DIR / "models"
RESULTS_DIR = H1_DIR / "results"

if str(H1_DIR) not in sys.path:
    sys.path.insert(0, str(H1_DIR))

from features import build_h1_features

PIP_MULT = 10000.0
SL_ATR_MULT = 3.5
TP_ATR_MULT = 5.0
MAX_HOLD_BARS = 24  # 24-hour max trade horizon
SPREAD_PIPS = 1.0


def extract_meta_features(df: pd.DataFrame, m1_probs: np.ndarray, primary_feat: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extracts strictly orthogonal execution & quality features for Model 2 (Option A).
    ZERO directional overlap with Model 1 (no DXY, no EMAs, no RSI, no price returns).
    """
    meta = pd.DataFrame(index=df.index)

    # 1. Primary Model 1 Conviction Signals
    meta["m1_prob"] = m1_probs
    meta["m1_conviction"] = np.abs(m1_probs - 0.5)

    # 2. Orthogonal Microstructure & Execution Environment
    orthogonal_cols = [
        # Volatility Regime & Compression
        "atr_pct", "vol_ratio", "bb_bandwidth",
        # Candle Anatomy & Rejection Exhaustion
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
        # Session Liquidity Windows & Cyclicality
        "hour_sin", "hour_cos", "day_of_week",
        "is_london", "is_ny", "is_overlap", "is_asian",
        # Systemic Market Stress & Fragility (Non-directional)
        "vix_diff_1d", "us10y_diff_1d", "risk_sentiment"
    ]
    for c in orthogonal_cols:
        if c in primary_feat.columns:
            meta[c] = primary_feat[c]

    meta.fillna(0.0, inplace=True)
    return meta, [c for c in meta.columns]


def generate_trade_outcome_dataset(
    df: pd.DataFrame,
    m1_probs: np.ndarray,
    meta_df: pd.DataFrame,
    meta_cols: List[str]
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Simulates trades triggered by Model 1 directional conviction and
    labels outcomes: 1 = Hit TP or Net Win, 0 = Hit SL or Loss.
    """
    print(f"\n========================================================")
    print(f"🔬 [MODEL 2 META-GATE] Simulating Model 1 Historical Setups for Training")
    print(f"   SL: {SL_ATR_MULT}x ATR | TP: {TP_ATR_MULT}x ATR | Max Hold: {MAX_HOLD_BARS}h | Spread: {SPREAD_PIPS}p")
    print(f"========================================================")

    high_arr = df["high"].values
    low_arr = df["low"].values
    open_arr = df["open"].values
    close_arr = df["close"].values
    time_arr = df["time"].values
    spread = SPREAD_PIPS / PIP_MULT

    # ATR array
    prev_close = df["close"].shift(1)
    tr = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())) * PIP_MULT
    atr_arr = tr.ewm(span=14).mean().fillna(15.0).values

    meta_X_rows = []
    meta_y_vals = []
    trade_records = []

    n = len(df)
    for i in range(50, n - MAX_HOLD_BARS - 2):
        p1 = m1_probs[i]
        direction = 0
        if p1 >= 0.52:
            direction = 1
        elif p1 <= 0.48:
            direction = -1

        if direction == 0:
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
        exit_reason = "Max-Hold Time"

        for h in range(1, MAX_HOLD_BARS + 1):
            bar = entry_idx + h
            h_p = high_arr[bar]
            l_p = low_arr[bar]

            if direction == 1:
                if l_p <= sl_price:
                    exit_price = sl_price
                    exit_reason = "Stop-Loss"
                    held_bars = h
                    break
                elif h_p >= tp_price:
                    exit_price = tp_price
                    exit_reason = "Take-Profit"
                    held_bars = h
                    break
            else:
                if h_p >= sl_price:
                    exit_price = sl_price
                    exit_reason = "Stop-Loss"
                    held_bars = h
                    break
                elif l_p <= tp_price:
                    exit_price = tp_price
                    exit_reason = "Take-Profit"
                    held_bars = h
                    break
        else:
            exit_price = close_arr[entry_idx + MAX_HOLD_BARS]

        if direction == 1:
            raw_pips = (exit_price - entry_price) * PIP_MULT
        else:
            raw_pips = (entry_price - exit_price) * PIP_MULT

        net_pips = raw_pips - SPREAD_PIPS
        win_label = 1 if net_pips > 0 else 0

        meta_X_rows.append(meta_df.iloc[i][meta_cols].values)
        meta_y_vals.append(win_label)

        trade_records.append({
            "time": time_arr[entry_idx],
            "direction": "BUY" if direction == 1 else "SELL",
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pips": round(net_pips, 1),
            "win": win_label,
            "reason": exit_reason,
            "held_bars": held_bars
        })

    meta_X = pd.DataFrame(meta_X_rows, columns=meta_cols)
    meta_y = np.array(meta_y_vals, dtype=int)
    trades_df = pd.DataFrame(trade_records)

    base_wr = (meta_y.sum() / len(meta_y) * 100.0) if len(meta_y) > 0 else 0.0
    print(f"   Total Setups Simulated: {len(meta_y):,}")
    print(f"   Baseline Win Rate:      {base_wr:.2f}% ({meta_y.sum():,} Wins / {len(meta_y) - meta_y.sum():,} Losses)")
    print(f"========================================================\n")

    return meta_X, meta_y, trades_df


def train_meta_model(meta_X: pd.DataFrame, meta_y: np.ndarray, meta_cols: List[str]) -> Tuple[lgb.LGBMClassifier, Dict[str, Any]]:
    """Trains Model 2 Meta-Gate Classifier using 5-Fold TimeSeries CV."""
    print(f"🧠 Training Model 2 (Meta-Gate Classifier) via 5-Fold TimeSeries CV...")
    tscv = TimeSeriesSplit(n_splits=5)
    aucs = []
    briers = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(meta_X)):
        X_train, y_train = meta_X.iloc[train_idx], meta_y[train_idx]
        X_val, y_val = meta_X.iloc[val_idx], meta_y[val_idx]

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
        brier = brier_score_loss(y_val, probs)
        aucs.append(auc)
        briers.append(brier)
        print(f"   Fold {fold_idx+1}: ROC-AUC = {auc:.4f} | Brier = {brier:.4f}")

    mean_auc = float(np.mean(aucs))
    mean_brier = float(np.mean(briers))
    print(f"\n   -> Mean Meta-Gate ROC-AUC: {mean_auc:.4f} | Mean Brier Score: {mean_brier:.4f}")

    # Train final Model 2 on full set
    final_meta_clf = lgb.LGBMClassifier(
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
    final_meta_clf.fit(meta_X, meta_y)

    metrics = {
        "mean_auc": round(mean_auc, 4),
        "mean_brier": round(mean_brier, 4),
        "fold_aucs": [round(a, 4) for a in aucs],
        "training_setups": len(meta_y),
        "baseline_win_rate_pct": round(float(meta_y.mean() * 100.0), 2)
    }

    return final_meta_clf, metrics


def main():
    # 1. Load Model 1
    m1_path = MODELS_DIR / "lgbm_model1_h1.joblib"
    if not m1_path.exists():
        raise FileNotFoundError(f"Model 1 not found at {m1_path}. Run model1_trainer.py first.")

    m1_payload = joblib.load(m1_path)
    m1_model = m1_payload["model"]
    m1_cols = m1_payload["feature_cols"]

    # 2. Load Data
    parquet_path = DATA_DIR / "EURUSD_H1.parquet"
    df = pd.read_parquet(parquet_path)

    # 3. Generate Primary Features & Model 1 Probs
    X_primary, _ = build_h1_features(df, include_macro=True)
    m1_probs = m1_model.predict_proba(X_primary[m1_cols])[:, 1]

    # 4. Extract Meta Features
    meta_df, meta_cols = extract_meta_features(df, m1_probs, X_primary)

    # 5. Generate Trade Outcome Dataset
    meta_X, meta_y, trades_df = generate_trade_outcome_dataset(df, m1_probs, meta_df, meta_cols)

    # 6. Train Meta Model
    meta_model, metrics = train_meta_model(meta_X, meta_y, meta_cols)

    # 7. Save Model 2 Artifact
    m2_path = MODELS_DIR / "lgbm_model2_h1.joblib"
    m2_payload = {
        "model": meta_model,
        "feature_cols": meta_cols,
        "symbol": "EURUSD",
        "timeframe": "H1",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "metrics": metrics,
        "sl_atr_mult": SL_ATR_MULT,
        "tp_atr_mult": TP_ATR_MULT,
        "max_hold_bars": MAX_HOLD_BARS
    }
    joblib.dump(m2_payload, m2_path)
    print(f"💾 Saved Champion Model 2 to: {m2_path}")

    # Save metrics JSON
    with open(RESULTS_DIR / "model2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"📊 Saved Model 2 metrics to: {RESULTS_DIR / 'model2_metrics.json'}")


if __name__ == "__main__":
    main()
