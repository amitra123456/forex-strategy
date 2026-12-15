"""
Institutional Alpha Model Trainer & Decay Optimizer (ANT_FOREX Research)
Trains Model 1 with Next-Gen Alpha Features (H1 Structure, CSI Divergence, Asian Sweeps, Squeeze)
using Triple Barrier Labeling and Sample Weight Exponential Decay.
"""

import sys
import os
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timezone
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score

from research.alpha_feature_redesign.feature_engine import (
    build_nextgen_alpha_feature_dataset,
    get_pip_multiplier
)
from research.alpha_feature_redesign.triple_barrier_labeler import compute_triple_barrier_labels

DATA_DIR = PROJECT_ROOT / "data" / "historical"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_HALF_LIVES = [90, 180, 270, 365, 540, None]


def compute_sample_weights(timestamps: pd.Series, half_life_days: Optional[float]) -> np.ndarray:
    if half_life_days is None:
        return np.ones(len(timestamps))
    ts = pd.to_datetime(timestamps, utc=True)
    max_t = ts.max()
    age_days = (max_t - ts).dt.total_seconds() / 86400.0
    return np.exp(-np.log(2) * age_days / half_life_days).values


def train_nextgen_alpha_model(
    symbol: str = "EURUSD",
    sample_bars: int = 70000,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.8,
    max_hold_bars: int = 12
) -> Dict[str, Any]:
    norm_sym = symbol.replace("_", "").upper()
    print(f"\n{'='*80}")
    print(f"🚀 [ALPHA RETRAIN] Building Next-Gen Institutional Alpha Model for: {norm_sym}")
    print(f"   Architecture: H1 Structure + CSI Flow + Asian Liquidity + Volatility Squeeze")
    print(f"   Labeling: Triple Barrier (TP={tp_atr_mult}x ATR, SL={sl_atr_mult}x ATR, Horizon={max_hold_bars}b)")
    print(f"{'='*80}")

    parquet_path = DATA_DIR / f"{norm_sym}_M15.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing historical data: {parquet_path}")

    raw_df = pd.read_parquet(parquet_path).tail(sample_bars).copy()
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)

    # 1. Engineer Features
    feat_df, feature_cols = build_nextgen_alpha_feature_dataset(raw_df, norm_sym)

    # 2. Compute Triple Barrier Labels
    labeled_df = compute_triple_barrier_labels(
        feat_df,
        symbol=norm_sym,
        tp_atr_mult=tp_atr_mult,
        sl_atr_mult=sl_atr_mult,
        max_hold_bars=max_hold_bars
    )

    valid_mask = labeled_df["target_directional"].notna()
    X = labeled_df.loc[valid_mask, feature_cols].copy()
    y = labeled_df.loc[valid_mask, "target_directional"].astype(int).values
    times = labeled_df.loc[valid_mask, "time"]

    print(f"\n📊 Extracted {len(X):,} labeled samples. Class distribution: {np.mean(y)*100:.1f}% Bullish / {100 - np.mean(y)*100:.1f}% Bearish")
    print(f"   Total Features ({len(feature_cols)}): {feature_cols[:8]}... (and {len(feature_cols)-8} more)")

    # 3. Sweep Decay Half-Lives
    print(f"\n🔬 Evaluating Sample Weight Decay Half-Lives via 5-Fold TimeSeriesSplit...")
    tscv = TimeSeriesSplit(n_splits=5)
    best_hl = None
    best_acc = -1.0
    best_auc = -1.0
    sweep_results = []

    for hl in CANDIDATE_HALF_LIVES:
        cv_accs = []
        cv_aucs = []
        for tr_idx, te_idx in tscv.split(X):
            w_tr = compute_sample_weights(times.iloc[tr_idx], hl)
            clf = lgb.LGBMClassifier(
                n_estimators=180,
                learning_rate=0.03,
                max_depth=5,
                num_leaves=24,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            clf.fit(X.iloc[tr_idx], y[tr_idx], sample_weight=w_tr)
            preds = clf.predict(X.iloc[te_idx])
            probs = clf.predict_proba(X.iloc[te_idx])[:, 1]

            acc = accuracy_score(y[te_idx], preds)
            try:
                auc = roc_auc_score(y[te_idx], probs)
            except Exception:
                auc = 0.50
            cv_accs.append(acc)
            cv_aucs.append(auc)

        mean_acc = np.mean(cv_accs)
        mean_auc = np.mean(cv_aucs)
        hl_label = f"{hl}d" if hl else "None (Uniform)"
        print(f"   • Half-Life: {hl_label:<15} | 5-Fold CV Accuracy: {mean_acc*100:.2f}% | ROC-AUC: {mean_auc:.4f}")
        sweep_results.append({"half_life": hl, "accuracy": mean_acc, "auc": mean_auc})

        if mean_acc > best_acc:
            best_acc = mean_acc
            best_auc = mean_auc
            best_hl = hl

    best_hl_str = f"{best_hl}d" if best_hl else "uniform"
    print(f"\n🏆 Winning Decay Sweet Spot: {best_hl_str} (Accuracy: {best_acc*100:.2f}%, AUC: {best_auc:.4f})")

    # 4. Train Final Model on All Data with Winning Decay
    final_w = compute_sample_weights(times, best_hl)
    final_clf = lgb.LGBMClassifier(
        n_estimators=260,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    final_clf.fit(X, y, sample_weight=final_w)

    # 5. Extract Feature Importance
    importances = final_clf.feature_importances_
    fi_df = pd.DataFrame({"feature": feature_cols, "importance": importances}).sort_values("importance", ascending=False)
    print("\n🌟 Top 10 Most Predictive Features:")
    for _, row in fi_df.head(10).iterrows():
        print(f"   • {row['feature']:<25}: {row['importance']:,} splits")

    # 6. Save Model Artifacts
    artifact_filename = f"lgbm_nextgen_{norm_sym.lower()}_m15_hl{best_hl_str}.joblib"
    out_path = MODEL_DIR / artifact_filename
    payload = {
        "model": final_clf,
        "feature_cols": feature_cols,
        "symbol": norm_sym,
        "timeframe": "M15",
        "half_life": best_hl,
        "cv_accuracy": best_acc,
        "cv_auc": best_auc,
        "top_features": fi_df.head(15).to_dict(orient="records"),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    joblib.dump(payload, out_path)
    print(f"\n💾 Saved Next-Gen Model 1 artifact to: {out_path.name}")
    print("=" * 80 + "\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Next-Gen Alpha Model")
    parser.add_argument("--symbol", type=str, default="EURUSD", help="Currency pair (e.g. EURUSD)")
    parser.add_argument("--bars", type=int, default=70000, help="Number of bars to train")
    args = parser.parse_args()

    train_nextgen_alpha_model(symbol=args.symbol, sample_bars=args.bars)
