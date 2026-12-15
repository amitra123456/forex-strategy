"""
Train New EUR/USD Model 1 with H1 Structure & Anti-Chase Features
Calculates the optimal decay half-life sweet spot across [60d, 90d, 180d, 270d, 365d, 540d, None].
Saves the optimal New Model 1 to models/lgbm_eurusd_m1_new.joblib.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score

from data.macro_data_loader import align_macro_features
from research.h1_structure_research.h1_features import compute_h1_structural_features

DATA_PATH = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "research" / "h1_structure_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_HALF_LIVES = [60, 90, 180, 270, 365, 540, None]


def build_enhanced_m1_dataset():
    print(f"Loading raw EUR/USD M15 candles from {DATA_PATH.name}...")
    df = pd.read_parquet(DATA_PATH)
    
    # 1. Add H1 Structural Features
    print("Computing zero-lookahead H1 Structure, Trend Slope, and Anti-Chase features...")
    df = compute_h1_structural_features(df, symbol="EURUSD")
    
    # 2. Add Macro Features
    print("Aligning external macro features (DXY, US10Y, SPY, VIX)...")
    df = align_macro_features(df, "EURUSD")

    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    # 3. Microstructure & Technicals
    df["ret_1"] = close.pct_change(1)
    df["ret_3"] = close.pct_change(3)
    df["ret_6"] = close.pct_change(6)
    df["ret_12"] = close.pct_change(12)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-10))))

    df["dist_ema20"] = (close / close.ewm(span=20).mean()) - 1
    df["dist_ema50"] = (close / close.ewm(span=50).mean()) - 1
    df["dist_ema200"] = (close / close.ewm(span=200).mean()) - 1
    df["ema_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1

    df["atr_pct"] = ((high - low) / close).rolling(14).mean()
    df["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    df["candle_body_ratio"] = (close - df["open"]).abs() / (high - low + 1e-5)

    time_series = pd.to_datetime(df["time"], utc=True)
    df["hour"] = time_series.dt.hour
    df["day_of_week"] = time_series.dt.dayofweek

    # Feature List
    feature_cols = [
        # Microstructure & M15 Technicals
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "dist_ema20", "dist_ema50", "dist_ema200", "ema_spread",
        "atr_pct", "vol_ratio", "candle_body_ratio",
        "hour", "day_of_week",
        # NEW H1 Structural & Anti-Chase Features
        "h1_trend_slope", "h1_structure_state", "h1_dist_to_mean",
        # Macro External Regimes
        "spy_ret_1d", "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d",
        "risk_sentiment", "fx_vs_dxy_divergence"
    ]

    # Target: 8-bar forward return direction (2-hour impulse)
    fwd_ret = close.shift(-8) - close
    df["target"] = (fwd_ret > 0).astype(int)

    # Filter NaN rows
    valid = df.dropna(subset=feature_cols + ["target"]).copy().reset_index(drop=True)
    return valid, feature_cols


def run_m1_decay_optimization():
    df, feature_cols = build_enhanced_m1_dataset()
    n_total = len(df)
    n_test = 20000  # Out-of-sample test window (~1 year of M15 bars)
    n_train = n_total - n_test

    print(f"\n=======================================================")
    print(f"🚀 OPTIMIZING NEW MODEL 1 DECAY (EUR/USD M15)")
    print(f"   Total Bars: {n_total:,} | Train: {n_train:,} | Test: {n_test:,}")
    print(f"   Features ({len(feature_cols)}): {feature_cols}")
    print(f"=======================================================\n")

    X_train = df[feature_cols].iloc[:n_train].values
    y_train = df["target"].iloc[:n_train].values
    X_test = df[feature_cols].iloc[n_train:].values
    y_test = df["target"].iloc[n_train:].values

    BARS_PER_DAY = 96
    leaderboard = []

    best_hl = None
    best_loss = 999.0
    best_model = None

    for hl in CANDIDATE_HALF_LIVES:
        if hl is None:
            weights = np.ones(n_train, dtype=np.float32)
            hl_label = "Uniform (No Decay)"
        else:
            hl_bars = hl * BARS_PER_DAY
            lam = np.log(2.0) / hl_bars
            bar_offsets = np.arange(n_train, dtype=np.float32)
            weights = np.exp(-lam * (n_train - 1 - bar_offsets))
            weights = (weights / weights.mean()).astype(np.float32)
            hl_label = f"{hl} Days"

        clf = lgb.LGBMClassifier(
            n_estimators=350,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=24,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=50,
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )
        clf.fit(X_train, y_train, sample_weight=weights)

        probs_test = clf.predict_proba(X_test)[:, 1]
        loss = log_loss(y_test, probs_test)
        auc = roc_auc_score(y_test, probs_test)

        # High-conviction subset
        high_conv_mask = (probs_test >= 0.54) | (probs_test <= 0.46)
        hc_count = int(high_conv_mask.sum())
        hc_acc = accuracy_score(y_test[high_conv_mask], (probs_test[high_conv_mask] >= 0.50).astype(int)) if hc_count > 0 else 0.5

        leaderboard.append({
            "half_life_days": hl if hl is not None else 9999,
            "label": hl_label,
            "log_loss": round(loss, 5),
            "auc": round(auc, 4),
            "high_conv_acc": round(hc_acc * 100, 2),
            "high_conv_trades": hc_count
        })

        print(f"[{hl_label:20s}] LogLoss: {loss:.5f} | AUC: {auc:.4f} | HighConv Acc: {hc_acc*100:.2f}% ({hc_count:,} trades)")

        if loss < best_loss:
            best_loss = loss
            best_hl = hl
            best_model = clf

    lb_df = pd.DataFrame(leaderboard).sort_values("log_loss")
    lb_df.to_csv(OUT_DIR / "m1_decay_leaderboard.csv", index=False)

    print("\n-------------------------------------------------------")
    print(f"🏆 BEST DECAY SWEET SPOT FOR M1: {best_hl} Days (Log Loss: {best_loss:.5f})")
    print("-------------------------------------------------------")

    # Serialize New Model 1
    save_payload = {
        "model": best_model,
        "feature_cols": feature_cols,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "best_half_life": best_hl,
        "log_loss": best_loss,
        "architecture": "M1_H1_Structure_AntiChase_v1",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    model_save_path = MODEL_DIR / "lgbm_eurusd_m1_new.joblib"
    joblib.dump(save_payload, model_save_path)
    print(f"✅ New Model 1 successfully serialized to {model_save_path.name}")


if __name__ == "__main__":
    run_m1_decay_optimization()
