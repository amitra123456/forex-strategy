"""
Production-Grade Causal Training Pipeline for EUR/USD (ANT_FOREX Research)
Uses research/causal_feature_pipeline.py to guarantee 100% causal consistency
between training and inference.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

from config.pairs import get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.data_loader import compute_atr
from models.train_pair_ecosystem import compute_sample_weights
from analysis.simulation_engine import run_forex_simulation
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    CAUSAL_M1_COLS,
    CAUSAL_M3_COLS
)

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train_causal_eurusd():
    print("=" * 85)
    print("🚀 TRAINING 100% CAUSAL RESEARCH MODELS FOR EUR/USD (ZERO LOOKAHEAD)")
    print("=" * 85)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Data
    parquet_path = root_dir / "data" / "historical" / f"{symbol}_M15.parquet"
    raw_df = pd.read_parquet(parquet_path)
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)
    n_bars = len(raw_df)
    split_idx = int(n_bars * 0.80)

    print(f"Loaded {n_bars:,} bars ({raw_df['time'].min().strftime('%Y-%m-%d')} to {raw_df['time'].max().strftime('%Y-%m-%d')})")
    print(f"Train Set: {split_idx:,} bars | Strict Holdout Test Set: {n_bars - split_idx:,} bars (~1 full calendar year)")

    # 2. Extract Causal M1 Features
    print("\nExtracting Causal M1 Features (28 features, strict 1d lagged macro, +1h H1 shift)...")
    feat_df = extract_causal_m1_features(raw_df, symbol)
    print(f"Features: {list(feat_df.columns)}")

    # Target: 8-bar forward return
    horizon_m1 = 8
    fwd_ret = raw_df["close"].shift(-horizon_m1) - raw_df["close"]
    y_m1 = (fwd_ret > 0).astype(int).values

    # Train / Test masks
    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon_m1)) & ~np.isnan(fwd_ret)

    # 540-day exponential decay weights
    w_all = compute_sample_weights(raw_df["time"], 540.0)
    w_train = w_all[train_mask]

    X_tr = feat_df.iloc[train_mask]
    y_tr = y_m1[train_mask]
    X_te = feat_df.iloc[test_mask]
    y_te = y_m1[test_mask]

    # Train Model 1
    dtrain_m1 = lgb.Dataset(X_tr, label=y_tr, weight=w_train)
    params_m1 = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 28,
        "max_depth": 5,
        "min_child_samples": 45,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m1 = lgb.train(params_m1, dtrain_m1, num_boost_round=180)

    # Evaluate Model 1 OOS
    p_m1_test = booster_m1.predict(X_te)
    m1_auc = roc_auc_score(y_te, p_m1_test)
    hc_mask = (p_m1_test >= 0.54) | (p_m1_test <= 0.46)
    hc_acc = accuracy_score(y_te[hc_mask], (p_m1_test[hc_mask] >= 0.50).astype(int)) if np.sum(hc_mask) > 0 else 0.5
    print(f"\n📊 Model 1 Out-of-Sample Edge (Strict Zero Lookahead):")
    print(f"   OOS AUC: {m1_auc:.4f} | Accuracy (P>=0.54 or <=0.46): {hc_acc*100:.2f}% (Coverage: {np.mean(hc_mask)*100:.1f}%, N={np.sum(hc_mask):,})")

    # Generate full dataset M1 predictions
    p_m1_all = booster_m1.predict(feat_df)

    # --------------------------------------------------------------------------
    # 3. GENERATE TRIPLE BARRIER EPISODES FOR MODEL 3 GATE
    # --------------------------------------------------------------------------
    print("\nGenerating Triple-Barrier Episodes for Model 3 Gate...")
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    close_arr = raw_df["close"].values
    high_arr = raw_df["high"].values
    low_arr = raw_df["low"].values
    atr_arr = compute_atr(raw_df, pip_mult, 14).values

    # Pre-extract M3 feature matrices for Long and Short
    print("Pre-computing directional M3 orthogonal matrices...")
    m3_feat_long = extract_causal_m3_features(raw_df, symbol, p_m1_all, direction=1)
    m3_feat_short = extract_causal_m3_features(raw_df, symbol, p_m1_all, direction=-1)

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(100, split_idx - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.54: d = 1
        elif p <= 0.46: d = -1
        else: continue

        c_atr = max(atr_arr[i], 3.0)
        entry_p = close_arr[i]
        sl_d = (sl_atr_mult * c_atr + sl_buffer) / pip_mult
        tp_d = (tp_atr_mult * c_atr) / pip_mult

        sl_p = entry_p - sl_d if d == 1 else entry_p + sl_d
        tp_p = entry_p + tp_d if d == 1 else entry_p - tp_d

        win = 0
        hit = False
        for h in range(1, horizon_m3 + 1):
            bh, bl = high_arr[i + h], low_arr[i + h]
            if d == 1:
                if bl <= sl_p: win = 0; hit = True; break
                elif bh >= tp_p: win = 1; hit = True; break
            else:
                if bh >= sl_p: win = 0; hit = True; break
                elif bl <= tp_p: win = 1; hit = True; break
        if not hit:
            final_c = close_arr[i + horizon_m3]
            pnl = (final_c - entry_p) * pip_mult if d == 1 else (entry_p - final_c) * pip_mult
            win = 1 if pnl > 0 else 0

        trade_idx.append(i)
        trade_lbls.append(win)
        trade_dirs.append(d)

    print(f"Generated {len(trade_lbls):,} training episodes (Base M1 Win Rate: {np.mean(trade_lbls)*100:.1f}%)")

    # Build M3 training rows
    t_idx = np.array(trade_idx)
    dirs = np.array(trade_dirs)
    
    rows_m3 = []
    for idx_val, d_val in zip(t_idx, dirs):
        if d_val == 1:
            rows_m3.append(m3_feat_long.iloc[idx_val])
        else:
            rows_m3.append(m3_feat_short.iloc[idx_val])
    
    X_m3_tr = pd.DataFrame(rows_m3, columns=CAUSAL_M3_COLS)
    y_m3_tr = np.array(trade_lbls)

    # Decay weights for M3
    w_m3_tr = w_all[t_idx]

    dtrain_m3 = lgb.Dataset(X_m3_tr, label=y_m3_tr, weight=w_m3_tr)
    params_m3 = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 20,
        "max_depth": 4,
        "min_child_samples": 40,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m3 = lgb.train(params_m3, dtrain_m3, num_boost_round=150)

    # 4. Save Research Models
    m1_payload = {
        "model": booster_m1,
        "feature_cols": CAUSAL_M1_COLS,
        "symbol": symbol,
        "timeframe": "M15",
        "timeframe_tag": "15min",
        "best_half_life": 540,
        "best_half_life_str": "540d",
        "half_life_tag": "hl540d",
        "architecture_version": "v4_perfect_causal_m1",
        "trained_bars": int(np.sum(train_mask)),
        "high_conviction_acc": hc_acc * 100.0,
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m3_payload = {
        "model": booster_m3,
        "feature_cols": CAUSAL_M3_COLS,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v4_perfect_causal_m3",
        "trained_bars": len(trade_lbls),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }

    joblib.dump(m1_payload, MODELS_DIR / f"lgbm_m1_{symbol.lower()}_research.joblib")
    joblib.dump(m3_payload, MODELS_DIR / f"lgbm_model3_{symbol.lower()}_research.joblib")
    joblib.dump(m1_payload, RESEARCH_MODELS_DIR / f"lgbm_m1_{symbol.lower()}_research.joblib")
    joblib.dump(m3_payload, RESEARCH_MODELS_DIR / f"lgbm_model3_{symbol.lower()}_research.joblib")
    print(f"\n✅ Successfully saved research artifacts to models/ and research/models/")

    return booster_m1, booster_m3


if __name__ == "__main__":
    train_causal_eurusd()
