"""
Train New EUR/USD Model 3 with H1 Structural Headroom & Orthogonal Macro Tailwinds
Calculates the optimal decay half-life sweet spot across [60d, 90d, 180d, 270d, 365d, 540d, None].
Saves the optimal New Model 3 to models/lgbm_eurusd_m3_new.joblib.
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
from sklearn.metrics import log_loss, roc_auc_score, precision_score

from data.macro_data_loader import align_macro_features
from research.h1_structure_research.h1_features import compute_h1_structural_features
from analysis.simulation_engine import compute_ml_probabilities

DATA_PATH = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "research" / "h1_structure_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_HALF_LIVES = [60, 90, 180, 270, 365, 540, None]


def build_enhanced_m3_dataset(tp_pips=18.0, sl_pips=11.0, horizon_bars=14):
    print(f"Loading raw EUR/USD M15 candles from {DATA_PATH.name}...")
    df = pd.read_parquet(DATA_PATH)
    pip_mult = 10000.0

    print("Computing H1 Structure, Headroom, and Macro Confluence features...")
    df = compute_h1_structural_features(df, symbol="EURUSD", typical_tp_pips=tp_pips)
    df = align_macro_features(df, "EURUSD")

    # Load baseline Model 1 probabilities to establish baseline candidate entry signals
    print("Generating baseline Model 1 probabilities across candles...")
    p_m1 = compute_ml_probabilities(df, "EURUSD", timeframe="M15")
    df["m1_prob"] = p_m1

    # Cross-currency synthetic data for EUR/USD: EURJPY and USDJPY
    try:
        eurjpy = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURJPY_M15.parquet")
        usdjpy = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "USDJPY_M15.parquet")
        eurjpy_ret = eurjpy["close"].pct_change(3).values
        usdjpy_ret = usdjpy["close"].pct_change(3).values
        synthetic_eurusd_ret = eurjpy_ret - usdjpy_ret
        if len(synthetic_eurusd_ret) == len(df):
            df["triangular_ret_3"] = synthetic_eurusd_ret
        else:
            df["triangular_ret_3"] = df["close"].pct_change(3)
    except Exception:
        df["triangular_ret_3"] = df["close"].pct_change(3)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n_bars = len(df)

    rows = []
    # Identify candidate trade bars where M1 has conviction (>=0.53 for Long or <=0.47 for Short)
    for i in range(50, n_bars - horizon_bars - 5):
        m1_p = p_m1[i]
        direction = 0
        if m1_p >= 0.53:
            direction = 1  # Long
        elif m1_p <= 0.47:
            direction = -1  # Short
        else:
            continue

        entry_px = close[i]
        target_hit = 0

        # Simulate path over horizon bars
        for step in range(1, horizon_bars + 1):
            h_step = high[i + step]
            l_step = low[i + step]

            if direction == 1:
                # Long: check TP and SL
                pips_gain = (h_step - entry_px) * pip_mult
                pips_loss = (entry_px - l_step) * pip_mult
                if pips_loss >= sl_pips:
                    target_hit = 0
                    break
                if pips_gain >= tp_pips:
                    target_hit = 1
                    break
            else:
                # Short: check TP and SL
                pips_gain = (entry_px - l_step) * pip_mult
                pips_loss = (h_step - entry_px) * pip_mult
                if pips_loss >= sl_pips:
                    target_hit = 0
                    break
                if pips_gain >= tp_pips:
                    target_hit = 1
                    break

        # Orthogonal tailwinds
        dxy_mom = df["dxy_ret_1d"].iloc[i] if "dxy_ret_1d" in df.columns else 0.0
        us10y_mom = df["us10y_diff_1d"].iloc[i] if "us10y_diff_1d" in df.columns else 0.0
        risk_mom = df["risk_sentiment"].iloc[i] if "risk_sentiment" in df.columns else 0.0
        tri_mom = df["triangular_ret_3"].iloc[i] if "triangular_ret_3" in df.columns else 0.0

        # H1 Headroom & Structure features
        headroom = df["h1_headroom_buy"].iloc[i] if direction == 1 else df["h1_headroom_sell"].iloc[i]
        h1_struct = df["h1_structure_state"].iloc[i]
        struct_concordance = direction * h1_struct  # +1 if aligned with H1 structure, -1 if counter-structure

        rows.append({
            "idx": i,
            "target": target_hit,
            "trade_direction": direction,
            "primary_prob": m1_p,
            "conviction_strength": abs(m1_p - 0.50),
            # Orthogonal Macro Tailwinds
            "dxy_tailwind": direction * (-dxy_mom),
            "yield_tailwind": direction * (-us10y_mom),
            "risk_sentiment_tailwind": direction * risk_mom,
            "triangular_tailwind": direction * tri_mom,
            # NEW H1 Headroom & Structural Concordance
            "h1_headroom_ratio": headroom,
            "h1_structure_concordance": struct_concordance,
            "h1_trend_slope_aligned": direction * df["h1_trend_slope"].iloc[i],
            "h1_dist_to_mean_aligned": direction * (-df["h1_dist_to_mean"].iloc[i])  # positive if entered on pullback
        })

    m3_df = pd.DataFrame(rows).dropna().reset_index(drop=True)
    feature_cols = [
        "trade_direction", "primary_prob", "conviction_strength",
        "dxy_tailwind", "yield_tailwind", "risk_sentiment_tailwind", "triangular_tailwind",
        "h1_headroom_ratio", "h1_structure_concordance",
        "h1_trend_slope_aligned", "h1_dist_to_mean_aligned"
    ]
    return m3_df, feature_cols


def run_m3_decay_optimization():
    m3_df, feature_cols = build_enhanced_m3_dataset()
    n_total = len(m3_df)
    n_test = int(n_total * 0.20)
    n_train = n_total - n_test

    print(f"\n=======================================================")
    print(f"🚀 OPTIMIZING NEW MODEL 3 DECAY (EUR/USD M15 GATE)")
    print(f"   Total Signals: {n_total:,} | Train: {n_train:,} | Test: {n_test:,}")
    print(f"   Win Rate Baseline: {(m3_df['target'] == 1).mean()*100:.2f}%")
    print(f"   Features ({len(feature_cols)}): {feature_cols}")
    print(f"=======================================================\n")

    X_train = m3_df[feature_cols].iloc[:n_train].values
    y_train = m3_df["target"].iloc[:n_train].values
    X_test = m3_df[feature_cols].iloc[n_train:].values
    y_test = m3_df["target"].iloc[n_train:].values

    # In M3 trade instances, ~15-20 signals occur per day
    SIGNALS_PER_DAY = 18
    leaderboard = []

    best_hl = None
    best_loss = 999.0
    best_model = None

    for hl in CANDIDATE_HALF_LIVES:
        if hl is None:
            weights = np.ones(n_train, dtype=np.float32)
            hl_label = "Uniform (No Decay)"
        else:
            hl_bars = hl * SIGNALS_PER_DAY
            lam = np.log(2.0) / hl_bars
            offsets = np.arange(n_train, dtype=np.float32)
            weights = np.exp(-lam * (n_train - 1 - offsets))
            weights = (weights / weights.mean()).astype(np.float32)
            hl_label = f"{hl} Days"

        clf = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=16,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=40,
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )
        clf.fit(X_train, y_train, sample_weight=weights)

        probs_test = clf.predict_proba(X_test)[:, 1]
        loss = log_loss(y_test, probs_test)
        auc = roc_auc_score(y_test, probs_test)

        # High gate precision (score >= 0.65)
        gate_mask = probs_test >= 0.65
        gate_count = int(gate_mask.sum())
        gate_prec = precision_score(y_test[gate_mask], np.ones(gate_count)) if gate_count > 0 else 0.0

        leaderboard.append({
            "half_life_days": hl if hl is not None else 9999,
            "label": hl_label,
            "log_loss": round(loss, 5),
            "auc": round(auc, 4),
            "gate_precision": round(gate_prec * 100, 2),
            "approved_trades": gate_count
        })

        print(f"[{hl_label:20s}] LogLoss: {loss:.5f} | AUC: {auc:.4f} | Gate Prec (>=0.65): {gate_prec*100:.2f}% ({gate_count:,} approved)")

        if loss < best_loss:
            best_loss = loss
            best_hl = hl
            best_model = clf

    lb_df = pd.DataFrame(leaderboard).sort_values("log_loss")
    lb_df.to_csv(OUT_DIR / "m3_decay_leaderboard.csv", index=False)

    print("\n-------------------------------------------------------")
    print(f"🏆 BEST DECAY SWEET SPOT FOR M3: {best_hl} Days (Log Loss: {best_loss:.5f})")
    print("-------------------------------------------------------")

    # Serialize New Model 3
    save_payload = {
        "model": best_model,
        "feature_cols": feature_cols,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "best_half_life": best_hl,
        "log_loss": best_loss,
        "architecture": "M3_H1_Headroom_Orthogonal_v1",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    model_save_path = MODEL_DIR / "lgbm_eurusd_m3_new.joblib"
    joblib.dump(save_payload, model_save_path)
    print(f"✅ New Model 3 successfully serialized to {model_save_path.name}")


if __name__ == "__main__":
    run_m3_decay_optimization()
