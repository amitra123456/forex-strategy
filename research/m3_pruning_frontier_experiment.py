"""
M3 Feature Pruning & Regularization Frontier Experiment
======================================================
Tests:
1. Benchmark 22 Features vs. Top 12 Elite Orthogonal Features vs. Top 16 Features.
2. Regularization hardening: max_depth=3 vs 4, min_child_samples=80 vs 120, colsample=0.60.
3. Measure In-Sample AUC, Out-of-Sample AUC, AUC Gap (%), OOS Net R, Win Rate, and Profit Factor.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)

def run_pruning_experiment():
    print("=" * 80)
    print("🔬 MODEL 3 (M3) PRUNING & REGULARIZATION BENCHMARK: EUR/USD")
    print("=" * 80)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    data_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    df = pd.read_parquet(data_path)
    if "time" not in df.columns: df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    total_bars = len(df)
    n_train = int(total_bars * 0.70)
    embargo = 100

    # 1. Load 25-feature M1 baseline
    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m1_25_feature_baseline.json", "r") as f:
        m1_spec = json.load(f)
    m1_features_25 = m1_spec["feature_list"]
    
    all_m1_f = extract_causal_m1_features(df, symbol)
    if "sin_hour" not in all_m1_f.columns:
        all_m1_f["sin_hour"] = np.sin(2 * np.pi * df["time"].dt.hour / 24.0)
    if "cos_hour" not in all_m1_f.columns:
        all_m1_f["cos_hour"] = np.cos(2 * np.pi * df["time"].dt.hour / 24.0)
    m1_cols = [c for c in m1_features_25 if c in all_m1_f.columns]

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    y_m1 = np.where(pd.Series(close_arr).shift(-3) > pd.Series(close_arr), 1, 0)

    clf_m1 = lgb.LGBMClassifier(**m1_spec["hardened_hyperparameters"])
    clf_m1.fit(all_m1_f.iloc[:n_train][m1_cols], y_m1[:n_train])
    p_m1_all = clf_m1.predict_proba(all_m1_f[m1_cols])[:, 1]

    # 2. Tri-barrier labeling
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))
    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(50, total_bars - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.53: d = 1
        elif p <= 0.47: d = -1
        else: continue

        c = close_arr[i]
        a = atr_arr[i]
        sl_pips = (a * sl_atr_mult) + sl_buffer
        tp_pips = a * tp_atr_mult
        sl_price = c - (sl_pips / pip_mult) if d == 1 else c + (sl_pips / pip_mult)
        tp_price = c + (tp_pips / pip_mult) if d == 1 else c - (tp_pips / pip_mult)

        hit = 0
        for step in range(1, horizon_m3 + 1):
            bi = i + step
            hi = high_arr[bi]
            lo = low_arr[bi]
            if d == 1:
                if lo <= sl_price: hit = 0; break
                if hi >= tp_price: hit = 1; break
            else:
                if hi >= sl_price: hit = 0; break
                if lo <= tp_price: hit = 1; break
        else:
            final_c = close_arr[i + horizon_m3]
            pips = (final_c - c) * pip_mult if d == 1 else (c - final_c) * pip_mult
            hit = 1 if pips > 0 else 0

        trade_idx.append(i)
        trade_lbls.append(hit)
        trade_dirs.append(d)

    trade_idx = np.array(trade_idx)
    trade_lbls = np.array(trade_lbls)
    trade_dirs = np.array(trade_dirs)

    is_mask = trade_idx < n_train
    oos_mask = trade_idx >= (n_train + embargo)

    # 3. Extract M3 features
    df_long = extract_causal_m3_features(df, symbol, p_m1_all, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1_all, direction=-1)
    all_ortho_cols = [c for c in ORTHOGONAL_M3_COLS if c in df_long.columns]

    X_full = np.zeros((len(trade_idx), len(all_ortho_cols)))
    for pos, (t, d) in enumerate(zip(trade_idx, trade_dirs)):
        row = df_long[all_ortho_cols].iloc[t].values if d == 1 else df_short[all_ortho_cols].iloc[t].values
        X_full[pos] = row
    df_m3 = pd.DataFrame(X_full, columns=all_ortho_cols)

    # Ranked by TreeSHAP from Step 1:
    top_16_cols = [
        "asian_range_vs_atr",
        "directional_stretch_ema50",
        "directional_stretch_ema200",
        "headroom_asian",
        "vol_ratio",
        "sentiment_tailwind",
        "eur_vs_usd_flow_3_tail",
        "headroom_pdh_pdl",
        "directional_stretch_ema20",
        "bund_vs_us10y_tailwind",
        "vix_shock_magnitude",
        "trade_direction",
        "stoxx_vs_spy_tailwind",
        "yield_tailwind",
        "prior_run_6_with_dir",
        "supportive_wick_ratio"
    ]

    top_12_cols = [
        "asian_range_vs_atr",
        "directional_stretch_ema50",
        "directional_stretch_ema200",
        "headroom_asian",
        "vol_ratio",
        "sentiment_tailwind",
        "eur_vs_usd_flow_3_tail",
        "headroom_pdh_pdl",
        "directional_stretch_ema20",
        "bund_vs_us10y_tailwind",
        "vix_shock_magnitude",
        "stoxx_vs_spy_tailwind"
    ]

    top_8_cols = [
        "asian_range_vs_atr",
        "directional_stretch_ema50",
        "directional_stretch_ema200",
        "headroom_asian",
        "vol_ratio",
        "sentiment_tailwind",
        "eur_vs_usd_flow_3_tail",
        "headroom_pdh_pdl"
    ]

    feature_sets = {
        "8_Features (Ultra-Compact)": top_8_cols,
        "12_Features (Elite Orthogonal)": top_12_cols,
        "16_Features (Extended)": top_16_cols,
        "22_Features (Legacy Orthogonal)": all_ortho_cols
    }

    # Test Regularization Hardening
    # Config 1: Baseline Regularization
    reg_standard = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.03,
        "n_estimators": 160, "max_depth": 4, "num_leaves": 15, "min_child_samples": 60,
        "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 0.5, "reg_lambda": 1.0,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    # Config 2: Hardened Regularization
    reg_hardened = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.025,
        "n_estimators": 150, "max_depth": 3, "num_leaves": 8, "min_child_samples": 120,
        "subsample": 0.80, "colsample_bytree": 0.60, "reg_alpha": 1.0, "reg_lambda": 2.0,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    results = []

    for set_name, cols in feature_sets.items():
        for reg_name, params in [("Standard_Reg", reg_standard), ("Hardened_Reg", reg_hardened)]:
            clf = lgb.LGBMClassifier(**params)
            clf.fit(df_m3.loc[is_mask, cols], trade_lbls[is_mask])

            p_is = clf.predict_proba(df_m3.loc[is_mask, cols])[:, 1]
            p_oos = clf.predict_proba(df_m3.loc[oos_mask, cols])[:, 1]

            auc_is = roc_auc_score(trade_lbls[is_mask], p_is)
            auc_oos = roc_auc_score(trade_lbls[oos_mask], p_oos)
            gap = ((auc_is - auc_oos) / auc_is) * 100.0

            # Backtest at Hurdle 0.54
            gate = p_oos >= 0.54
            n_t = gate.sum()
            w = trade_lbls[oos_mask][gate].sum()
            l = n_t - w
            wr = (w / n_t) * 100.0 if n_t > 0 else 0.0
            r_win = tp_atr_mult / sl_atr_mult
            net_r = (w * r_win) - (l * 1.0)
            pf = (w * r_win) / (l * 1.0) if l > 0 else 99.0

            results.append({
                "Feature_Set": set_name,
                "Regularization": reg_name,
                "Num_Features": len(cols),
                "IS_AUC": round(auc_is, 4),
                "OOS_AUC": round(auc_oos, 4),
                "AUC_Gap": f"{gap:.2f}%",
                "OOS_Trades": int(n_t),
                "OOS_WinRate": round(wr, 2),
                "OOS_Net_R": round(net_r, 2),
                "Profit_Factor": round(pf, 2)
            })

    res_df = pd.DataFrame(results)
    print("\n" + res_df.to_string(index=False))

    # Save to json
    out_file = PROJECT_ROOT / "research" / "features" / "eurusd_m3_pruning_experiment.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Results saved to {out_file}")

if __name__ == "__main__":
    run_pruning_experiment()
