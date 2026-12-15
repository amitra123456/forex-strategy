"""
M3 Orthogonal Gate & Confluence Research Engine (EUR/USD)
=========================================================
Research Goals:
1. Audit existing EUR/USD Model 3 (22 orthogonal features) using TreeSHAP on 100k M15 bars.
2. Quantify In-Sample vs. Out-of-Sample AUC, Generalization Gap, and Overfitting Risk.
3. Compare Pure Orthogonal (no primary_prob) vs. Confluence Meta (+primary_prob).
4. Run TreeSHAP Gain/Attribution to find dominant vs redundant features in M3.
5. Backtest combined M1(25-feat) + M3 across threshold hurdles (0.50 to 0.60).
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone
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

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS,
    INSTITUTIONAL_M3_COLS
)

def run_m3_research():
    print("=" * 80)
    print("🔬 MODEL 3 (M3) ATTAINABILITY GATE RESEARCH: EUR/USD")
    print("=" * 80)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    df = pd.read_parquet(data_path)
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    total_bars = len(df)
    n_train = int(total_bars * 0.70)
    embargo = 100
    n_test = total_bars - (n_train + embargo)

    print(f"Total Bars: {total_bars:,} | Train: {n_train:,} | Embargo: {embargo} | OOS Test: {n_test:,}")

    # 2. Compute 25-feature M1 baseline probabilities
    print("\n[Step 1] Training M1 25-feature baseline on In-Sample...")
    # Load 25-feature specification
    import json
    with open(PROJECT_ROOT / "research" / "features" / "eurusd_m1_25_feature_baseline.json", "r") as f:
        m1_spec = json.load(f)
    m1_features_25 = m1_spec["feature_list"]
    
    # Extract features for M1
    all_m1_f = extract_causal_m1_features(df, symbol)
    # Check if all 25 features are present
    missing = [c for c in m1_features_25 if c not in all_m1_f.columns]
    if missing:
        print(f"Warning: {missing} not in extract_causal_m1_features, generating fallbacks...")
        # Add clock if missing
        if "sin_hour" in missing:
            all_m1_f["sin_hour"] = np.sin(2 * np.pi * df["time"].dt.hour / 24.0)
        if "cos_hour" in missing:
            all_m1_f["cos_hour"] = np.cos(2 * np.pi * df["time"].dt.hour / 24.0)
    
    m1_cols = [c for c in m1_features_25 if c in all_m1_f.columns]
    print(f"M1 Features verified: {len(m1_cols)} cols")

    # M1 Labels (3-bar future return sign)
    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    open_arr = df["open"].values
    
    # 3-bar directional target
    y_m1 = np.where(pd.Series(close_arr).shift(-3) > pd.Series(close_arr), 1, 0)

    # Train M1 model on IS
    params_m1 = m1_spec["hardened_hyperparameters"]
    clf_m1 = lgb.LGBMClassifier(**params_m1)
    clf_m1.fit(all_m1_f.iloc[:n_train][m1_cols], y_m1[:n_train])
    
    p_m1_all = clf_m1.predict_proba(all_m1_f[m1_cols])[:, 1]
    auc_m1_is = roc_auc_score(y_m1[:n_train], p_m1_all[:n_train])
    auc_m1_oos = roc_auc_score(y_m1[n_train + embargo:], p_m1_all[n_train + embargo:])
    print(f"M1 IS AUC: {auc_m1_is:.4f} | M1 OOS AUC: {auc_m1_oos:.4f} (Gap: {((auc_m1_is - auc_m1_oos)/auc_m1_is)*100:.2f}%)")

    # 3. Generate Tri-Barrier Episodes for Model 3
    print("\n[Step 2] Generating Tri-Barrier Attainability Episodes for M3...")
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values
    
    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(50, total_bars - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.53:
            d = 1
        elif p <= 0.47:
            d = -1
        else:
            continue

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

    is_mask_trades = trade_idx < n_train
    oos_mask_trades = trade_idx >= (n_train + embargo)

    print(f"Total Episodes: {len(trade_idx):,} | In-Sample: {is_mask_trades.sum():,} | OOS: {oos_mask_trades.sum():,}")
    print(f"In-Sample Base Win Rate: {np.mean(trade_lbls[is_mask_trades])*100:.2f}% | OOS Base Win Rate: {np.mean(trade_lbls[oos_mask_trades])*100:.2f}%")

    # 4. Extract M3 Feature Matrices
    print("\n[Step 3] Extracting Direction-Conditioned M3 Features...")
    df_long = extract_causal_m3_features(df, symbol, p_m1_all, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1_all, direction=-1)
    
    # Candidate feature sets:
    # Set A: Pure Orthogonal (22 features)
    pure_ortho_cols = [c for c in ORTHOGONAL_M3_COLS if c in df_long.columns]
    
    # Set B: Confluence Meta (Pure Orthogonal + primary_prob + conviction_strength)
    confluence_cols = ["primary_prob", "conviction_strength"] + pure_ortho_cols

    # Build matrix for pure orthogonal
    X_ortho = np.zeros((len(trade_idx), len(pure_ortho_cols)))
    for pos, (t, d) in enumerate(zip(trade_idx, trade_dirs)):
        row = df_long[pure_ortho_cols].iloc[t].values if d == 1 else df_short[pure_ortho_cols].iloc[t].values
        X_ortho[pos] = row
    df_ortho = pd.DataFrame(X_ortho, columns=pure_ortho_cols)

    # Build matrix for confluence
    X_conf = np.zeros((len(trade_idx), len(confluence_cols)))
    for pos, (t, d) in enumerate(zip(trade_idx, trade_dirs)):
        row = df_long[confluence_cols].iloc[t].values if d == 1 else df_short[confluence_cols].iloc[t].values
        X_conf[pos] = row
    df_conf = pd.DataFrame(X_conf, columns=confluence_cols)

    # 5. Model 3 Hyperparameter Setup & Training
    params_m3 = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 160,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 80,
        "subsample": 0.80,
        "colsample_bytree": 0.65,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    # Model A: Pure Orthogonal
    print("\n--- Training Model A: Pure Orthogonal M3 (22 features, no primary_prob) ---")
    clf_ortho = lgb.LGBMClassifier(**params_m3)
    clf_ortho.fit(df_ortho.loc[is_mask_trades], trade_lbls[is_mask_trades])

    p_ortho_is = clf_ortho.predict_proba(df_ortho.loc[is_mask_trades])[:, 1]
    p_ortho_oos = clf_ortho.predict_proba(df_ortho.loc[oos_mask_trades])[:, 1]
    auc_ortho_is = roc_auc_score(trade_lbls[is_mask_trades], p_ortho_is)
    auc_ortho_oos = roc_auc_score(trade_lbls[oos_mask_trades], p_ortho_oos)
    gap_ortho = ((auc_ortho_is - auc_ortho_oos) / auc_ortho_is) * 100
    print(f"Model A (Pure Ortho): IS AUC = {auc_ortho_is:.4f} | OOS AUC = {auc_ortho_oos:.4f} | Gap = {gap_ortho:.2f}%")

    # Model B: Confluence Meta
    print("\n--- Training Model B: Confluence Meta M3 (24 features, with primary_prob) ---")
    clf_conf = lgb.LGBMClassifier(**params_m3)
    clf_conf.fit(df_conf.loc[is_mask_trades], trade_lbls[is_mask_trades])

    p_conf_is = clf_conf.predict_proba(df_conf.loc[is_mask_trades])[:, 1]
    p_conf_oos = clf_conf.predict_proba(df_conf.loc[oos_mask_trades])[:, 1]
    auc_conf_is = roc_auc_score(trade_lbls[is_mask_trades], p_conf_is)
    auc_conf_oos = roc_auc_score(trade_lbls[oos_mask_trades], p_conf_oos)
    gap_conf = ((auc_conf_is - auc_conf_oos) / auc_conf_is) * 100
    print(f"Model B (Confluence): IS AUC = {auc_conf_is:.4f} | OOS AUC = {auc_conf_oos:.4f} | Gap = {gap_conf:.2f}%")

    # 6. TreeSHAP Attribution Analysis on Model A (Pure Orthogonal)
    print("\n[Step 4] Running TreeSHAP Feature Attribution on Model A (Pure Ortho)...")
    explainer_ortho = shap.TreeExplainer(clf_ortho)
    # Use 2,000 OOS samples for exact TreeSHAP
    oos_sample_idx = np.where(oos_mask_trades)[0][:2500]
    shap_vals_ortho = explainer_ortho.shap_values(df_ortho.iloc[oos_sample_idx])
    
    # In binary LightGBM, shap_vals may be array of length 2 or 1D
    if isinstance(shap_vals_ortho, list):
        sv_ortho = shap_vals_ortho[1]
    elif len(shap_vals_ortho.shape) == 3:
        sv_ortho = shap_vals_ortho[:, :, 1]
    else:
        sv_ortho = shap_vals_ortho

    mean_abs_shap_ortho = np.mean(np.abs(sv_ortho), axis=0)
    shap_rank_ortho = pd.DataFrame({
        "feature": pure_ortho_cols,
        "mean_abs_shap": mean_abs_shap_ortho
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    print("\nTop M3 Pure Orthogonal Features by TreeSHAP Importance:")
    print(shap_rank_ortho.to_string(index=False))

    # Also run TreeSHAP on Model B (Confluence)
    explainer_conf = shap.TreeExplainer(clf_conf)
    shap_vals_conf = explainer_conf.shap_values(df_conf.iloc[oos_sample_idx])
    if isinstance(shap_vals_conf, list):
        sv_conf = shap_vals_conf[1]
    elif len(shap_vals_conf.shape) == 3:
        sv_conf = shap_vals_conf[:, :, 1]
    else:
        sv_conf = shap_vals_conf

    mean_abs_shap_conf = np.mean(np.abs(sv_conf), axis=0)
    shap_rank_conf = pd.DataFrame({
        "feature": confluence_cols,
        "mean_abs_shap": mean_abs_shap_conf
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    print("\nTop M3 Confluence Features by TreeSHAP Importance:")
    print(shap_rank_conf.head(15).to_string(index=False))

    # 7. Multi-Threshold Trading Backtest across OOS
    print("\n[Step 5] Out-of-Sample Hurdle Backtest (Model A vs. Model B)...")
    
    oos_idx = trade_idx[oos_mask_trades]
    oos_dirs = trade_dirs[oos_mask_trades]
    oos_lbls = trade_lbls[oos_mask_trades]

    hurdles = [0.48, 0.50, 0.52, 0.54, 0.56, 0.58]
    
    backtest_records = []
    
    for h in hurdles:
        for model_name, p_oos in [("Pure_Ortho", p_ortho_oos), ("Confluence", p_conf_oos)]:
            # Filter trades passing hurdle
            gate_mask = p_oos >= h
            n_trades = gate_mask.sum()
            if n_trades == 0:
                continue
            
            wins = oos_lbls[gate_mask].sum()
            losses = n_trades - wins
            win_rate = (wins / n_trades) * 100.0
            
            # Simple R-multiple simulation: TP = 2.6 ATR / (2.3 ATR + 1.5 pip) ~ 1.10 R
            # Win = +1.10 R, Loss = -1.0 R
            r_win = tp_atr_mult / sl_atr_mult
            net_r = (wins * r_win) - (losses * 1.0)
            gross_win = wins * r_win
            gross_loss = losses * 1.0
            pf = gross_win / gross_loss if gross_loss > 0 else 99.0
            
            backtest_records.append({
                "model": model_name,
                "hurdle": h,
                "trades": int(n_trades),
                "win_rate": round(win_rate, 2),
                "net_r": round(net_r, 2),
                "profit_factor": round(pf, 2)
            })

    bt_df = pd.DataFrame(backtest_records)
    print("\nOut-of-Sample Trading Performance by Hurdle:")
    print(bt_df.to_string(index=False))

    # Save results to research JSON
    output_path = PROJECT_ROOT / "research" / "features" / "eurusd_m3_research_audit.json"
    res_payload = {
        "symbol": symbol,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_bars": total_bars,
        "n_train_bars": n_train,
        "n_test_bars": n_test,
        "total_episodes": len(trade_idx),
        "is_episodes": int(is_mask_trades.sum()),
        "oos_episodes": int(oos_mask_trades.sum()),
        "model_a_pure_ortho": {
            "features": pure_ortho_cols,
            "is_auc": float(auc_ortho_is),
            "oos_auc": float(auc_ortho_oos),
            "generalization_gap": f"{gap_ortho:.2f}%",
            "top_shap_features": shap_rank_ortho.to_dict(orient="records")
        },
        "model_b_confluence": {
            "features": confluence_cols,
            "is_auc": float(auc_conf_is),
            "oos_auc": float(auc_conf_oos),
            "generalization_gap": f"{gap_conf:.2f}%",
            "top_shap_features": shap_rank_conf.to_dict(orient="records")
        },
        "hurdle_backtest": backtest_records
    }
    with open(output_path, "w") as f:
        json.dump(res_payload, f, indent=2)
    print(f"\n✅ Audit saved to: {output_path}")

if __name__ == "__main__":
    run_m3_research()
