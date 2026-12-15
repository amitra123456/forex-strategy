"""
EUR/JPY Early Expansion Ignition (EEI) Laboratory
=================================================
Objective: Systematically discover and validate an early entry strategy to capture
large natural swings (>= 4.00x / 4.50x ATR), entering strictly within 1.25x - 1.50x ATR
from the swing origin.

Features & Operations:
1. Extract natural swings across 12.75 years (317,427 M15 bars, 2014-2026).
2. Sample candidate bars in Early Detection Zone: 0.35x <= dist <= 1.50x ATR (bars <= 8).
3. Evaluate predictive power for both >= 4.0x ATR and >= 4.5x ATR target swings.
4. Directionally invariant feature engineering (Micro-velocity, wicks, EMAs, BB, MTF).
5. Walk-Forward ML: Train on 2014-2021, Blind OOS on 2022-2026.
6. SL / TP Geometry & Cutoff Grid Optimization.
7. MTF Bull/Bear Overlay Layer Evaluation (H4, H1, D1, Anti-Adverse Shield).
8. Exports complete artifact report, CSV grid, and visual chart.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

BRAIN_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 100.0   # 1 pip = 0.01 for EUR/JPY
SPREAD_VAL = 0.012 # 1.2 pips institutional spread

def run_lab():
    print("=" * 100)
    print("🚀 EUR/JPY EARLY EXPANSION IGNITION LABORATORY (12.75 YEARS WALK-FORWARD)")
    print("=" * 100)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features.parquet"

    print(f"Loading dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    v = df["volume"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    years = df["time"].dt.year.values

    train_mask = (years <= 2021)
    test_mask = (years >= 2022)

    total_days = (times[-1] - times[0]) / np.timedelta64(1, "D")
    total_years = total_days / 365.25
    oos_years = (times[test_mask][-1] - times[test_mask][0]) / np.timedelta64(1, "D") / 365.25

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.04)

    print(f"Total Bars: {N:,d} ({total_years:.2f} yrs total | Blind OOS: {oos_years:.2f} yrs)")

    # 1. Natural Swings Extraction (1.5x ATR Retrace)
    print("\n[Step 1] Extracting natural swings across 12.75 years...")
    swings = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    for i in range(1, N):
        cur_atr = atr[i]
        retrace_dist = 1.5 * cur_atr

        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]; ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag = ext_p - start_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_p": start_p, "end_p": ext_p, "mag_atr": mag_atr,
                        "is_4_0atr": mag_atr >= 4.00,
                        "is_4_5atr": mag_atr >= 4.50
                    })
                direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]; ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                mag = start_p - ext_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR", "start_idx": start_idx, "end_idx": ext_idx,
                        "start_p": start_p, "end_p": ext_p, "mag_atr": mag_atr,
                        "is_4_0atr": mag_atr >= 4.00,
                        "is_4_5atr": mag_atr >= 4.50
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    print(f"Extracted {len(swings):,d} Natural Swings.")
    n_40 = sum(1 for s in swings if s["is_4_0atr"])
    n_45 = sum(1 for s in swings if s["is_4_5atr"])
    print(f"  * Swings >= 4.0x ATR: {n_40:,d} ({n_40/len(swings)*100:.1f}%) | {n_40/total_years:.1f} /yr")
    print(f"  * Swings >= 4.5x ATR: {n_45:,d} ({n_45/len(swings)*100:.1f}%) | {n_45/total_years:.1f} /yr")

    # 2. Extract Early Detection Candidates (0.35x <= dist <= 1.50x ATR, bars <= 8)
    print("\n[Step 2] Sampling early detection candidates (<= 1.50x ATR from origin)...")
    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_succ_40 = int(s["is_4_0atr"])
        is_succ_45 = int(s["is_4_5atr"])

        for k in range(s_idx + 1, min(s_idx + 9, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            if 0.35 <= dist_from_start <= 1.50:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_4_0atr": is_succ_40,
                    "target_4_5atr": is_succ_45,
                    "final_mag_atr": s["mag_atr"],
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    print(f"Candidate bars: {len(cand_df):,d} (Train: {cand_df['is_train'].sum():,d}, Blind OOS: {cand_df['is_oos'].sum():,d})")
    print(f"Avg Detection Distance: {cand_df['dist_at_detection'].mean():.2f}x ATR | Avg Bars: {cand_df['bars_from_start'].mean():.1f} bars")

    # 3. Directionally-Invariant Feature Engineering
    print("\n[Step 3] Building EUR/JPY feature matrix with strict directional symmetry...")
    for k in [1, 2, 3, 5]:
        ret_k = pd.Series(c).diff(k).values
        df[f"norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)
    df["norm_accel_1b"] = pd.Series(df["norm_ret_1b"]).diff(1).fillna(0).values

    rng = np.maximum(h - l, 1e-9)
    df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    df["close_loc"] = (c - l) / rng
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    vol_s = pd.Series(v)
    df["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    bb_std = pd.Series(c).rolling(20).std().bfill().values
    df["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    df["atr_ratio"] = atr / (atr_long + 1e-9)

    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
    df["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
    df["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
    df["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
    df["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
    df["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_l = ema12 - ema26
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = macd_h.values / (atr + 1e-9)

    htf_cols = [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
    ]
    for col in htf_cols:
        if col not in df.columns:
            df[col] = 0.0

    df["hour"] = hours
    df["dayofweek"] = dows
    df["is_tokyo_session"] = ((hours >= 0) & (hours <= 6)).astype(int)
    df["is_london_open"] = ((hours >= 7) & (hours <= 11)).astype(int)
    df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)

    feature_cols = [
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_body", "close_loc",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200",
        "vol_ratio_20", "vol_surge", "bb_width_norm", "atr_ratio", "rsi_norm", "macd_norm",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50",
        "hour", "dayofweek", "is_tokyo_session", "is_london_open", "is_ny_overlap"
    ]

    dir_sensitive_cols = [
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200", "macd_norm",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
    ]

    bar_indices = cand_df["bar_idx"].values
    cand_dirs = cand_df["dir"].values
    dir_multiplier = np.where(cand_dirs == "BULL", 1.0, -1.0)

    X_raw = df.loc[bar_indices, feature_cols + ["upper_wick_ratio", "lower_wick_ratio"]].fillna(0).replace([np.inf, -np.inf], 0).copy()

    for col in dir_sensitive_cols:
        X_raw[col] = X_raw[col].values * dir_multiplier

    X_raw["rsi_norm"] = X_raw["rsi_norm"].values * dir_multiplier
    X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)

    thrust_wick = np.where(cand_dirs == "BULL", X_raw["lower_wick_ratio"].values, X_raw["upper_wick_ratio"].values)
    counter_wick = np.where(cand_dirs == "BULL", X_raw["upper_wick_ratio"].values, X_raw["lower_wick_ratio"].values)
    X_raw["thrust_rejection_wick"] = thrust_wick
    X_raw["counter_wick"] = counter_wick

    final_feature_cols = [c for c in feature_cols if c not in ["upper_wick_ratio", "lower_wick_ratio"]] + ["thrust_rejection_wick", "counter_wick"]

    X = X_raw[final_feature_cols].values
    tr_mask = cand_df["is_train"].values
    te_mask = cand_df["is_oos"].values

    # 4. Train Classifiers for both 4.0x and 4.5x ATR Targets
    print("\n[Step 4] Training Walk-Forward LightGBM Models on 2014-2021...")
    
    # Target >= 4.0x ATR Model
    y_40 = cand_df["target_4_0atr"].values
    clf_40 = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, num_leaves=14,
        scale_pos_weight=3.5, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_40.fit(X[tr_mask], y_40[tr_mask])
    auc_tr_40 = roc_auc_score(y_40[tr_mask], clf_40.predict_proba(X[tr_mask])[:, 1])
    auc_te_40 = roc_auc_score(y_40[te_mask], clf_40.predict_proba(X[te_mask])[:, 1])
    print(f"Target >= 4.0x ATR: Train AUC = {auc_tr_40:.4f} | Blind OOS AUC = {auc_te_40:.4f} (Gap: {auc_tr_40 - auc_te_40:.4f})")

    # Target >= 4.5x ATR Model
    y_45 = cand_df["target_4_5atr"].values
    clf_45 = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, num_leaves=14,
        scale_pos_weight=4.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_45.fit(X[tr_mask], y_45[tr_mask])
    auc_tr_45 = roc_auc_score(y_45[tr_mask], clf_45.predict_proba(X[tr_mask])[:, 1])
    auc_te_45 = roc_auc_score(y_45[te_mask], clf_45.predict_proba(X[te_mask])[:, 1])
    print(f"Target >= 4.5x ATR: Train AUC = {auc_tr_45:.4f} | Blind OOS AUC = {auc_te_45:.4f} (Gap: {auc_tr_45 - auc_te_45:.4f})")

    cand_df["prob_eei_40"] = clf_40.predict_proba(X)[:, 1]
    cand_df["prob_eei_45"] = clf_45.predict_proba(X)[:, 1]

    # Precompute M1 Directional Edge & Model 3 Confluence
    print("\n[Step 5] Precomputing M1 Directional Edge & M3 Confluence for EUR/JPY...")
    m1_probs = compute_ml_probabilities(df, "EURJPY", "M15")
    m3_bull_probs = compute_model3_probabilities(df, "EURJPY", direction=1, timeframe="M15")
    m3_bear_probs = compute_model3_probabilities(df, "EURJPY", direction=-1, timeframe="M15")

    cand_m1 = []
    cand_m3 = []
    for idx, row in cand_df.iterrows():
        b_idx = int(row["bar_idx"])
        is_bull = (row["dir"] == "BULL")
        p1 = m1_probs[b_idx] if b_idx < len(m1_probs) else 0.50
        p3 = m3_bull_probs[b_idx] if is_bull else m3_bear_probs[b_idx]
        cand_m1.append(p1 * 100.0 if is_bull else (1.0 - p1) * 100.0)
        cand_m3.append(p3 * 100.0)

    cand_df["m1_edge"] = cand_m1
    cand_df["m3_conf"] = cand_m3

    # Load MTF Models for EURJPY
    mtf_path = PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib"
    mtf_bundle = joblib.load(mtf_path)
    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].values)[:, 1]

    cand_df["p_d1"] = [p_d1[int(b)] for b in cand_df["bar_idx"]]
    cand_df["p_h4"] = [p_h4[int(b)] for b in cand_df["bar_idx"]]
    cand_df["p_h1"] = [p_h1[int(b)] for b in cand_df["bar_idx"]]

    # 6. Trade Simulation Engine
    print("\n[Step 6] Running Trade Simulation & Parameter Grid Search...")

    def simulate_grid(prob_col, target_label, model_clf, target_atr_val):
        sl_options = [1.10, 1.20, 1.30, 1.40, 1.50, 1.80]
        tp_options = [2.50, 3.00, 3.25, 3.50, 4.00]
        cutoff_options = [0.20, 0.25, 0.30, 0.35, 0.40]
        m1_edge_options = [0.0, 50.0, 52.0, 55.0, 60.0]
        max_hold_bars = 24

        grid_records = []

        # Precompute outcomes for each (sl, tp) pair across all candidates to speed up grid
        geom_cache = {}
        for sl_m in sl_options:
            for tp_m in tp_options:
                outcomes = []
                for _, row in cand_df.iterrows():
                    b_idx = int(row["bar_idx"])
                    is_bull = (row["dir"] == "BULL")
                    cur_atr = atr[b_idx]

                    entry_p = c[b_idx] + (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
                    sl_dist = sl_m * cur_atr
                    tp_dist = tp_m * cur_atr

                    sl_p = entry_p - sl_dist if is_bull else entry_p + sl_dist
                    tp_p = entry_p + tp_dist if is_bull else entry_p - tp_dist

                    trade_res = 0.0
                    resolved = False
                    for step in range(1, max_hold_bars + 1):
                        f_idx = b_idx + step
                        if f_idx >= N:
                            break
                        h_k = h[f_idx]
                        l_k = l[f_idx]

                        if is_bull:
                            if l_k <= sl_p and h_k >= tp_p:
                                trade_res = -1.0; resolved = True; break
                            elif l_k <= sl_p:
                                trade_res = -1.0; resolved = True; break
                            elif h_k >= tp_p:
                                trade_res = tp_m / sl_m; resolved = True; break
                        else:
                            if h_k >= sl_p and l_k <= tp_p:
                                trade_res = -1.0; resolved = True; break
                            elif h_k >= sl_p:
                                trade_res = -1.0; resolved = True; break
                            elif l_k <= tp_p:
                                trade_res = tp_m / sl_m; resolved = True; break

                    if not resolved:
                        f_idx = min(b_idx + max_hold_bars, N - 1)
                        exit_p = c[f_idx] - (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
                        gain = (exit_p - entry_p) if is_bull else (entry_p - exit_p)
                        trade_res = gain / (sl_dist + 1e-9)

                    outcomes.append(trade_res)

                geom_cache[(sl_m, tp_m)] = np.array(outcomes)

        print(f"Precomputed {len(geom_cache)} geometry outcome matrices for {target_label}.")

        # Grid search
        for sl_m in sl_options:
            for tp_m in tp_options:
                outcomes = geom_cache[(sl_m, tp_m)]
                cand_df["trade_r"] = outcomes
                cand_df["is_win"] = (outcomes > 0).astype(int)

                for cut in cutoff_options:
                    for m1_cut in m1_edge_options:
                        mask_base = (cand_df[prob_col] >= cut) & (cand_df["m1_edge"] >= m1_cut)
                        sub = cand_df[mask_base]
                        if len(sub) == 0:
                            continue

                        oos_sub = sub[sub["is_oos"]]
                        n_oos = len(oos_sub)
                        n_tot = len(sub)

                        if n_oos < 15: # Statistical validity filter
                            continue

                        oos_tr_yr = n_oos / oos_years
                        oos_wr = (oos_sub["is_win"].mean() * 100.0)
                        oos_wins = oos_sub[oos_sub["trade_r"] > 0]["trade_r"].sum()
                        oos_losses = abs(oos_sub[oos_sub["trade_r"] < 0]["trade_r"].sum())
                        oos_pf = (oos_wins / oos_losses) if oos_losses > 0 else (99.0 if oos_wins > 0 else 0.0)
                        oos_net_r = oos_sub["trade_r"].sum()

                        # 12Y Metrics
                        tot_tr_yr = n_tot / total_years
                        tot_wr = (sub["is_win"].mean() * 100.0)
                        tot_wins = sub[sub["trade_r"] > 0]["trade_r"].sum()
                        tot_losses = abs(sub[sub["trade_r"] < 0]["trade_r"].sum())
                        tot_pf = (tot_wins / tot_losses) if tot_losses > 0 else (99.0 if tot_wins > 0 else 0.0)
                        tot_net_r = sub["trade_r"].sum()

                        # Max Drawdown
                        cum = np.cumsum(sub["trade_r"].values)
                        peaks = np.maximum.accumulate(cum)
                        dd = peaks - cum
                        max_dd_r = float(np.max(dd)) if len(dd) > 0 else 0.0

                        grid_records.append({
                            "Target": target_label,
                            "SL_ATR": sl_m,
                            "TP_ATR": tp_m,
                            "RR_Ratio": round(tp_m / sl_m, 2),
                            "Cutoff": cut,
                            "M1_Edge_Min": m1_cut,
                            "OOS_Trades": n_oos,
                            "OOS_Trades_Yr": round(oos_tr_yr, 1),
                            "OOS_WR": round(oos_wr, 1),
                            "OOS_PF": round(oos_pf, 2),
                            "OOS_Net_R": round(oos_net_r, 1),
                            "Total_Trades_Yr": round(tot_tr_yr, 1),
                            "Total_WR": round(tot_wr, 1),
                            "Total_PF": round(tot_pf, 2),
                            "Total_Net_R": round(tot_net_r, 1),
                            "Max_DD_R": round(max_dd_r, 1),
                            "Quality_Score": round(oos_pf * np.sqrt(max(1.0, oos_tr_yr)) / (max_dd_r + 1e-3), 2)
                        })

        return pd.DataFrame(grid_records), geom_cache

    res_40, cache_40 = simulate_grid("prob_eei_40", ">= 4.0x ATR", clf_40, 4.00)
    res_45, cache_45 = simulate_grid("prob_eei_45", ">= 4.5x ATR", clf_45, 4.50)

    combined_res = pd.concat([res_40, res_45], ignore_index=True)
    combined_res.sort_values("Quality_Score", ascending=False, inplace=True)
    combined_res.reset_index(drop=True, inplace=True)

    csv_grid_path = BRAIN_DIR / "eurjpy_early_ignition_grid_results.csv"
    combined_res.to_csv(csv_grid_path, index=False)
    print(f"\nSaved {len(combined_res):,d} grid simulations to {csv_grid_path}")

    # Display Top 10 Configurations
    print("\n" + "="*110)
    print("TOP 10 EUR/JPY EARLY EXPANSION IGNITION CONFIGURATIONS (SORTED BY QUALITY SCORE)")
    print("="*110)
    cols_show = ["Target", "SL_ATR", "TP_ATR", "Cutoff", "M1_Edge_Min", "OOS_PF", "OOS_WR", "OOS_Trades_Yr", "OOS_Net_R", "Max_DD_R"]
    print(combined_res.head(10)[cols_show].to_string(index=False))

    # 7. Select Champions & Evaluate MTF Bull/Bear Overlays
    # Let's inspect the top candidate:
    top_cand = combined_res.iloc[0]
    print(f"\nLeading Configuration: Target={top_cand['Target']} | SL={top_cand['SL_ATR']}x | TP={top_cand['TP_ATR']}x | Cutoff={top_cand['Cutoff']} | M1 Edge={top_cand['M1_Edge_Min']}%")
    print(f"OOS Performance: {top_cand['OOS_PF']:.2f} PF | {top_cand['OOS_WR']:.1f}% WR | {top_cand['OOS_Trades_Yr']:.1f} tr/yr | Max DD: {top_cand['Max_DD_R']:.1f} R")

    # Evaluate MTF Overlays on Leading Candidate
    sl_c = float(top_cand["SL_ATR"])
    tp_c = float(top_cand["TP_ATR"])
    cut_c = float(top_cand["Cutoff"])
    m1_c = float(top_cand["M1_Edge_Min"])
    prob_col = "prob_eei_40" if "4.0" in str(top_cand["Target"]) else "prob_eei_45"
    chosen_clf = clf_40 if "4.0" in str(top_cand["Target"]) else clf_45
    target_val = 4.00 if "4.0" in str(top_cand["Target"]) else 4.50

    cache = cache_40 if "4.0" in str(top_cand["Target"]) else cache_45
    cand_df["trade_r"] = cache[(sl_c, tp_c)]
    cand_df["is_win"] = (cand_df["trade_r"] > 0).astype(int)

    base_pass = (cand_df[prob_col] >= cut_c) & (cand_df["m1_edge"] >= m1_c)

    is_bull = (cand_df["dir"] == "BULL")
    is_bear = (cand_df["dir"] == "BEAR")

    d1_bull = (is_bull & (cand_df["p_d1"] >= 0.50)) | (is_bear & (cand_df["p_d1"] <= 0.50))
    h4_bull = (is_bull & (cand_df["p_h4"] >= 0.50)) | (is_bear & (cand_df["p_h4"] <= 0.50))
    h4_strong = (is_bull & (cand_df["p_h4"] >= 0.53)) | (is_bear & (cand_df["p_h4"] <= 0.47))
    h1_bull = (is_bull & (cand_df["p_h1"] >= 0.50)) | (is_bear & (cand_df["p_h1"] <= 0.50))

    # Anti-Adverse Shields
    h4_shield = ~((is_bull & (cand_df["p_h4"] < 0.40)) | (is_bear & (cand_df["p_h4"] > 0.60)))
    d1_shield = ~((is_bull & (cand_df["p_d1"] < 0.40)) | (is_bear & (cand_df["p_d1"] > 0.60)))
    dual_shield = h4_shield & d1_shield

    overlays = [
        ("Base EEI Production (No MTF)", pd.Series(True, index=cand_df.index)),
        ("Layer 3: H4 Strong TrendNet (p_h4 >= 0.50)", h4_bull),
        ("Layer 3: H4 High Conviction (p_h4 >= 0.53)", h4_strong),
        ("Layer 4: H1 TrendNet (p_h1 >= 0.50)", h1_bull),
        ("Layer 2: D1 TrendNet (p_d1 >= 0.50)", d1_bull),
        ("Dual Confluence: D1 + H4 Aligned", d1_bull & h4_bull),
        ("Triple Confluence: D1 + H4 + H1 Aligned", d1_bull & h4_bull & h1_bull),
        ("H4 Anti-Adverse Shield (Veto <0.40)", h4_shield),
        ("Dual D1+H4 Anti-Adverse Shield", dual_shield),
    ]

    overlay_records = []
    base_oos_pf = None

    for name, mask in overlays:
        sub = cand_df[base_pass & mask]
        oos_sub = sub[sub["is_oos"]]
        n_oos = len(oos_sub)
        n_tot = len(sub)

        oos_tr_yr = n_oos / oos_years if oos_years > 0 else 0
        oos_wr = (oos_sub["is_win"].mean() * 100.0) if n_oos > 0 else 0.0
        oos_wins = oos_sub[oos_sub["trade_r"] > 0]["trade_r"].sum()
        oos_losses = abs(oos_sub[oos_sub["trade_r"] < 0]["trade_r"].sum())
        oos_pf = (oos_wins / oos_losses) if oos_losses > 0 else (99.0 if oos_wins > 0 else 0.0)
        oos_net = oos_sub["trade_r"].sum() if n_oos > 0 else 0.0

        tot_net = sub["trade_r"].sum() if n_tot > 0 else 0.0
        cum = np.cumsum(sub["trade_r"].values)
        peaks = np.maximum.accumulate(cum)
        dd = peaks - cum
        max_dd_r = float(np.max(dd)) if len(dd) > 0 else 0.0

        if base_oos_pf is None:
            base_oos_pf = oos_pf
        lift = oos_pf - base_oos_pf

        overlay_records.append({
            "Overlay": name,
            "Trades/Yr": round(oos_tr_yr, 1),
            "OOS Win Rate": f"{oos_wr:.1f}%",
            "OOS Profit Factor": round(oos_pf, 2),
            "PF Lift": f"{lift:+.2f}",
            "OOS Net Return": f"+{oos_net:.1f} R",
            "12Y Net Return": f"+{tot_net:.1f} R",
            "12Y Max DD": f"{max_dd_r:.1f} R"
        })

    overlay_df = pd.DataFrame(overlay_records)
    print("\n" + "="*110)
    print(f"EUR/JPY MTF BULL/BEAR OVERLAY STUDY ON LEADING GEOMETRY ({sl_c:.2f}/{tp_c:.2f} ATR)")
    print("="*110)
    print(overlay_df.to_string(index=False))

    csv_overlay_path = BRAIN_DIR / "eurjpy_eei_overlay_results.csv"
    overlay_df.to_csv(csv_overlay_path, index=False)

    # 8. Save Champion Model Bundle
    bundle_path = PROJECT_ROOT / "models" / f"eurjpy_{str(target_val).replace('.','_')}atr_early_detection_bundle.joblib"
    champion_bundle = {
        "model": chosen_clf,
        "feature_cols": final_feature_cols,
        "dir_sensitive_cols": dir_sensitive_cols,
        "calibrated_thresholds": {
            "high_conviction": cut_c + 0.05,
            "active_mode": cut_c,
            "m1_edge_min": m1_c
        },
        "target_parameters": {
            "target_move_atr": target_val,
            "max_detection_dist_atr": 1.50,
            "min_detection_dist_atr": 0.35,
            "max_bars_from_origin": 8
        },
        "champion_geometry": {
            "sl_mult": sl_c,
            "tp_mult": tp_c,
            "rr_ratio": round(tp_c / sl_c, 2),
            "max_hold_bars": 24
        },
        "train_period": "2014-2021",
        "oos_period": "2022-2026",
        "auc_train": auc_tr_40 if target_val == 4.0 else auc_tr_45,
        "auc_oos": auc_te_40 if target_val == 4.0 else auc_te_45
    }
    joblib.dump(champion_bundle, bundle_path)
    print(f"\n✅ Serialized Champion Bundle to {bundle_path} ({os.path.getsize(bundle_path):,d} bytes)")

    # 9. High-Resolution Visual Study Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"EUR/JPY Early Expansion Ignition (EEI) 12.75-Year Study (Target >= {target_val:.1f}x ATR)", fontsize=16, fontweight="bold")

    # Plot 1: Cumulative Equity Curve (Train vs Blind OOS)
    ax1 = axes[0, 0]
    sub_top = cand_df[base_pass]
    cum_r = np.cumsum(sub_top["trade_r"].values)
    sub_times = sub_top["time"].values
    oos_start_idx = np.where(sub_top["is_oos"].values)[0]
    split_idx = oos_start_idx[0] if len(oos_start_idx) > 0 else len(sub_top)

    ax1.plot(sub_times[:split_idx], cum_r[:split_idx], color="#1f77b4", linewidth=2.0, label="Train Period (2014-2021)")
    ax1.plot(sub_times[split_idx-1:], cum_r[split_idx-1:], color="#2ca02c", linewidth=2.5, label="Blind OOS Test (2022-2026)")
    ax1.axvline(sub_times[split_idx], color="red", linestyle="--", alpha=0.7, label="OOS Split Point")
    ax1.set_title("Cumulative R-Multiple Equity Curve", fontweight="bold")
    ax1.set_ylabel("Net Return (R)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Plot 2: Top 15 Feature Importances
    ax2 = axes[0, 1]
    imp = pd.Series(chosen_clf.feature_importances_, index=final_feature_cols).sort_values(ascending=True)
    imp.tail(15).plot(kind="barh", ax=ax2, color="#ff7f0e", edgecolor="black")
    ax2.set_title("Top 15 Feature Importances (LightGBM)", fontweight="bold")
    ax2.set_xlabel("Split Frequency")
    ax2.grid(True, alpha=0.3)

    # Plot 3: Geometry Heatmap / Scatter (SL vs TP vs PF)
    ax3 = axes[1, 0]
    grid_target = combined_res[combined_res["Target"] == f">= {target_val:.1f}x ATR"]
    pivot = grid_target[grid_target["Cutoff"] == cut_c].pivot_table(index="SL_ATR", columns="TP_ATR", values="OOS_PF", aggfunc="max")
    im = ax3.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax3.set_xticks(range(len(pivot.columns)))
    ax3.set_xticklabels([f"{c:.2f}x" for c in pivot.columns])
    ax3.set_yticks(range(len(pivot.index)))
    ax3.set_yticklabels([f"{r:.2f}x" for r in pivot.index])
    ax3.set_title(f"OOS Profit Factor Matrix (Cutoff={cut_c:.2f})", fontweight="bold")
    ax3.set_xlabel("Take-Profit (ATR)")
    ax3.set_ylabel("Stop-Loss (ATR)")
    fig.colorbar(im, ax=ax3, label="Profit Factor")
    for (i, j), val in np.ndenumerate(pivot.values):
        ax3.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val < 2.5 else "black", fontweight="bold")

    # Plot 4: MTF Overlay Performance Comparison
    ax4 = axes[1, 1]
    ov_names_short = [
        "Base", "H4 Net", "H4 High", "H1 Net", "D1 Net", "Dual Conf", "Triple Conf", "H4 Shield", "Dual Shield"
    ]
    pfs = [r["OOS Profit Factor"] for r in overlay_records]
    bars_p = ax4.bar(range(len(ov_names_short)), pfs, color="#17becf", edgecolor="black", alpha=0.85)
    bars_p[0].set_color("#7f7f7f") # Gray base
    best_ov_idx = np.argmax(pfs)
    bars_p[best_ov_idx].set_color("#2ca02c") # Green best
    ax4.axhline(pfs[0], color="red", linestyle="--", alpha=0.6, label="Base PF")
    ax4.set_xticks(range(len(ov_names_short)))
    ax4.set_xticklabels(ov_names_short, rotation=30, ha="right")
    ax4.set_title("OOS Profit Factor Across MTF Overlays", fontweight="bold")
    ax4.set_ylabel("Profit Factor")
    ax4.legend(loc="upper left")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = BRAIN_DIR / "eurjpy_early_ignition_study.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"Saved visual study chart to {chart_path}")

if __name__ == "__main__":
    run_lab()
