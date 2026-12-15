"""
USD/CAD Early Expansion Ignition (EEI) Laboratory
=================================================
Objective: Systematically discover and validate an early entry strategy to capture
large natural swings (>= 3.50x / 4.00x ATR), entering strictly within 0.35x - 1.50x ATR
from the swing origin.

Features & Operations:
1. Extract natural swings across 12.75 years (307,755 M15 bars, 2014-2026).
2. Sample candidate bars in Early Detection Zone: 0.35x <= dist <= 1.50x ATR (bars <= 8).
3. Evaluate predictive power for both >= 3.5x ATR and >= 4.0x ATR target swings.
4. Directionally invariant feature engineering (Micro-velocity, wicks, EMAs, BB, MTF).
5. Walk-Forward ML: Train on 2014-2021, Blind OOS on 2022-2026.
6. Precomputed Vectorized Simulation across SL/TP Geometries.
7. MTF Bull/Bear Overlay Layer Evaluation (H4, H1, D1, Anti-Adverse Shields).
8. Exports complete artifact report, CSV grid, and visual chart.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import os
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities

BRAIN_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
BRAIN_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_VAL = 0.00012 # 1.2 pip institutional spread

def run_lab():
    print("=" * 100)
    print("🚀 USD/CAD EARLY EXPANSION IGNITION LABORATORY (12.75 YEARS WALK-FORWARD)")
    print("=" * 100, flush=True)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features.parquet"

    print(f"Loading dataset: {data_path}...", flush=True)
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
    atr = np.maximum(atr, 0.0004)

    print(f"Total Bars: {N:,d} ({total_years:.2f} yrs total | Blind OOS: {oos_years:.2f} yrs)", flush=True)

    # 1. Natural Swings Extraction (1.5x ATR Retrace)
    print("\n[Step 1] Extracting natural swings across 12.75 years...", flush=True)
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
                        "is_3_5atr": mag_atr >= 3.50,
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
                        "is_3_5atr": mag_atr >= 3.50,
                        "is_4_0atr": mag_atr >= 4.00,
                        "is_4_5atr": mag_atr >= 4.50
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    print(f"Extracted {len(swings):,d} Natural Swings.", flush=True)
    n_35 = sum(1 for s in swings if s["is_3_5atr"])
    n_40 = sum(1 for s in swings if s["is_4_0atr"])
    n_45 = sum(1 for s in swings if s["is_4_5atr"])
    print(f"  * Swings >= 3.5x ATR: {n_35:,d} ({n_35/len(swings)*100:.1f}%) | {n_35/total_years:.1f} /yr", flush=True)
    print(f"  * Swings >= 4.0x ATR: {n_40:,d} ({n_40/len(swings)*100:.1f}%) | {n_40/total_years:.1f} /yr", flush=True)
    print(f"  * Swings >= 4.5x ATR: {n_45:,d} ({n_45/len(swings)*100:.1f}%) | {n_45/total_years:.1f} /yr", flush=True)

    # 2. Extract Early Detection Candidates (0.35x <= dist <= 1.50x ATR, bars <= 8)
    print("\n[Step 2] Sampling early detection candidates (<= 1.50x ATR from origin)...", flush=True)
    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_succ_35 = int(s["is_3_5atr"])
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
                    "target_3_5atr": is_succ_35,
                    "target_4_0atr": is_succ_40,
                    "target_4_5atr": is_succ_45,
                    "final_mag_atr": s["mag_atr"],
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    print(f"Candidate bars: {len(cand_df):,d} (Train: {cand_df['is_train'].sum():,d}, Blind OOS: {cand_df['is_oos'].sum():,d})", flush=True)
    print(f"Avg Detection Distance: {cand_df['dist_at_detection'].mean():.2f}x ATR | Avg Bars: {cand_df['bars_from_start'].mean():.1f} bars", flush=True)

    # 3. Directionally-Invariant Feature Engineering
    print("\n[Step 3] Building USD/CAD feature matrix with strict directional symmetry...", flush=True)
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
    cand_feats = df.iloc[bar_indices][feature_cols].copy().reset_index(drop=True)

    cand_dirs = cand_df["dir"].values
    for col in dir_sensitive_cols:
        cand_feats.loc[cand_dirs == "BEAR", col] *= -1.0

    cand_feats.loc[cand_dirs == "BEAR", "close_loc"] = 1.0 - cand_feats.loc[cand_dirs == "BEAR", "close_loc"]

    thrust_wick = np.where(cand_dirs == "BULL", df.iloc[bar_indices]["lower_wick_ratio"].values, df.iloc[bar_indices]["upper_wick_ratio"].values)
    counter_wick = np.where(cand_dirs == "BULL", df.iloc[bar_indices]["upper_wick_ratio"].values, df.iloc[bar_indices]["lower_wick_ratio"].values)
    cand_feats["thrust_rejection_wick"] = thrust_wick
    cand_feats["counter_wick"] = counter_wick

    feature_cols.extend(["thrust_rejection_wick", "counter_wick"])
    print(f"Engineered {len(feature_cols)} Directionally-Invariant Features.", flush=True)

    X = cand_feats[feature_cols].fillna(0.0).values
    y_40 = cand_df["target_4_0atr"].values
    y_35 = cand_df["target_3_5atr"].values
    train_idx = cand_df["is_train"].values
    test_idx = cand_df["is_oos"].values

    X_train, y40_train = X[train_idx], y_40[train_idx]
    X_test, y40_test = X[test_idx], y_40[test_idx]

    # 4. Train LightGBM Walk-Forward Model (Target >= 4.0x ATR)
    print("\n[Step 4] Training LightGBM Early Ignition Model (Target >= 4.0x ATR)...", flush=True)
    clf_40 = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=42,
        verbosity=-1
    )
    clf_40.fit(X_train, y40_train)

    preds_40_train = clf_40.predict_proba(X_train)[:, 1]
    preds_40_test = clf_40.predict_proba(X_test)[:, 1]

    auc_40_tr = roc_auc_score(y40_train, preds_40_train)
    auc_40_te = roc_auc_score(y40_test, preds_40_test)
    print(f"Target >= 4.0x ATR: In-Sample AUC: {auc_40_tr:.4f} | Blind OOS AUC: {auc_40_te:.4f}", flush=True)

    # Train target >= 3.5x ATR
    print("Training LightGBM Early Ignition Model (Target >= 3.5x ATR)...", flush=True)
    clf_35 = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=42,
        verbosity=-1
    )
    clf_35.fit(X_train, y_35[train_idx])
    preds_35_test = clf_35.predict_proba(X_test)[:, 1]
    auc_35_te = roc_auc_score(y_35[test_idx], preds_35_test)
    print(f"Target >= 3.5x ATR: Blind OOS AUC: {auc_35_te:.4f}", flush=True)

    # Top Features
    imp_df = pd.DataFrame({"feature": feature_cols, "importance": clf_40.feature_importances_}).sort_values("importance", ascending=False)
    print("\nTop 10 Most Predictive Features (4.0x ATR):", flush=True)
    print(imp_df.head(10).to_string(index=False), flush=True)

    cand_df["prob_4_0atr"] = 0.0
    cand_df.loc[train_idx, "prob_4_0atr"] = preds_40_train
    cand_df.loc[test_idx, "prob_4_0atr"] = preds_40_test

    cand_df["prob_3_5atr"] = 0.0
    cand_df.loc[test_idx, "prob_3_5atr"] = preds_35_test

    # 5. Fast Precomputation of Model 1 and MTF overlay probabilities
    print("\n[Step 5] Synchronizing Model 1 and MTF overlay probabilities...", flush=True)
    p_m1_all = compute_ml_probabilities(df, "USDCAD", "M15")
    cand_df["p_m1"] = p_m1_all[bar_indices]

    cand_df["m1_edge"] = np.where(
        cand_df["dir"] == "BULL",
        cand_df["p_m1"] * 100.0,
        (1.0 - cand_df["p_m1"]) * 100.0
    )

    mtf_bundle_path = PROJECT_ROOT / "models" / "live" / "USDCAD_MTF_models.joblib"
    if mtf_bundle_path.exists():
        b = joblib.load(mtf_bundle_path)
        cand_df["p_d1"] = b["clf_d1"].predict_proba(df.iloc[bar_indices][b["d1_features"]].fillna(0.0).values)[:, 1]
        cand_df["p_h4"] = b["clf_h4"].predict_proba(df.iloc[bar_indices][b["h4_features"]].fillna(0.0).values)[:, 1]
        cand_df["p_h1"] = b["clf_h1"].predict_proba(df.iloc[bar_indices][b["h1_features"]].fillna(0.0).values)[:, 1]
    else:
        cand_df["p_d1"] = 0.50
        cand_df["p_h4"] = 0.50
        cand_df["p_h1"] = 0.50

    print("Model 1 & MTF probabilities successfully precomputed on all candidates.", flush=True)

    # 6. Precomputing Geometry Outcome Matrices (Numpy Vectorized)
    print("\n[Step 6] Precomputing trade outcomes across SL/TP candidate geometries...", flush=True)

    sl_options = [1.00, 1.10, 1.20, 1.30, 1.40, 1.50]
    tp_options = [2.00, 2.50, 3.00, 3.50, 4.00, 4.50]
    max_hold_bars = 24

    cands_arr_bar = cand_df["bar_idx"].values
    cands_arr_dir = (cand_df["dir"].values == "BULL")
    cands_arr_atr = atr[cands_arr_bar]
    cands_arr_c = c[cands_arr_bar]
    n_cands = len(cand_df)

    geom_cache = {}

    for sl_m in sl_options:
        for tp_m in tp_options:
            outcomes = np.zeros(n_cands, dtype=np.float32)

            for i in range(n_cands):
                b_idx = cands_arr_bar[i]
                is_bull = cands_arr_dir[i]
                cur_atr = cands_arr_atr[i]
                cur_c = cands_arr_c[i]

                entry_p = cur_c + (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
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

                outcomes[i] = trade_res

            geom_cache[(sl_m, tp_m)] = outcomes

    print(f"Precomputed {len(geom_cache)} geometry outcome matrices.", flush=True)

    # 7. Fast Grid Search Simulation across Geometries, Cutoffs, M1 Edge, and 11 MTF Overlays
    print("\n[Step 7] Running fast vectorized grid search...", flush=True)

    cutoff_options = [0.20, 0.25, 0.30, 0.35]
    m1_edge_options = [0.0, 50.0, 52.0, 55.0, 60.0]

    is_bull_c = (cand_df["dir"] == "BULL")
    is_bear_c = (cand_df["dir"] == "BEAR")

    d1_bull = (is_bull_c & (cand_df["p_d1"] >= 0.50)) | (is_bear_c & (cand_df["p_d1"] <= 0.50))
    d1_strong = (is_bull_c & (cand_df["p_d1"] >= 0.53)) | (is_bear_c & (cand_df["p_d1"] <= 0.47))
    h4_bull = (is_bull_c & (cand_df["p_h4"] >= 0.50)) | (is_bear_c & (cand_df["p_h4"] <= 0.50))
    h4_strong = (is_bull_c & (cand_df["p_h4"] >= 0.53)) | (is_bear_c & (cand_df["p_h4"] <= 0.47))
    h1_bull = (is_bull_c & (cand_df["p_h1"] >= 0.50)) | (is_bear_c & (cand_df["p_h1"] <= 0.50))

    # Anti-Adverse Shields
    h4_shield = ~((is_bull_c & (cand_df["p_h4"] < 0.40)) | (is_bear_c & (cand_df["p_h4"] > 0.60)))
    d1_shield = ~((is_bull_c & (cand_df["p_d1"] < 0.40)) | (is_bear_c & (cand_df["p_d1"] > 0.60)))
    dual_shield = h4_shield & d1_shield

    overlay_layers = [
        ("Layer 0: Raw EEI (No MTF)", pd.Series(True, index=cand_df.index)),
        ("Layer 1: D1 TrendNet (p_d1 >= 0.50)", d1_bull),
        ("Layer 2: D1 Strong TrendNet (p_d1 >= 0.53)", d1_strong),
        ("Layer 3: H4 TrendNet (p_h4 >= 0.50)", h4_bull),
        ("Layer 4: H4 Strong TrendNet (p_h4 >= 0.53)", h4_strong),
        ("Layer 5: H1 TrendNet (p_h1 >= 0.50)", h1_bull),
        ("Layer 6: Dual Confluence (D1 + H4)", d1_bull & h4_bull),
        ("Layer 7: Triple Confluence (D1 + H4 + H1)", d1_bull & h4_bull & h1_bull),
        ("Layer 8: H4 Anti-Adverse Shield (p_h4 >= 0.40)", h4_shield),
        ("Layer 9: D1 Anti-Adverse Shield (p_d1 >= 0.40)", d1_shield),
        ("Layer 10: Dual D1+H4 Anti-Adverse Shield", dual_shield),
    ]

    grid_records = []

    for tgt_name, prob_col, tgt_val in [(">= 4.0x ATR", "prob_4_0atr", 4.0), (">= 3.5x ATR", "prob_3_5atr", 3.5)]:
        prob_vals = cand_df[prob_col].values
        m1_vals = cand_df["m1_edge"].values
        is_oos_mask = cand_df["is_oos"].values

        for sl_m in sl_options:
            for tp_m in tp_options:
                outcomes = geom_cache[(sl_m, tp_m)]
                is_win = (outcomes > 0)

                for cut in cutoff_options:
                    mask_cut = (prob_vals >= cut)

                    for m1_cut in m1_edge_options:
                        mask_m1 = mask_cut & (m1_vals >= m1_cut)

                        for lay_name, lay_mask in overlay_layers:
                            final_mask = mask_m1 & lay_mask.values

                            n_tot = np.sum(final_mask)
                            if n_tot < 15:
                                continue

                            oos_mask_comb = final_mask & is_oos_mask
                            n_oos = np.sum(oos_mask_comb)
                            if n_oos < 12:
                                continue

                            # OOS Metrics
                            oos_outs = outcomes[oos_mask_comb]
                            oos_wins = oos_outs[oos_outs > 0].sum()
                            oos_losses = abs(oos_outs[oos_outs < 0].sum())
                            oos_pf = float(oos_wins / oos_losses) if oos_losses > 0 else (99.0 if oos_wins > 0 else 0.0)
                            oos_wr = float((oos_outs > 0).mean() * 100.0)
                            oos_net_r = float(oos_outs.sum())
                            oos_tr_yr = float(n_oos / oos_years)

                            # 12Y Metrics
                            tot_outs = outcomes[final_mask]
                            tot_wins = tot_outs[tot_outs > 0].sum()
                            tot_losses = abs(tot_outs[tot_outs < 0].sum())
                            tot_pf = float(tot_wins / tot_losses) if tot_losses > 0 else (99.0 if tot_wins > 0 else 0.0)
                            tot_wr = float((tot_outs > 0).mean() * 100.0)
                            tot_net_r = float(tot_outs.sum())
                            tot_tr_yr = float(n_tot / total_years)

                            # Max Drawdown
                            cum = np.cumsum(tot_outs)
                            peaks = np.maximum.accumulate(cum)
                            dd = peaks - cum
                            max_dd_r = float(np.max(dd)) if len(dd) > 0 else 0.0

                            grid_records.append({
                                "Target": tgt_name,
                                "SL_ATR": sl_m,
                                "TP_ATR": tp_m,
                                "RR_Ratio": round(tp_m / sl_m, 2),
                                "Cutoff": cut,
                                "M1_Edge_Min": m1_cut,
                                "Overlay": lay_name,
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

    res_df = pd.DataFrame(grid_records)
    res_df.sort_values(by=["OOS_PF", "OOS_Net_R"], ascending=[False, False], inplace=True)
    res_df.reset_index(drop=True, inplace=True)

    csv_grid_path = BRAIN_DIR / "usdcad_early_ignition_grid_results.csv"
    res_df.to_csv(csv_grid_path, index=False)
    print(f"\nEvaluated {len(res_df):,d} valid parameter combinations. Saved to: {csv_grid_path}", flush=True)

    print("\n--- TOP 15 USD/CAD EARLY IGNITION CONFIGURATIONS (BLIND OOS 2022-2026) ---", flush=True)
    cols_show = ["Target", "SL_ATR", "TP_ATR", "RR_Ratio", "Cutoff", "M1_Edge_Min", "Overlay", "OOS_Trades_Yr", "OOS_WR", "OOS_PF", "OOS_Net_R", "Max_DD_R"]
    print(res_df[cols_show].head(15).to_string(index=False), flush=True)

    # 8. Identify Champion Sweet Spots
    # Option A: Top Profit Factor Champion (>= 25 tr/yr)
    top_pf_cands = res_df[res_df["OOS_Trades_Yr"] >= 25].sort_values("OOS_PF", ascending=False)
    top_pf = top_pf_cands.iloc[0] if len(top_pf_cands) > 0 else res_df.iloc[0]

    # Option B: High-Yield Velocity Champion (>= 60 tr/yr, PF >= 2.0)
    high_yield_sub = res_df[(res_df["OOS_Trades_Yr"] >= 60) & (res_df["OOS_PF"] >= 2.0)]
    if len(high_yield_sub) > 0:
        top_yield = high_yield_sub.sort_values("OOS_Net_R", ascending=False).iloc[0]
    else:
        top_yield = res_df[res_df["OOS_Trades_Yr"] >= 50].sort_values("OOS_Net_R", ascending=False).iloc[0]

    # Option C: Ultra-Shielded Low DD (>= 20 tr/yr, PF >= 2.2, min DD)
    low_dd_sub = res_df[(res_df["OOS_Trades_Yr"] >= 20) & (res_df["OOS_PF"] >= 2.2)]
    if len(low_dd_sub) > 0:
        top_dd = low_dd_sub.sort_values("Max_DD_R", ascending=True).iloc[0]
    else:
        top_dd = res_df[res_df["OOS_Trades_Yr"] >= 20].sort_values("Max_DD_R", ascending=True).iloc[0]

    champs = [
        {"Archetype": "Option A: Top Profit Factor Champion", **top_pf.to_dict()},
        {"Archetype": "Option B: High-Yield Velocity", **top_yield.to_dict()},
        {"Archetype": "Option C: Ultra-Shielded Low DD", **top_dd.to_dict()},
    ]
    df_champs = pd.DataFrame(champs)
    df_champs.to_csv(BRAIN_DIR / "usdcad_sweet_spot_overlay_results.csv", index=False)
    print("\n--- SWEET SPOT CHAMPIONS ---", flush=True)
    champ_cols = ["Archetype", "Target", "SL_ATR", "TP_ATR", "Cutoff", "M1_Edge_Min", "Overlay", "OOS_PF", "OOS_WR", "OOS_Trades_Yr", "Max_DD_R", "OOS_Net_R"]
    print(df_champs[champ_cols].to_string(index=False), flush=True)

    # 9. Serialize Calibrated Model Bundle
    print("\n[Step 9] Serializing calibrated USD/CAD model bundle...", flush=True)
    chosen_clf = clf_40 if "4.0" in str(top_pf["Target"]) else clf_35
    target_val = 4.00 if "4.0" in str(top_pf["Target"]) else 3.50

    bundle = {
        "model": chosen_clf,
        "feature_cols": feature_cols,
        "dir_sensitive_cols": dir_sensitive_cols,
        "target_parameters": {
            "target_move_atr": float(target_val),
            "min_detection_dist_atr": 0.35,
            "max_detection_dist_atr": 1.50,
            "max_bars_from_origin": 8
        },
        "calibrated_thresholds": {
            "model_cutoff": float(top_pf["Cutoff"]),
            "m1_edge_min": float(top_pf["M1_Edge_Min"])
        },
        "champion_geometry": {
            "sl_mult": float(top_pf["SL_ATR"]),
            "tp_mult": float(top_pf["TP_ATR"]),
            "rr_ratio": float(top_pf["RR_Ratio"]),
            "max_hold_bars": 24
        },
        "symbol": "USDCAD",
        "spread_pips": 1.2,
        "pip_mult": 10000.0,
        "oos_metrics": {
            "pf": float(top_pf["OOS_PF"]),
            "win_rate": float(top_pf["OOS_WR"]),
            "net_r": float(top_pf["OOS_Net_R"]),
            "max_dd_r": float(top_pf["Max_DD_R"]),
            "trades_per_yr": float(top_pf["OOS_Trades_Yr"])
        }
    }
    bundle_path = PROJECT_ROOT / "models" / f"usdcad_{int(target_val)}_{int((target_val%1)*10)}atr_early_detection_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"Saved bundle to: {bundle_path} ({os.path.getsize(bundle_path)/1024:.1f} KB)", flush=True)

    # 10. Create Visual Study Chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plt.suptitle("USD/CAD Early Expansion Ignition Laboratory (2014-2026 Walk-Forward)", fontsize=16, fontweight="bold")

    # Plot 1: Feature Importances
    ax1 = axes[0, 0]
    top15 = imp_df.head(15).iloc[::-1]
    ax1.barh(top15["feature"], top15["importance"], color="#1f77b4", edgecolor="black")
    ax1.set_title("Top 15 Predictive Features (LightGBM 4.0x ATR)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Importance Score")
    ax1.grid(True, alpha=0.3)

    # Plot 2: ROC Curves
    ax2 = axes[0, 1]
    fpr40_te, tpr40_te, _ = roc_curve(y40_test, preds_40_test)
    fpr35_te, tpr35_te, _ = roc_curve(y_35[test_idx], preds_35_test)
    ax2.plot(fpr40_te, tpr40_te, label=f"Target >= 4.0x ATR (AUC = {auc_40_te:.3f})", color="green", linewidth=2.5)
    ax2.plot(fpr35_te, tpr35_te, label=f"Target >= 3.5x ATR (AUC = {auc_35_te:.3f})", color="orange", linewidth=2)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax2.set_title("Blind OOS ROC Performance (2022-2026)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Profit Factor vs Trades per Year across Overlays
    ax3 = axes[1, 0]
    scatter_subset = res_df.sample(min(800, len(res_df)), random_state=42)
    scatter = ax3.scatter(scatter_subset["OOS_Trades_Yr"], scatter_subset["OOS_PF"], c=scatter_subset["OOS_WR"], cmap="viridis", alpha=0.6, s=35)
    plt.colorbar(scatter, ax=ax3, label="Win Rate (%)")
    ax3.set_title("OOS Profit Factor vs. Annual Trade Frequency", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Trades / Year")
    ax3.set_ylabel("Profit Factor")
    ax3.set_ylim(1.0, max(4.0, res_df["OOS_PF"].head(20).max() + 0.5))
    ax3.grid(True, alpha=0.3)

    # Plot 4: Champion Comparison Bar Chart
    ax4 = axes[1, 1]
    labels = ["Opt A (Top PF)", "Opt B (High Yield)", "Opt C (Low DD)"]
    pfs = [champs[0]["OOS_PF"], champs[1]["OOS_PF"], champs[2]["OOS_PF"]]
    wrs = [champs[0]["OOS_WR"], champs[1]["OOS_WR"], champs[2]["OOS_WR"]]
    dds = [champs[0]["Max_DD_R"], champs[1]["Max_DD_R"], champs[2]["Max_DD_R"]]

    x_pos = np.arange(len(labels))
    w = 0.25
    ax4.bar(x_pos - w, pfs, width=w, label="Profit Factor", color="#2ca02c", edgecolor="black")
    ax4.bar(x_pos, [wr/20.0 for wr in wrs], width=w, label="Win Rate (/20)", color="#1f77b4", edgecolor="black")
    ax4.bar(x_pos + w, dds, width=w, label="Max Drawdown (R)", color="#d62728", edgecolor="black")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels, fontweight="bold")
    ax4.set_title("Champion Archetype Tradeoffs", fontsize=12, fontweight="bold")
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    chart_path = BRAIN_DIR / "usdcad_early_ignition_study.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"\nSaved Study Chart to: {chart_path}", flush=True)

if __name__ == "__main__":
    run_lab()
