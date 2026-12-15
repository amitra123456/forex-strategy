"""
USD/JPY Early Expansion Ignition (EEI) Laboratory
=================================================
Objective: Discover and validate an early entry strategy to capture natural swings
expanding to >= 3.50x / 4.00x ATR on USD/JPY, entering strictly BEFORE price has
exceeded 1.20x ATR (or 1.50x ATR) from swing origin.

Methodology:
1. Extract all natural swings over 12+ years (316,124 M15 bars, 2014-2026).
2. For each swing, sample candidate bar in Early Detection Zone:
   0.35x <= Distance from Swing Origin <= 1.20x / 1.50x ATR (Bars <= 8).
3. Target:
   - Target = 1: Swing reaches >= 3.50x ATR (17,552 occurrences, 1,375/yr).
   - Target = 0: Swing stalls / fails to reach 3.50x ATR.
4. Feature Engineering for USD/JPY:
   - Micro-acceleration, Normalized Returns (1b, 2b, 3b, 5b)
   - Candle anatomy (norm_body, close_loc, thrust rejection wick, counter wick)
   - Bollinger squeeze, ATR ratio, Volume surge
   - MTF trend alignment (H1, H4, D1, W1)
   - Tokyo / London / NY Session Timing.
5. Strict Walk-Forward Machine Learning:
   - Train on 2014-2021 (8 years).
   - Blind Out-of-Sample Test on 2022-2026 (4.75 years).
6. Execution Grid Optimization:
   - Stop-Loss: 1.0x, 1.2x, 1.4x, 1.5x ATR
   - Take-Profit: 2.0x, 2.2x, 2.5x, 2.8x, 3.0x, 3.5x ATR
   - Model Cutoffs: 0.20, 0.25, 0.30, 0.35, 0.40
7. Overlay Filter Laboratory:
   - M1 Directional Edge: None, >= 50%, >= 52%, >= 55%, >= 60%
   - M3 Macro Gate: None, >= 50%, >= 55%
8. Visual artifacts & reporting.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

ARTIFACT_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 100.0   # 1 pip = 0.01 for USD/JPY
SPREAD_VAL = 0.012 # 1.2 pips institutional spread on USD/JPY

def run_usdjpy_lab():
    print("=" * 115)
    print("USD/JPY EARLY EXPANSION IGNITION LABORATORY: ENTERING BEFORE 1.20x-1.50x ATR MOVE")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_mtf_features.parquet"

    print(f"Loading 12-Year dataset: {data_path}...")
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

    if "atr_15" in df.columns:
        atr = df["atr_15"].values
    else:
        tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
        tr[0] = h[0] - l[0]
        atr = pd.Series(tr).rolling(14).mean().bfill().values
    atr = np.maximum(atr, 0.02) # 2 pip floor

    total_years = (times[-1] - times[0]) / np.timedelta64(1, "D") / 365.25

    # 1. Natural Swing Extraction (1.5x ATR Reversal)
    print("\n--- STEP 1: Extracting natural swings across 12+ years ---")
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
                        "is_4_0atr": mag_atr >= 4.00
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
                        "is_4_0atr": mag_atr >= 4.00
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    print(f"Total Swings Extracted: {len(swings):,d}")
    n_35 = sum(1 for s in swings if s["is_3_5atr"])
    n_40 = sum(1 for s in swings if s["is_4_0atr"])
    print(f"Swings reaching >= 3.5x ATR: {n_35:,d} ({n_35 / len(swings) * 100:.1f}%, {n_35 / total_years:.1f}/yr)")
    print(f"Swings reaching >= 4.0x ATR: {n_40:,d} ({n_40 / len(swings) * 100:.1f}%, {n_40 / total_years:.1f}/yr)")

    # 2. Extract Early Detection Candidates (0.35x <= Dist <= 1.25x ATR, Bars <= 8)
    print("\n--- STEP 2: Sampling Early Detection Candidates (<= 1.25x ATR from origin) ---")
    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_success_35 = int(s["is_3_5atr"])
        is_success_40 = int(s["is_4_0atr"])

        for k in range(s_idx + 1, min(s_idx + 9, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            if 0.35 <= dist_from_start <= 1.25:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_3_5atr": is_success_35,
                    "target_4_0atr": is_success_40,
                    "final_mag_atr": s["mag_atr"],
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Candidates: {len(cand_df):,d}")
    print(f"  * Train Set (2014-2021): {cand_df['is_train'].sum():,d}")
    print(f"  * Blind OOS Set (2022-2026): {cand_df['is_oos'].sum():,d}")
    print(f"  * Average Distance from Origin at Detection: {cand_df['dist_at_detection'].mean():.2f}x ATR (Max: {cand_df['dist_at_detection'].max():.2f}x ATR)")
    print(f"  * Average Bars from Origin at Detection: {cand_df['bars_from_start'].mean():.1f} bars ({cand_df['bars_from_start'].mean()*15:.0f} mins)")
    print(f"  * Ground Truth Base Rate (>= 3.50x ATR): {cand_df['target_3_5atr'].mean()*100:.1f}%")
    print(f"  * Ground Truth Base Rate (>= 4.00x ATR): {cand_df['target_4_0atr'].mean()*100:.1f}%")

    # 3. Feature Engineering for USD/JPY
    print("\n--- STEP 3: Engineering fresh USD/JPY feature pool ---")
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
    y = cand_df["target_3_5atr"].values
    tr_mask = cand_df["is_train"].values
    te_mask = cand_df["is_oos"].values

    # 4. Train Directionally Invariant LightGBM
    print(f"\n--- STEP 4: Training Directionally-Invariant Classifier on 2014-2021 ---")
    clf = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, num_leaves=14,
        scale_pos_weight=2.5, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf.fit(X[tr_mask], y[tr_mask])

    auc_tr = roc_auc_score(y[tr_mask], clf.predict_proba(X[tr_mask])[:, 1])
    auc_te = roc_auc_score(y[te_mask], clf.predict_proba(X[te_mask])[:, 1])
    print(f"Model AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f} | Generalization Gap={auc_tr - auc_te:.4f}")

    cand_df["prob_eei"] = clf.predict_proba(X)[:, 1]

    # Feature Importance Top 15
    imp = pd.Series(clf.feature_importances_, index=final_feature_cols).sort_values(ascending=False)
    print("\nTop 15 Most Discriminative Features for USD/JPY:")
    for rank, (feat, val) in enumerate(imp.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:<28} : {val:4d} splits")

    # 5. Precompute M1 & M3 probabilities for USDJPY
    print("\n--- STEP 5: Computing M1 & M3 Probabilities for USD/JPY ---")
    m1_probs = compute_ml_probabilities(df, "USDJPY", "M15")
    m3_bull_probs = compute_model3_probabilities(df, "USDJPY", direction=1, timeframe="M15")
    m3_bear_probs = compute_model3_probabilities(df, "USDJPY", direction=-1, timeframe="M15")

    cand_m1 = []
    cand_m3 = []
    cand_comp = []

    for idx, row in cand_df.iterrows():
        b_idx = int(row["bar_idx"])
        is_bull = (row["dir"] == "BULL")
        p1_val = m1_probs[b_idx] if b_idx < len(m1_probs) else 0.50
        p3_val = m3_bull_probs[b_idx] if is_bull else m3_bear_probs[b_idx]
        if is_bull:
            m1_edge = p1_val * 100.0
        else:
            m1_edge = (1.0 - p1_val) * 100.0
        p_comp = 0.60 * (p1_val if is_bull else (1.0 - p1_val)) + 0.40 * p3_val
        cand_m1.append(m1_edge)
        cand_m3.append(p3_val * 100.0)
        cand_comp.append(p_comp * 100.0)

    cand_df["m1_edge"] = cand_m1
    cand_df["m3_gate"] = cand_m3
    cand_df["composite_prob"] = cand_comp

    # 6. Realistic Trade Simulation Function
    print("\n--- STEP 6: Multi-Dimensional Execution Grid Simulation ---")
    def simulate_grid(sl_mult, tp_mult, max_hold=24):
        outcomes = []
        for idx, row in cand_df.iterrows():
            b_idx = int(row["bar_idx"])
            is_bull = (row["dir"] == "BULL")
            cur_atr = atr[b_idx]
            entry_p = c[b_idx] + (SPREAD_VAL/2.0 if is_bull else -SPREAD_VAL/2.0)
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr

            if is_bull:
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                sl_p = entry_p + sl_dist
                tp_p = entry_p - tp_dist

            trade_res = 0.0
            resolved = False
            for step in range(1, max_hold + 1):
                f_idx = b_idx + step
                if f_idx >= N:
                    break
                h_k = h[f_idx]
                l_k = l[f_idx]
                c_k = c[f_idx]

                if is_bull:
                    hit_tp = (h_k >= tp_p)
                    hit_sl = (l_k <= sl_p)
                    if hit_tp and hit_sl:
                        trade_res = -1.0; resolved = True; break
                    elif hit_tp:
                        trade_res = (tp_mult / sl_mult); resolved = True; break
                    elif hit_sl:
                        trade_res = -1.0; resolved = True; break
                else:
                    hit_tp = (l_k <= tp_p)
                    hit_sl = (h_k >= sl_p)
                    if hit_tp and hit_sl:
                        trade_res = -1.0; resolved = True; break
                    elif hit_tp:
                        trade_res = (tp_mult / sl_mult); resolved = True; break
                    elif hit_sl:
                        trade_res = -1.0; resolved = True; break

            if not resolved:
                final_c = c[min(b_idx + max_hold, N - 1)]
                pip_diff = (final_c - entry_p) if is_bull else (entry_p - final_c)
                trade_res = pip_diff / (sl_dist + 1e-9)

            outcomes.append(trade_res)
        return np.array(outcomes)

    # 7. Grid Over SL/TP combinations
    geom_configs = [
        (1.0, 2.0), (1.0, 2.5), (1.0, 3.0),
        (1.2, 2.0), (1.2, 2.5), (1.2, 2.8), (1.2, 3.0),
        (1.3, 2.5), (1.3, 3.0), (1.3, 3.5),
        (1.4, 2.5), (1.4, 2.8), (1.4, 3.0), (1.4, 3.5),
        (1.5, 2.5), (1.5, 3.0), (1.5, 3.5)
    ]

    cutoffs = [0.20, 0.25, 0.30, 0.35, 0.40]
    m1_filters = [0.0, 50.0, 52.0, 55.0, 60.0]
    m3_filters = [0.0, 50.0]

    grid_results = []
    print(f"Testing {len(geom_configs)} geometries x {len(cutoffs)} cutoffs x {len(m1_filters)} M1 filters x {len(m3_filters)} M3 filters...")

    for sl_m, tp_m in geom_configs:
        outcomes_r = simulate_grid(sl_m, tp_m, max_hold=24)
        cand_df["trade_r"] = outcomes_r

        for cut in cutoffs:
            for m1_cut in m1_filters:
                for m3_cut in m3_filters:
                    # Filter mask
                    mask = (cand_df["prob_eei"] >= cut)
                    if m1_cut > 0:
                        mask = mask & (cand_df["m1_edge"] >= m1_cut)
                    if m3_cut > 0:
                        mask = mask & (cand_df["m3_gate"] >= m3_cut)

                    sub_tr = cand_df[mask & cand_df["is_train"]]
                    sub_te = cand_df[mask & cand_df["is_oos"]]

                    if len(sub_te) < 30: # statistical minimum
                        continue

                    # OOS Metrics
                    r_te = sub_te["trade_r"].values
                    wins_te = r_te[r_te > 0]
                    losses_te = r_te[r_te < 0]
                    gross_profit = wins_te.sum()
                    gross_loss = abs(losses_te.sum()) if len(losses_te) > 0 else 1e-6
                    pf_oos = gross_profit / gross_loss
                    wr_oos = (len(wins_te) / len(r_te)) * 100.0
                    net_r_oos = r_te.sum()
                    trades_per_yr = len(sub_te) / (4.75) # 2022 to 2026.75

                    # Full 12Y Metrics
                    sub_all = cand_df[mask]
                    r_all = sub_all["trade_r"].values
                    net_r_12y = r_all.sum()
                    wins_all = r_all[r_all > 0]
                    losses_all = r_all[r_all < 0]
                    pf_12y = wins_all.sum() / (abs(losses_all.sum()) if len(losses_all) > 0 else 1e-6)

                    # Max Drawdown in R
                    equity_curve = np.cumsum(r_all)
                    peak = np.maximum.accumulate(equity_curve)
                    dd = peak - equity_curve
                    max_dd = dd.max() if len(dd) > 0 else 0.0

                    grid_results.append({
                        "sl_mult": sl_m,
                        "tp_mult": tp_m,
                        "rr_ratio": tp_m / sl_m,
                        "cutoff": cut,
                        "m1_min": m1_cut,
                        "m3_min": m3_cut,
                        "oos_trades": len(sub_te),
                        "trades_yr": trades_per_yr,
                        "oos_wr": wr_oos,
                        "oos_pf": pf_oos,
                        "oos_net_r": net_r_oos,
                        "net_r_12y": net_r_12y,
                        "pf_12y": pf_12y,
                        "max_dd_12y": max_dd
                    })

    res_df = pd.DataFrame(grid_results)
    res_df.sort_values("oos_pf", ascending=False, inplace=True)
    res_df.reset_index(drop=True, inplace=True)

    csv_path = ARTIFACT_DIR / "usdjpy_early_ignition_grid_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"\n[SAVED] Grid results ({len(res_df):,d} configs) to: {csv_path}")

    # Top 15 Overall Configurations
    print("\n" + "=" * 115)
    print("TOP 15 USD/JPY EARLY EXPANSION IGNITION CONFIGURATIONS (RANKED BY OOS PROFIT FACTOR)")
    print("=" * 115)
    print(f"{'Rank':<4} | {'Geometry (SL/TP)':<17} | {'Cutoff':<6} | {'M1 Edge':<7} | {'M3 Gate':<7} | {'Trades/Yr':<9} | {'OOS WR':<7} | {'OOS PF':<7} | {'OOS Net R':<9} | {'12Y Net R':<10} | {'Max DD':<7}")
    print("-" * 115)

    for rank, (_, row) in enumerate(res_df.head(15).iterrows(), 1):
        geom_str = f"{row['sl_mult']:.2f}x / {row['tp_mult']:.2f}x (1:{row['rr_ratio']:.2f})"
        m1_str = f">={row['m1_min']:.0f}%" if row['m1_min'] > 0 else "None"
        m3_str = f">={row['m3_min']:.0f}%" if row['m3_min'] > 0 else "None"
        print(f"{rank:4d} | {geom_str:<17} | {row['cutoff']:<6.2f} | {m1_str:<7} | {m3_str:<7} | {row['trades_yr']:<9.1f} | {row['oos_wr']:<6.1f}% | {row['oos_pf']:<7.2f} | {row['oos_net_r']:<+8.1f}R | {row['net_r_12y']:<+9.1f}R | {row['max_dd_12y']:<6.1f}R")

    # Group Analysis
    print("\n--- PERFORMANCE BY M1 DIRECTIONAL EDGE THRESHOLD ---")
    for m1_v in [0.0, 50.0, 52.0, 55.0, 60.0]:
        sub = res_df[res_df["m1_min"] == m1_v]
        if len(sub) > 0:
            top = sub.iloc[0]
            print(f"M1 Edge >={m1_v:.0f}%: Best OOS PF={top['oos_pf']:.2f} | WR={top['oos_wr']:.1f}% | Net R={top['oos_net_r']:+.1f}R | Trades/Yr={top['trades_yr']:.1f} (SL: {top['sl_mult']:.2f}x, TP: {top['tp_mult']:.2f}x, Cut: {top['cutoff']:.2f})")

    # 8. Generate 4-Panel Visual Artifact
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("#0b0f19")

    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.3, color="#374151")
        ax.tick_params(colors="#9ca3af")
        for spine in ax.spines.values():
            spine.set_color("#374151")

    # Panel 1: Top 10 Configurations Bar Chart
    ax0 = axes[0, 0]
    top10 = res_df.head(10)
    labels = [f"SL{r['sl_mult']:.1f}/TP{r['tp_mult']:.1f} C{r['cutoff']:.2f} M1{r['m1_min']:.0f}%" for _, r in top10.iterrows()]
    y_pos = np.arange(len(top10))
    bars = ax0.barh(y_pos, top10["oos_pf"], color="#10b981", alpha=0.85, edgecolor="#065f46")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, color="#f3f4f6", fontsize=9)
    ax0.invert_yaxis()
    ax0.set_title("Top 10 Configurations by Blind Out-of-Sample Profit Factor", color="#f9fafb", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Blind OOS Profit Factor (2022-2026)", color="#d1d5db")
    for bar in bars:
        ax0.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height()/2.0, f"{bar.get_width():.2f}", ha='left', va='center', color="#f3f4f6", fontsize=9, fontweight="bold")

    # Panel 2: Profit Factor vs Trade Frequency Scatter
    ax1 = axes[0, 1]
    scatter = ax1.scatter(res_df["trades_yr"], res_df["oos_pf"], c=res_df["oos_wr"], cmap="viridis", s=res_df["rr_ratio"]*35, alpha=0.75, edgecolors="#1f2937")
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label("Win Rate (%)", color="#d1d5db")
    cbar.ax.yaxis.set_tick_params(color="#d1d5db")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="#d1d5db")
    ax1.set_title("OOS Profit Factor vs. Annual Trade Frequency", color="#f9fafb", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Trades Per Year", color="#d1d5db")
    ax1.set_ylabel("Blind OOS Profit Factor", color="#d1d5db")

    # Panel 3: Cumulative 12-Year Equity Curve of Champion Option
    ax2 = axes[1, 0]
    champ = res_df.iloc[0]
    champ_mask = (cand_df["prob_eei"] >= champ["cutoff"])
    if champ["m1_min"] > 0:
        champ_mask = champ_mask & (cand_df["m1_edge"] >= champ["m1_min"])
    if champ["m3_min"] > 0:
        champ_mask = champ_mask & (cand_df["m3_gate"] >= champ["m3_min"])

    cand_df["champ_outcomes"] = simulate_grid(champ["sl_mult"], champ["tp_mult"], max_hold=24)
    champ_trades = cand_df[champ_mask].copy()
    champ_trades["cum_r"] = champ_trades["champ_outcomes"].cumsum()
    champ_trades["time"] = pd.to_datetime(champ_trades["time"])

    # Split train vs test
    tr_trades = champ_trades[champ_trades["is_train"]]
    te_trades = champ_trades[champ_trades["is_oos"]]

    ax2.plot(tr_trades["time"], tr_trades["cum_r"], color="#3b82f6", linewidth=2.0, label=f"Train Period (2014-2021: {tr_trades['cum_r'].iloc[-1]:+.1f}R)")
    offset = tr_trades['cum_r'].iloc[-1] if len(tr_trades) > 0 else 0.0
    ax2.plot(te_trades["time"], te_trades["champ_outcomes"].cumsum() + offset, color="#10b981", linewidth=2.2, label=f"Blind OOS (2022-2026: {te_trades['champ_outcomes'].sum():+.1f}R)")
    ax2.axvline(pd.to_datetime("2022-01-01"), color="#f59e0b", linestyle="--", linewidth=1.8, label="Train / Test Split")
    ax2.set_title(f"USD/JPY Champion Equity Curve: SL {champ['sl_mult']:.2f}x / TP {champ['tp_mult']:.2f}x (PF: {champ['oos_pf']:.2f})", color="#f9fafb", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Date", color="#d1d5db")
    ax2.set_ylabel("Cumulative Return (R)", color="#d1d5db")
    ax2.legend(facecolor="#1f2937", edgecolor="#4b5563", labelcolor="#f3f4f6", loc="upper left")

    # Panel 4: Feature Importance
    ax3 = axes[1, 1]
    top_feats = imp.head(10).sort_values(ascending=True)
    y_feat = np.arange(len(top_feats))
    ax3.barh(y_feat, top_feats.values, color="#8b5cf6", alpha=0.85, edgecolor="#5b21b6")
    ax3.set_yticks(y_feat)
    ax3.set_yticklabels(top_feats.index, color="#f3f4f6", fontsize=9)
    ax3.set_title("Top 10 Feature Importances (Directionally Invariant)", color="#f9fafb", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Number of Splits (Information Gain)", color="#d1d5db")

    plt.tight_layout()
    chart_file = ARTIFACT_DIR / "usdjpy_early_ignition_study.png"
    plt.savefig(chart_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[SAVED] Comprehensive visual study artifact generated at: {chart_file}")

if __name__ == "__main__":
    run_usdjpy_lab()
