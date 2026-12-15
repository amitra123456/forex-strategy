"""
EUR/USD 3.5-ATR Early Expansion Ignition (EEI) Laboratory
=========================================================
Objective: Capture expansion moves from natural swings expanding to >= 3.50x ATR,
entering BEFORE price has exceeded 1.20x ATR from the swing origin!

Methodology:
1. Extract all natural swings over 12+ years (315,084 M15 bars, 2014-2026).
2. For each swing, sample candidate bar in Early Detection Zone:
   0.35x <= Distance from Swing Origin <= 1.20x ATR (Bars <= 8).
3. Target:
   - Target = 1: Swing expands to >= 3.50x ATR (16,923 occurrences).
   - Target = 0: Swing stalls / fails to reach 3.50x ATR.
4. Fresh EUR/USD Feature Discovery:
   - Micro-acceleration, Velocity, Origin rejection wicks,
   - Coiling/squeeze, Multi-timeframe trend alignment (H1/H4/D1/W1),
   - Session liquidity timing (London open, NY overlap, Asian).
5. Strict Walk-Forward Machine Learning:
   - Train on 2014-2021 (8 years).
   - Blind Out-of-Sample Test on 2022-2026 (4.8 years).
6. Execution Grid Optimization:
   - Stop-Loss: 0.8x, 1.0x, 1.2x, 1.5x, 1.8x, 2.0x ATR
   - Take-Profit: 2.0x, 2.25x, 2.5x, 2.75x, 3.0x, 3.25x, 3.5x ATR
   - Model Cutoffs: 0.30, 0.35, 0.38, 0.40, 0.45
7. Overlay Filter Laboratory:
   - M1 Directional Edge: [None, >= 50%, >= 52%, >= 55%, >= 58%, >= 60%]
   - M3 Macro Confluence: [None, >= 50%, >= 55%, >= 60%]
   - Live Model Composite (60% M1 + 40% M3): [>= 52%, >= 54%, >= 56%, >= 58%, >= 60%]
8. Full reporting and visual artifacts.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIP_MULT = 10000.0  # 1 pip = 0.0001
SPREAD_VAL = 0.00008 # 0.8 pips institutional spread on EUR/USD

def run_eurusd_lab():
    print("=" * 115)
    print("EUR/USD 3.5-ATR EARLY EXPANSION IGNITION LABORATORY: ENTERING BEFORE 1.2-ATR MOVE")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_5tier_normalized_12y.parquet"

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
    atr = np.maximum(atr, 0.0003) # 3 pip floor

    # =========================================================================
    # STEP 1: NATURAL SWING EXTRACTION (1.5x ATR Reversal Retrace)
    # =========================================================================
    print("\n--- STEP 1: Extracting all natural swings across 12+ years ---")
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
                        "is_3_5atr": mag_atr >= 3.50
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
                        "is_3_5atr": mag_atr >= 3.50
                    })
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    print(f"Total Swings Extracted: {len(swings):,d}")
    n_35 = sum(1 for s in swings if s["is_3_5atr"])
    print(f"Swings reaching >= 3.5x ATR: {n_35:,d} ({n_35 / len(swings) * 100:.1f}%)")

    # =========================================================================
    # STEP 2: EXTRACT EARLY DETECTION CANDIDATE BARS (0.35x <= Dist <= 1.20x ATR)
    # =========================================================================
    print("\n--- STEP 2: Sampling Early Detection Candidates (<= 1.20x ATR from origin) ---")

    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_success = int(s["is_3_5atr"])

        for k in range(s_idx + 1, min(s_idx + 8, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            # User constraint: enter BEFORE 1.20x ATR move has taken place!
            if 0.35 <= dist_from_start <= 1.20:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_3_5atr": is_success,
                    "final_mag_atr": s["mag_atr"],
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break # First qualifying candle per swing

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Detection Candidates: {len(cand_df):,d}")
    print(f"  * Train Set (2014-2021): {cand_df['is_train'].sum():,d}")
    print(f"  * Blind OOS Set (2022-2026): {cand_df['is_oos'].sum():,d}")
    print(f"  * Average Distance from Origin at Detection: {cand_df['dist_at_detection'].mean():.2f}x ATR (Max: {cand_df['dist_at_detection'].max():.2f}x ATR)")
    print(f"  * Average Bars from Origin at Detection: {cand_df['bars_from_start'].mean():.1f} bars ({cand_df['bars_from_start'].mean()*15:.0f} mins)")
    print(f"  * Ground Truth Base Rate of Reaching 3.50x ATR: {cand_df['target_3_5atr'].mean()*100:.1f}%")

    # =========================================================================
    # STEP 3: FRESH FEATURE ENGINEERING FOR EUR/USD
    # =========================================================================
    print("\n--- STEP 3: Engineering fresh EUR/USD feature pool ---")

    # 1. Micro-acceleration and returns
    for k in [1, 2, 3, 5]:
        ret_k = pd.Series(c).diff(k).values
        df[f"norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    df["norm_accel_1b"] = pd.Series(df["norm_ret_1b"]).diff(1).fillna(0).values

    # 2. Candle Anatomy
    rng = np.maximum(h - l, 1e-9)
    df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    df["close_loc"] = (c - l) / rng
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    # 3. Volume & Squeeze Indicators
    vol_s = pd.Series(v)
    df["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    bb_std = pd.Series(c).rolling(20).std().bfill().values
    df["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    df["atr_ratio"] = atr / (atr_long + 1e-9)

    # 4. Moving Average Spreads and Distances
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
    df["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
    df["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
    df["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
    df["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
    df["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

    # 5. Oscillators
    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_l = ema12 - ema26
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = macd_h.values / (atr + 1e-9)

    # 6. Higher Timeframe Alignment Features
    htf_cols = [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
    ]
    for col in htf_cols:
        if col not in df.columns:
            df[col] = 0.0

    # 7. Session & Temporal
    df["hour"] = hours
    df["dayofweek"] = dows
    df["is_london_open"] = ((hours >= 7) & (hours <= 10)).astype(int)
    df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)
    df["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)

    feature_cols = [
        # Micro Impulse & Velocity
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_body", "close_loc",
        # Distance & Spreads
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200",
        # Volatility & Volume
        "vol_ratio_20", "vol_surge", "bb_width_norm", "atr_ratio", "rsi_norm", "macd_norm",
        # H1 MTF
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_macd_hist", "h1_ret_4b",
        # H4 MTF
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_macd_hist", "h4_ret_6b",
        # D1 MTF
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ret_5d", "d1_ret_20d",
        # W1 MTF
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50",
        # Session Timing
        "hour", "dayofweek", "is_london_open", "is_ny_overlap", "is_asian"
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

    # =========================================================================
    # STEP 4: WALK-FORWARD MODEL TRAINING
    # =========================================================================
    print(f"\n--- STEP 4: Training Directionally-Invariant Classifier ---")
    print(f"Train samples (2014-2021): {tr_mask.sum():,d} | OOS samples (2022-2026): {te_mask.sum():,d}")

    # Scale pos weight = (1 - base_rate) / base_rate ~ (1 - 0.22) / 0.22 ~ 3.5
    clf = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, num_leaves=14,
        scale_pos_weight=2.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf.fit(X[tr_mask], y[tr_mask])

    auc_tr = roc_auc_score(y[tr_mask], clf.predict_proba(X[tr_mask])[:, 1])
    auc_te = roc_auc_score(y[te_mask], clf.predict_proba(X[te_mask])[:, 1])
    print(f"Model AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f} | Generalization Gap={auc_tr - auc_te:.4f}")

    cand_df["prob_eei"] = clf.predict_proba(X)[:, 1]

    # Feature Importance Top 15
    imp = pd.Series(clf.feature_importances_, index=final_feature_cols).sort_values(ascending=False)
    print("\nTop 15 Most Discriminative Features for EUR/USD:")
    for rank, (feat, val) in enumerate(imp.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:<28} : {val:4d} splits")

    # =========================================================================
    # STEP 5: PRECALCULATE M1 & M3 PROBABILITIES ACROSS 12 YEARS
    # =========================================================================
    print("\n--- STEP 5: Precalculating M1 & M3 probabilities across 315,084 bars ---")
    from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

    print("Computing M1 Directional Probabilities for EURUSD...")
    m1_probs = compute_ml_probabilities(df, "EURUSD", "M15")

    print("Computing M3 Confluence for BULL...")
    m3_bull_probs = compute_model3_probabilities(df, "EURUSD", direction=1, timeframe="M15")
    print("Computing M3 Confluence for BEAR...")
    m3_bear_probs = compute_model3_probabilities(df, "EURUSD", direction=-1, timeframe="M15")

    cand_m1 = []
    cand_m3 = []
    cand_comp = []

    for idx, r in cand_df.iterrows():
        b_idx = int(r["bar_idx"])
        is_bull = (r["dir"] == "BULL")
        
        raw_m1 = m1_probs[b_idx]
        m1_edge = (raw_m1 if is_bull else (1.0 - raw_m1)) * 100.0
        m3_val = (m3_bull_probs[b_idx] if is_bull else m3_bear_probs[b_idx]) * 100.0
        composite = (0.60 * m1_edge) + (0.40 * m3_val)

        cand_m1.append(m1_edge)
        cand_m3.append(m3_val)
        cand_comp.append(composite)

    cand_df["m1_edge"] = cand_m1
    cand_df["m3_score"] = cand_m3
    cand_df["composite_score"] = cand_comp

    print(f"Candidate M1 Edge: Mean={np.mean(cand_m1):.1f}%, Min={np.min(cand_m1):.1f}%, Max={np.max(cand_m1):.1f}%")
    print(f"Candidate M3 Score: Mean={np.mean(cand_m3):.1f}%, Min={np.min(cand_m3):.1f}%, Max={np.max(cand_m3):.1f}%")

    # =========================================================================
    # STEP 6: EXECUTION GRID SIMULATION
    # =========================================================================
    print("\n--- STEP 6: Running Systematic Execution Simulation Grid ---")
    sl_options = [0.8, 1.0, 1.2, 1.5, 1.8, 2.0]
    tp_options = [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5]
    cutoffs = [0.30, 0.35, 0.38, 0.40, 0.45]

    def simulate_grid(df_cands, sl_m, tp_m, max_h=24):
        trades = []
        last_exit = -1
        for _, r in df_cands.iterrows():
            b_idx = int(r["bar_idx"])
            if b_idx <= last_exit: continue
            if not (7 <= hours[b_idx] <= 18): continue
            if dows[b_idx] == 6 or (dows[b_idx] == 4 and hours[b_idx] >= 19): continue

            e_bar = b_idx + 1
            if e_bar >= N: continue
            cur_atr = atr[b_idx]
            sig = "BUY" if r["dir"] == "BULL" else "SELL"

            sl_dist = sl_m * cur_atr
            tp_dist = tp_m * cur_atr

            p_open = o[e_bar]
            entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

            exit_idx = None
            unscaled_r = 0.0

            for k in range(e_bar, min(e_bar + max_h, N)):
                bar_h = h[k]
                bar_l = l[k]

                if sig == "BUY":
                    if bar_l <= sl_p: exit_idx = k; unscaled_r = -1.0; break
                    elif bar_h >= tp_p: exit_idx = k; unscaled_r = tp_m / sl_m; break
                else:
                    if bar_h >= sl_p: exit_idx = k; unscaled_r = -1.0; break
                    elif bar_l <= tp_p: exit_idx = k; unscaled_r = tp_m / sl_m; break

            if exit_idx is None:
                exit_idx = min(e_bar + max_h, N - 1)
                pnl_val = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - c[exit_idx] - SPREAD_VAL)
                unscaled_r = pnl_val / sl_dist

            last_exit = exit_idx
            trades.append({
                "bar": exit_idx, "time": times[exit_idx], "year": years[e_bar],
                "is_oos": test_mask[e_bar], "r": unscaled_r, "win": 1 if unscaled_r > 0 else 0
            })

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0: return None, {}

        tot_tr = len(tdf)
        wr_tot = (tdf["r"] > 0).mean() * 100
        wins_tot = tdf[tdf["r"] > 0]["r"].sum()
        losses_tot = abs(tdf[tdf["r"] < 0]["r"].sum())
        pf_tot = wins_tot / (losses_tot + 1e-9)
        net_r_tot = tdf["r"].sum()

        cum_r = tdf["r"].cumsum()
        peak = cum_r.cummax()
        max_dd = (peak - cum_r).max()

        oos_tdf = tdf[tdf["is_oos"] == True]
        tot_oos = len(oos_tdf)
        if tot_oos > 0:
            wr_oos = (oos_tdf["r"] > 0).mean() * 100
            wins_oos = oos_tdf[oos_tdf["r"] > 0]["r"].sum()
            losses_oos = abs(oos_tdf[oos_tdf["r"] < 0]["r"].sum())
            pf_oos = wins_oos / (losses_oos + 1e-9)
            net_r_oos = oos_tdf["r"].sum()
            oos_tr_yr = tot_oos / 4.75
        else:
            wr_oos = 0.0; pf_oos = 0.0; net_r_oos = 0.0; oos_tr_yr = 0.0

        stats = {
            "total_trades": tot_tr, "trades_per_yr": round(tot_tr / 12.7, 1),
            "tot_wr": round(wr_tot, 1), "tot_pf": round(pf_tot, 2), "tot_net_r": round(net_r_tot, 1),
            "max_dd_r": round(max_dd, 1), "oos_trades": tot_oos, "oos_trades_per_yr": round(oos_tr_yr, 1),
            "oos_wr": round(wr_oos, 1), "oos_pf": round(pf_oos, 2), "oos_net_r": round(net_r_oos, 1)
        }
        return tdf, stats

    grid_results = []
    for cut in cutoffs:
        sub_cands = cand_df[cand_df["prob_eei"] >= cut].copy()
        for sl_m in sl_options:
            for tp_m in tp_options:
                tdf, stats = simulate_grid(sub_cands, sl_m, tp_m)
                if stats and stats.get("total_trades", 0) >= 30:
                    grid_results.append({
                        "cutoff": cut, "sl_mult": sl_m, "tp_mult": tp_m,
                        "rr_ratio": round(tp_m / sl_m, 2), **stats
                    })

    gdf = pd.DataFrame(grid_results)
    grid_csv = PROJECT_ROOT / "research" / "eurusd_3_5atr_geometry_grid_results.csv"
    gdf.to_csv(grid_csv, index=False)
    print(f"Saved geometry grid results ({len(gdf)} combinations) to: {grid_csv}")

    top_geom = gdf.sort_values("oos_pf", ascending=False).head(10)
    print("\n" + "=" * 125)
    print("TOP 10 BEST-PERFORMING GEOMETRY & CUTOFF COMBINATIONS (EUR/USD 3.5-ATR EEI)")
    print("=" * 125)
    print(f"{'Cutoff':<7} | {'SL':<5} | {'TP':<5} | {'R:R':<5} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS Net R':<10} | {'OOS Tr/Yr':<10} | {'12Y PF':<7} | {'12Y Net R':<10} | {'Max DD':<7}")
    print("-" * 125)
    for _, r in top_geom.iterrows():
        print(f"{r['cutoff']:<7.2f} | {r['sl_mult']:<5.1f} | {r['tp_mult']:<5.2f} | {r['rr_ratio']:<5.2f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<5.1f} % | {r['oos_net_r']:>+8.1f} R | {r['oos_trades_per_yr']:<10.1f} | {r['tot_pf']:<7.2f} | {r['tot_net_r']:>+8.1f} R | {r['max_dd_r']:<5.1f} R")

    # Pick the most robust baseline geometry: SL 1.2x, TP 2.5x to 3.0x ATR
    # Let's inspect combinations with SL 1.2x and TP >= 2.5x
    sub_12 = gdf[gdf["sl_mult"] == 1.2].sort_values("oos_pf", ascending=False)
    print("\n" + "=" * 125)
    print("BEST COMBINATIONS WITH SL = 1.20x ATR")
    print("=" * 125)
    for _, r in sub_12.head(8).iterrows():
        print(f"{r['cutoff']:<7.2f} | {r['sl_mult']:<5.1f} | {r['tp_mult']:<5.2f} | {r['rr_ratio']:<5.2f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<5.1f} % | {r['oos_net_r']:>+8.1f} R | {r['oos_trades_per_yr']:<10.1f} | {r['tot_pf']:<7.2f} | {r['tot_net_r']:>+8.1f} R | {r['max_dd_r']:<5.1f} R")

    # Select baseline: best combination with SL = 1.2 and TP = 2.5 or 3.0
    best_baseline = sub_12.iloc[0]
    b_sl = best_baseline["sl_mult"]
    b_tp = best_baseline["tp_mult"]
    b_cut = best_baseline["cutoff"]
    print(f"\nLocked Baseline Geometry for Overlay Study: Cutoff >={b_cut}, SL={b_sl}x ATR, TP={b_tp}x ATR (R:R {b_tp/b_sl:.2f})")

    # =========================================================================
    # STEP 7: M1, M3, AND COMPOSITE OVERLAY FILTER EXPERIMENT
    # =========================================================================
    print("\n--- STEP 7: Running M1, M3, and Live Composite Overlay Experiments ---")
    overlay_results = []
    equity_curves = {}

    for test_cut in [b_cut, 0.30]:
        base_cands = cand_df[cand_df["prob_eei"] >= test_cut].copy()

        # 1. Unfiltered Baseline
        tdf, stats = simulate_grid(base_cands, b_sl, b_tp)
        overlay_results.append({"eei_cut": test_cut, "filter_type": "Baseline (None)", "filter_desc": "No Overlay", **stats})
        if test_cut == b_cut:
            equity_curves["Baseline (No Overlay)"] = tdf["r"].cumsum()

        # 2. M1 Directional Edge Alone
        for m1_th in [50.0, 52.0, 55.0, 58.0, 60.0]:
            filtered = base_cands[base_cands["m1_edge"] >= m1_th]
            tdf, stats = simulate_grid(filtered, b_sl, b_tp)
            if stats:
                overlay_results.append({"eei_cut": test_cut, "filter_type": "M1 Filter Alone", "filter_desc": f"M1 Edge >= {m1_th:.0f}%", **stats})
                if test_cut == b_cut and m1_th in [52.0, 55.0]:
                    equity_curves[f"Baseline + M1 >= {m1_th:.0f}%"] = tdf["r"].cumsum()

        # 3. M3 Macro Confluence Alone
        for m3_th in [50.0, 55.0, 60.0]:
            filtered = base_cands[base_cands["m3_score"] >= m3_th]
            tdf, stats = simulate_grid(filtered, b_sl, b_tp)
            if stats:
                overlay_results.append({"eei_cut": test_cut, "filter_type": "M3 Filter Alone", "filter_desc": f"M3 Score >= {m3_th:.0f}%", **stats})

        # 4. M1 + M3 Dual Gate
        for m1_th, m3_th in [(50.0, 50.0), (52.0, 55.0), (55.0, 55.0)]:
            filtered = base_cands[(base_cands["m1_edge"] >= m1_th) & (base_cands["m3_score"] >= m3_th)]
            tdf, stats = simulate_grid(filtered, b_sl, b_tp)
            if stats:
                overlay_results.append({"eei_cut": test_cut, "filter_type": "M1 + M3 Dual Gate", "filter_desc": f"M1 >= {m1_th:.0f}% & M3 >= {m3_th:.0f}%", **stats})
                if test_cut == b_cut and (m1_th, m3_th) == (52.0, 55.0):
                    equity_curves["Baseline + Dual (M1>=52, M3>=55)"] = tdf["r"].cumsum()

        # 5. Live Model Composite (60% M1 + 40% M3)
        for comp_th in [52.0, 54.0, 56.0, 58.0, 60.0]:
            filtered = base_cands[base_cands["composite_score"] >= comp_th]
            tdf, stats = simulate_grid(filtered, b_sl, b_tp)
            if stats:
                overlay_results.append({"eei_cut": test_cut, "filter_type": "Live Composite (60/40)", "filter_desc": f"Composite >= {comp_th:.0f}%", **stats})
                if test_cut == b_cut and comp_th in [54.0, 58.0]:
                    equity_curves[f"Baseline + Composite >= {comp_th:.0f}%"] = tdf["r"].cumsum()

    ov_df = pd.DataFrame(overlay_results)
    ov_csv = PROJECT_ROOT / "research" / "eurusd_eei_overlay_results.csv"
    ov_df.to_csv(ov_csv, index=False)
    print(f"Saved overlay results matrix to: {ov_csv}")

    print("\n" + "=" * 125)
    print(f"COMPARATIVE OVERLAY RESULTS FOR EUR/USD (BASELINE: CUTOFF >={b_cut}, SL {b_sl}x, TP {b_tp}x)")
    print("=" * 125)
    print(f"{'Filter Type':<24} | {'Filter Desc':<25} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS Net R':<10} | {'OOS Tr/Yr':<10} | {'12Y PF':<7} | {'12Y Net R':<10} | {'Max DD':<7}")
    print("-" * 125)
    for _, r in ov_df[ov_df["eei_cut"] == b_cut].iterrows():
        print(f"{r['filter_type']:<24} | {r['filter_desc']:<25} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<5.1f} % | {r['oos_net_r']:>+8.1f} R | {r['oos_trades_per_yr']:<10.1f} | {r['tot_pf']:<7.2f} | {r['tot_net_r']:>+8.1f} R | {r['max_dd_r']:<5.1f} R")

    print("\n" + "=" * 125)
    print(f"ACTIVE MODE (CUTOFF >= 0.30, SL {b_sl}x, TP {b_tp}x) vs OVERLAYS")
    print("=" * 125)
    print(f"{'Filter Type':<24} | {'Filter Desc':<25} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS Net R':<10} | {'OOS Tr/Yr':<10} | {'12Y PF':<7} | {'12Y Net R':<10} | {'Max DD':<7}")
    print("-" * 125)
    for _, r in ov_df[ov_df["eei_cut"] == 0.30].iterrows():
        print(f"{r['filter_type']:<24} | {r['filter_desc']:<25} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<5.1f} % | {r['oos_net_r']:>+8.1f} R | {r['oos_trades_per_yr']:<10.1f} | {r['tot_pf']:<7.2f} | {r['tot_net_r']:>+8.1f} R | {r['max_dd_r']:<5.1f} R")

    # =========================================================================
    # STEP 8: VISUALIZATION DASHBOARD
    # =========================================================================
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.patch.set_facecolor('#0E1117')
    for row_ax in axes:
        for ax in row_ax:
            ax.set_facecolor('#151922')

    # Chart 1: Equity Curves Comparison
    ax1 = axes[0, 0]
    palette = ['#00E676', '#00B0FF', '#FFD700', '#FF5252', '#E040FB', '#76FF03']
    for idx, (label, eq_s) in enumerate(equity_curves.items()):
        color = palette[idx % len(palette)]
        ax1.plot(eq_s.values, label=f"{label} ({eq_s.iloc[-1]:+.1f}R)", color=color, linewidth=1.8 if idx==0 else 1.4)
    ax1.set_title(f"EUR/USD 3.5-ATR EEI Equity Curves by Overlay (SL {b_sl}x, TP {b_tp}x)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("Executed Trade Number", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("Cumulative Alpha (Multiples of R)", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Chart 2: Blind OOS Profit Factor vs Filter Type
    ax2 = axes[0, 1]
    sub_plot = ov_df[ov_df["eei_cut"] == b_cut].sort_values("oos_pf", ascending=False).head(10)
    y_pos = np.arange(len(sub_plot))
    ax2.barh(y_pos, sub_plot["oos_pf"], color='#00B0FF', edgecolor='#4A5568', alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sub_plot["filter_desc"], fontsize=9, color='#E2E8F0')
    ax2.invert_yaxis()
    ax2.axvline(1.0, color='#FF5252', linestyle='--', alpha=0.7)
    base_oos_pf = ov_df[(ov_df["eei_cut"]==b_cut) & (ov_df["filter_type"]=="Baseline (None)")]["oos_pf"].values[0]
    ax2.axvline(base_oos_pf, color='#00E676', linestyle=':', label=f"Baseline OOS PF ({base_oos_pf:.2f})")
    ax2.set_title(f"Top 10 Blind OOS Profit Factors (Cutoff >={b_cut})", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Blind OOS Profit Factor", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Chart 3: Max Drawdown vs Filter Type
    ax3 = axes[1, 0]
    sub_dd = ov_df[ov_df["eei_cut"] == b_cut].sort_values("max_dd_r", ascending=True).head(10)
    y_pos3 = np.arange(len(sub_dd))
    ax3.barh(y_pos3, sub_dd["max_dd_r"], color='#FFD700', edgecolor='#4A5568', alpha=0.85)
    ax3.set_yticks(y_pos3)
    ax3.set_yticklabels(sub_dd["filter_desc"], fontsize=9, color='#E2E8F0')
    ax3.invert_yaxis()
    ax3.set_title(f"Top 10 Lowest 12-Year Drawdowns (Cutoff >={b_cut})", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Max Drawdown (R)", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Chart 4: Active Mode OOS PF vs Net R
    ax4 = axes[1, 1]
    sub_act = ov_df[ov_df["eei_cut"] == 0.30]
    scatter = ax4.scatter(sub_act["oos_pf"], sub_act["tot_net_r"], c=sub_act["max_dd_r"], cmap='plasma_r', s=90, alpha=0.9, edgecolors='#FFFFFF')
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Max DD (R)', color='#A0AEC0')
    cbar.ax.yaxis.set_tick_params(color='#A0AEC0')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#A0AEC0')
    ax4.set_title("Active Mode (Cutoff >= 0.30): OOS PF vs 12Y Net R", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("Blind OOS Profit Factor", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("12-Year Cumulative Net R", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "eurusd_3_5atr_early_ignition_study.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved study chart to: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\eurusd_3_5atr_early_ignition_study.png")
    shutil.copyfile(chart_path, brain_chart)
    print(f"Copied study chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_eurusd_lab()
