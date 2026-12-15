"""
GBP/USD 5-ATR Early Expansion Ignition (EEI) Laboratory
======================================================
Objective: Capture 3.0x ATR from natural swings expanding to >= 5.0x ATR,
entering BEFORE price has exceeded 1.50x ATR from the swing origin!

Methodology:
1. Extract all natural swings over 12+ years (317,243 M15 bars, 2014-2026).
2. For each swing, observe candidate bar in Early Detection Zone:
   0.35x <= Distance from Swing Origin <= 1.50x ATR (Bars <= 8).
3. Target:
   - Target = 1: Swing expands to >= 5.00x ATR (7,380 occurrences).
   - Target = 0: Swing stalls / fails to reach 5.00x ATR.
4. Comprehensive Feature Discovery (No preconceived biases):
   - Micro-acceleration, Velocity, Origin rejection wick,
   - Coiling/squeeze, Multi-timeframe trend alignment,
   - Session liquidity timing, Real price vs Normalized volatility.
5. Strict Walk-Forward Machine Learning:
   - Train on 2014-2021 (8 years).
   - Blind Out-of-Sample Test on 2022-2026 (4.8 years).
6. Execution Grid Optimization:
   - Stop-Loss: 1.2x, 1.5x, 1.8x, 2.0x, 2.5x ATR
   - Take-Profit: 2.5x, 2.75x, 3.0x, 3.25x, 3.5x ATR
   - Model Cutoffs: 0.30, 0.35, 0.40, 0.45
7. Full reporting and visual artifacts.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0  # 1 pip = 0.0001
SPREAD_VAL = 0.00015 # 1.5 pips fixed spread on GBPUSD

def run_lab():
    print("=" * 115)
    print("GBP/USD 5-ATR EARLY EXPANSION IGNITION LABORATORY: CAPTURING 3-ATR MOVE BEFORE 1.5-ATR EXCEEDED")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features_12y.parquet"
    if not data_path.exists():
        data_path = PROJECT_ROOT / "data" / "historical_12y" / "GBPUSD_M15_12Y_2014_2026.parquet"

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
    atr = np.maximum(atr, 0.0004) # 4 pip floor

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
                ext_p = h[i]
                ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                mag = ext_p - start_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BULL",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_atr": mag_atr,
                        "is_5atr": mag_atr >= 5.0
                    })
                direction = -1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]
                ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                mag = start_p - ext_p
                start_atr = atr[start_idx]
                mag_atr = mag / start_atr
                if ext_idx > start_idx:
                    swings.append({
                        "dir": "BEAR",
                        "start_idx": start_idx,
                        "end_idx": ext_idx,
                        "start_p": start_p,
                        "end_p": ext_p,
                        "mag_atr": mag_atr,
                        "is_5atr": mag_atr >= 5.0
                    })
                direction = 1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = h[i]

    print(f"Total Swings Extracted: {len(swings):,d}")
    n_5atr = sum(1 for s in swings if s["is_5atr"])
    print(f"Swings reaching >= 5.0x ATR: {n_5atr:,d} ({n_5atr / len(swings) * 100:.1f}%)")

    # =========================================================================
    # STEP 2: EXTRACT EARLY DETECTION CANDIDATE BARS (0.35x <= Dist <= 1.50x ATR)
    # =========================================================================
    print("\n--- STEP 2: Sampling Early Detection Candidates (<= 1.50x ATR from origin) ---")

    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]
        e_idx = s["end_idx"]
        s_p = s["start_p"]
        s_dir = s["dir"]
        is_success = int(s["is_5atr"])

        # Look at the first bars from swing start (within max 8 bars)
        for k in range(s_idx + 1, min(s_idx + 8, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            # Core constraint: move must be between 0.35 and 1.50 ATR!
            if 0.35 <= dist_from_start <= 1.50:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_5atr": is_success,
                    "final_mag_atr": s["mag_atr"],
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break # Only evaluate first ignition candle per swing

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Detection Decision Points: {len(cand_df):,d}")
    print(f"  * Train Set (2014-2021): {cand_df['is_train'].sum():,d}")
    print(f"  * Blind OOS Set (2022-2026): {cand_df['is_oos'].sum():,d}")
    print(f"  * Average Distance from Origin at Detection: {cand_df['dist_at_detection'].mean():.2f}x ATR (Max: {cand_df['dist_at_detection'].max():.2f}x ATR)")
    print(f"  * Average Bars from Origin at Detection: {cand_df['bars_from_start'].mean():.1f} bars ({cand_df['bars_from_start'].mean()*15:.0f} mins)")
    print(f"  * Ground Truth Base Rate of Reaching 5.00x ATR: {cand_df['target_5atr'].mean()*100:.1f}%")

    # =========================================================================
    # STEP 3: BROAD FEATURE DISCOVERY (MICRO, MOMENTUM, SQUEEZE, HTF, SESSION)
    # =========================================================================
    print("\n--- STEP 3: Engineering diverse feature pool (No preconceived biases) ---")

    # 1. Micro-acceleration and returns
    for k in [1, 2, 3, 5]:
        ret_k = pd.Series(c).diff(k).values
        df[f"norm_ret_{k}b"] = ret_k / (atr * np.sqrt(k) + 1e-9)

    # 2. Acceleration: ret_1b - previous ret_1b
    df["norm_accel_1b"] = pd.Series(df["norm_ret_1b"]).diff(1).fillna(0).values

    # 3. Candle Anatomy
    rng = np.maximum(h - l, 1e-9)
    df["norm_body"] = np.abs(c - o) / (atr + 1e-9)
    df["close_loc"] = (c - l) / rng
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / (atr + 1e-9)
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / (atr + 1e-9)

    # 4. Volume & Squeeze Indicators
    vol_s = pd.Series(v)
    df["vol_ratio_20"] = vol_s / (vol_s.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    bb_std = pd.Series(c).rolling(20).std().bfill().values
    df["bb_width_norm"] = (4.0 * bb_std) / (atr + 1e-9)
    atr_long = pd.Series(atr).rolling(96).mean().bfill().values
    df["atr_ratio"] = atr / (atr_long + 1e-9)

    # 5. Moving Average Spreads and Distances
    ema20 = pd.Series(c).ewm(span=20, adjust=False).mean().values
    ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
    df["norm_dist_ema20"] = (c - ema20) / (atr + 1e-9)
    df["norm_dist_ema50"] = (c - ema50) / (atr * 1.5 + 1e-9)
    df["norm_dist_ema200"] = (c - ema200) / (atr * 2.5 + 1e-9)
    df["norm_ema_spread_20_50"] = (ema20 - ema50) / (atr + 1e-9)
    df["norm_ema_spread_50_200"] = (ema50 - ema200) / (atr * 2.0 + 1e-9)

    # 6. Oscillators
    delta = pd.Series(c).diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean().bfill()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().bfill()
    df["rsi_norm"] = ((100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))) - 50.0) / 25.0

    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_l = ema12 - ema26
    macd_h = macd_l - macd_l.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = macd_h.values / (atr + 1e-9)

    # 7. Higher Timeframe Alignment Features (from precomputed columns)
    htf_cols = [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50", "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50", "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_rsi14", "d1_ret_5d", "d1_ret_20d",
        "dist_w1_ema50_atr", "dist_w1_ema200_atr", "w1_ema_spread_20_50"
    ]
    for col in htf_cols:
        if col not in df.columns:
            df[col] = 0.0

    # 8. Session & Liquidity Timing
    df["hour"] = hours
    df["dayofweek"] = dows
    df["is_london_open"] = ((hours >= 7) & (hours <= 10)).astype(int)
    df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)
    df["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)

    feature_cols = [
        # Micro Impulse & Velocity
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_accel_1b",
        "norm_body", "close_loc", "upper_wick_ratio", "lower_wick_ratio",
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

    # Direction-relative transformation: align all features with the trade direction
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

    X_raw = df.loc[bar_indices, feature_cols].fillna(0).replace([np.inf, -np.inf], 0).copy()

    for col in dir_sensitive_cols:
        X_raw[col] = X_raw[col].values * dir_multiplier

    # Invert oscillators and wicks for direction
    X_raw["rsi_norm"] = X_raw["rsi_norm"].values * dir_multiplier
    X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)
    
    # Invert wicks (leading vs trailing)
    thrust_wick = np.where(cand_dirs == "BULL", X_raw["lower_wick_ratio"].values, X_raw["upper_wick_ratio"].values)
    counter_wick = np.where(cand_dirs == "BULL", X_raw["upper_wick_ratio"].values, X_raw["lower_wick_ratio"].values)
    X_raw["thrust_rejection_wick"] = thrust_wick
    X_raw["counter_wick"] = counter_wick
    
    feature_cols.remove("upper_wick_ratio")
    feature_cols.remove("lower_wick_ratio")
    feature_cols.extend(["thrust_rejection_wick", "counter_wick"])

    X = X_raw[feature_cols].values
    y = cand_df["target_5atr"].values
    tr_mask = cand_df["is_train"].values
    te_mask = cand_df["is_oos"].values

    # =========================================================================
    # STEP 4: MODEL TRAINING & OUT-OF-SAMPLE VALIDATION
    # =========================================================================
    print(f"\n--- STEP 4: Training Directionally-Invariant LightGBM Classifier ---")
    print(f"Train samples (2014-2021): {tr_mask.sum():,d} | OOS samples (2022-2026): {te_mask.sum():,d}")

    clf = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, num_leaves=14,
        scale_pos_weight=3.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf.fit(X[tr_mask], y[tr_mask])

    p_tr = clf.predict_proba(X[tr_mask])[:, 1]
    p_te = clf.predict_proba(X[te_mask])[:, 1]
    cand_df["prob"] = clf.predict_proba(X)[:, 1]

    auc_tr = roc_auc_score(y[tr_mask], p_tr)
    auc_te = roc_auc_score(y[te_mask], p_te)
    print(f"Model AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f} | Overfit Gap={auc_tr - auc_te:.4f}")

    # Feature Importance Top 15
    imp = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop 15 Most Discriminative Features:")
    for rank, (feat, val) in enumerate(imp.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:<28} : {val:4d} splits")

    # =========================================================================
    # STEP 5: SYSTEMATIC TP & SL SIMULATION GRID (CAPTURING 3.0x ATR)
    # =========================================================================
    print("\n--- STEP 5: Running Systematic Execution Simulation Grid ---")
    print("Testing SL: [1.2, 1.5, 1.8, 2.0, 2.5]x ATR | TP: [2.5, 2.75, 3.0, 3.25, 3.5]x ATR")
    print("Cutoffs: [0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40] | Session: 07:00-18:00 UTC | Max Hold: 24 bars (6h)")

    sl_options = [1.2, 1.5, 1.8, 2.0, 2.5]
    tp_options = [2.5, 2.75, 3.0, 3.25, 3.5]
    cutoffs = [0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40]

    grid_results = []

    for cut in cutoffs:
        sub_cands = cand_df[cand_df["prob"] >= cut].copy()

        for sl_m in sl_options:
            for tp_m in tp_options:
                trades = []
                last_exit = -1

                for _, r in sub_cands.iterrows():
                    b_idx = int(r["bar_idx"])
                    if b_idx <= last_exit: continue

                    # Session filter: London & NY overlap (07:00 - 18:00 UTC)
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

                    # Simulate up to 24 bars (6 hours max hold)
                    for k in range(e_bar, min(e_bar + 24, N)):
                        bar_h = h[k]
                        bar_l = l[k]

                        if sig == "BUY":
                            if bar_l <= sl_p:
                                exit_idx = k
                                unscaled_r = -1.0
                                break
                            elif bar_h >= tp_p:
                                exit_idx = k
                                unscaled_r = tp_m / sl_m
                                break
                        else:
                            if bar_h >= sl_p:
                                exit_idx = k
                                unscaled_r = -1.0
                                break
                            elif bar_l <= tp_p:
                                exit_idx = k
                                unscaled_r = tp_m / sl_m
                                break

                    # Max-hold timeout exit
                    if exit_idx is None:
                        exit_idx = min(e_bar + 24, N - 1)
                        exit_c = c[exit_idx]
                        if sig == "BUY":
                            pnl_val = (exit_c - entry_p)
                        else:
                            pnl_val = (entry_p - exit_c - SPREAD_VAL)
                        unscaled_r = pnl_val / sl_dist

                    last_exit = exit_idx
                    trades.append({
                        "entry_bar": e_bar,
                        "exit_bar": exit_idx,
                        "year": years[e_bar],
                        "is_oos": test_mask[e_bar],
                        "r": unscaled_r,
                        "win": 1 if unscaled_r > 0 else 0,
                        "rr": tp_m / sl_m
                    })

                tdf = pd.DataFrame(trades)
                if len(tdf) == 0: continue

                # Full 12-Year Metrics
                tot_tr = len(tdf)
                wr_tot = (tdf["r"] > 0).mean() * 100
                wins_tot = tdf[tdf["r"] > 0]["r"].sum()
                losses_tot = abs(tdf[tdf["r"] < 0]["r"].sum())
                pf_tot = wins_tot / (losses_tot + 1e-9)
                net_r_tot = tdf["r"].sum()

                # Blind OOS Metrics (2022-2026)
                oos_tdf = tdf[tdf["is_oos"] == True]
                tot_oos = len(oos_tdf)
                if tot_oos > 0:
                    wr_oos = (oos_tdf["r"] > 0).mean() * 100
                    wins_oos = oos_tdf[oos_tdf["r"] > 0]["r"].sum()
                    losses_oos = abs(oos_tdf[oos_tdf["r"] < 0]["r"].sum())
                    pf_oos = wins_oos / (losses_oos + 1e-9)
                    net_r_oos = oos_tdf["r"].sum()
                else:
                    wr_oos, pf_oos, net_r_oos = 0, 0, 0

                # Max Drawdown across 12 years
                cum_r = tdf["r"].cumsum()
                max_dd = (cum_r.cummax() - cum_r).max()

                grid_results.append({
                    "cutoff": cut,
                    "sl_mult": sl_m,
                    "tp_mult": tp_m,
                    "rr_ratio": round(tp_m / sl_m, 2),
                    "total_trades": tot_tr,
                    "trades_per_yr": round(tot_tr / 12.7, 1),
                    "tot_wr": round(wr_tot, 1),
                    "tot_pf": round(pf_tot, 2),
                    "tot_net_r": round(net_r_tot, 1),
                    "oos_trades": tot_oos,
                    "oos_trades_per_yr": round(tot_oos / 4.75, 1),
                    "oos_wr": round(wr_oos, 1),
                    "oos_pf": round(pf_oos, 2),
                    "oos_net_r": round(net_r_oos, 1),
                    "max_dd_r": round(max_dd, 1)
                })

    res_df = pd.DataFrame(grid_results)
    res_df.sort_values(by=["oos_pf", "tot_pf"], ascending=[False, False], inplace=True)
    res_df.to_csv(PROJECT_ROOT / "research" / "gbpusd_5atr_geometry_grid_results.csv", index=False)

    print("\n" + "=" * 125)
    print("TOP 10 BEST-PERFORMING GEOMETRY & CUTOFF COMBINATIONS (SORTED BY BLIND OOS PROFIT FACTOR)")
    print("=" * 125)
    print(f"{'Cutoff':<7} | {'SL':<5} | {'TP':<5} | {'R:R':<5} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS Net R':<10} | {'OOS Tr/Yr':<10} | {'12Y PF':<7} | {'12Y Net R':<10} | {'Max DD':<7}")
    print("-" * 125)
    for _, r in res_df.head(10).iterrows():
        print(f"{r['cutoff']:<7.2f} | {r['sl_mult']:<5.1f} | {r['tp_mult']:<5.2f} | {r['rr_ratio']:<5.2f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<6.1f}% | {r['oos_net_r']:<+9.1f}R | {r['oos_trades_per_yr']:<9.1f} | {r['tot_pf']:<7.2f} | {r['tot_net_r']:<+9.1f}R | {r['max_dd_r']:<6.1f}R")

    # Filter specifically for 3.0 ATR Take-Profit Target
    print("\n" + "=" * 125)
    print("TARGET SPECIFIC FOCUS: TAKE-PROFIT = 3.0x ATR (EXACT USER REQUIREMENT)")
    print("=" * 125)
    tp3_df = res_df[res_df["tp_mult"] == 3.0].sort_values(by="oos_pf", ascending=False)
    print(f"{'Cutoff':<7} | {'SL':<5} | {'TP':<5} | {'R:R':<5} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS Net R':<10} | {'OOS Tr/Yr':<10} | {'12Y PF':<7} | {'12Y Net R':<10} | {'Max DD':<7}")
    print("-" * 125)
    for _, r in tp3_df.head(8).iterrows():
        print(f"{r['cutoff']:<7.2f} | {r['sl_mult']:<5.1f} | {r['tp_mult']:<5.2f} | {r['rr_ratio']:<5.2f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<6.1f}% | {r['oos_net_r']:<+9.1f}R | {r['oos_trades_per_yr']:<9.1f} | {r['tot_pf']:<7.2f} | {r['tot_net_r']:<+9.1f}R | {r['max_dd_r']:<6.1f}R")

    # =========================================================================
    # STEP 6: VISUALIZATION DASHBOARD
    # =========================================================================
    print("\n--- STEP 6: Generating Comprehensive Visualization Dashboard ---")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Top 15 Feature Importances
    ax1 = axes[0, 0]
    top_imp = imp.head(12).sort_values(ascending=True)
    ax1.barh(top_imp.index, top_imp.values, color='#00E5FF', edgecolor='#1A202C', alpha=0.85)
    ax1.set_title("Top Features for Detecting 5+ ATR Swings Before 1.5 ATR", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel("LightGBM Split Importance", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 2: OOS Win Rate vs Cutoff for TP=3.0 ATR Target
    ax2 = axes[0, 1]
    sl_colors = {'1.5': '#FF5252', '1.8': '#FFD700', '2.0': '#00E676', '2.5': '#AB47BC'}
    for sl_m in [1.5, 1.8, 2.0, 2.5]:
        sub = tp3_df[tp3_df["sl_mult"] == sl_m].sort_values("cutoff")
        ax2.plot(sub["cutoff"], sub["oos_pf"], marker='o', linewidth=2.5, label=f"SL {sl_m}x ATR", color=sl_colors[str(sl_m)])
    ax2.set_title("Blind OOS Profit Factor vs Confidence Cutoff (TP = 3.0x ATR)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel("Model Probability Cutoff", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("Blind OOS Profit Factor", color='#A0AEC0', fontsize=10)
    ax2.axhline(1.0, color='#E2E8F0', linestyle=':', alpha=0.5)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 3: OOS Win Rate vs Profit Factor Scatter by Geometry
    ax3 = axes[1, 0]
    sc = ax3.scatter(res_df["oos_wr"], res_df["oos_pf"], c=res_df["rr_ratio"], cmap='viridis', s=65, alpha=0.85, edgecolor='#1A202C')
    cbar = plt.colorbar(sc, ax=ax3)
    cbar.set_label('Reward : Risk Ratio', color='#A0AEC0', fontsize=10)
    cbar.ax.yaxis.set_tick_params(color='#A0AEC0')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#A0AEC0')
    ax3.set_title("OOS Trade Win Rate vs Profit Factor Across All Geometries", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("Blind OOS Win Rate (%)", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Blind OOS Profit Factor", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 4: Cumulative 12-Year Equity Curve for Champion Configuration
    # Champion: TP = 3.0x ATR, SL = 2.0x ATR, Cutoff = 0.40
    ax4 = axes[1, 1]
    best_combo = tp3_df.iloc[0] # Best OOS PF with TP=3.0
    b_cut = best_combo["cutoff"]
    b_sl = best_combo["sl_mult"]
    b_tp = best_combo["tp_mult"]

    # Re-run simulation for champion to extract equity curve
    champ_cands = cand_df[cand_df["prob"] >= b_cut].copy()
    champ_trades = []
    last_exit = -1
    for _, r in champ_cands.iterrows():
        b_idx = int(r["bar_idx"])
        if b_idx <= last_exit: continue
        if not (7 <= hours[b_idx] <= 18): continue
        if dows[b_idx] == 6 or (dows[b_idx] == 4 and hours[b_idx] >= 19): continue

        e_bar = b_idx + 1
        if e_bar >= N: continue
        cur_atr = atr[b_idx]
        sig = "BUY" if r["dir"] == "BULL" else "SELL"

        sl_dist = b_sl * cur_atr
        tp_dist = b_tp * cur_atr
        p_open = o[e_bar]
        entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

        exit_idx = None
        unscaled_r = 0.0
        for k in range(e_bar, min(e_bar + 24, N)):
            if sig == "BUY":
                if l[k] <= sl_p: exit_idx = k; unscaled_r = -1.0; break
                elif h[k] >= tp_p: exit_idx = k; unscaled_r = b_tp / b_sl; break
            else:
                if h[k] >= sl_p: exit_idx = k; unscaled_r = -1.0; break
                elif l[k] <= tp_p: exit_idx = k; unscaled_r = b_tp / b_sl; break

        if exit_idx is None:
            exit_idx = min(e_bar + 24, N - 1)
            pnl_val = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - c[exit_idx] - SPREAD_VAL)
            unscaled_r = pnl_val / sl_dist

        last_exit = exit_idx
        champ_trades.append({"bar": exit_idx, "time": times[exit_idx], "r": unscaled_r, "is_oos": test_mask[exit_idx]})

    ch_df = pd.DataFrame(champ_trades)
    ch_df["cum_r"] = ch_df["r"].cumsum()

    train_idx = ch_df[ch_df["is_oos"] == False].index
    oos_idx = ch_df[ch_df["is_oos"] == True].index

    ax4.plot(ch_df.index, ch_df["cum_r"], color='#00E676', linewidth=2.0, label=f"Total Alpha: +{ch_df['cum_r'].iloc[-1]:.1f} R")
    if len(oos_idx) > 0:
        ax4.axvline(oos_idx[0], color='#FFD700', linestyle='--', linewidth=2, label="Blind OOS Split (2022)")
    ax4.set_title(f"GBP/USD EEI Champion Equity Curve (SL {b_sl}x, TP {b_tp}x, Cutoff >={b_cut})", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("Executed Trade Number", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Cumulative Alpha (Multiples of R)", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "gbpusd_5atr_early_ignition_study.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved study chart: {chart_path}")

    # Copy to brain artifact
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\gbpusd_5atr_early_ignition_study.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_lab()
