"""
XAU/USD Split Entry & Timing Delay Optimization Laboratory
=========================================================
Optimizes execution timing for the Champion Early Detection Model:
- Base Geometry: Stop-Loss = 2.50x ATR, Take-Profit = 2.75x ATR
- Model Confidence: Cutoff >= 0.40

Investigates:
1. 12-Year Macro Split & Delay Matrix (2014-2026):
   - T-0 min (Immediate execution on detection bar close)
   - T-15 min (1 bar delay / confirmation)
   - T-30 min (2 bars delay / confirmation)
   - 2-Tranche Split: 50% at T-0, 50% at T-15 min
   - 3-Tranche Split: 33.3% at T-0, 33.3% at T-15 min, 33.3% at T-30 min
   - Pullback Split: 50% Market at T-0 + 50% Limit at -0.3x ATR discount
2. 5-Minute Granularity Matrix (T-0, T-5, T-10, T-15, T-20, T-25, T-30 min):
   - Evaluates performance of entering at each specific minute offset.
   - Evaluates multi-tranche dollar-cost averaging across the first 30 minutes.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPREAD_VAL = 0.25 # $0.25 = 2.5 pips fixed spread on Gold

def run_split_optimization():
    print("=" * 115)
    print("XAU/USD SPLIT ENTRY & TIMING DELAY OPTIMIZATION (T-0, T-5, 10, 15, 20, 25, 30 MIN)")
    print("=" * 115)

    bundle_path = PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib"
    bundle = joblib.load(bundle_path)
    clf = bundle["model"]
    feature_cols = bundle["feature_cols"]
    dir_sensitive_cols = bundle["dir_sensitive_cols"]

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values

    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # Step 1: Natural Swings Extraction
    swings = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]

    for i in range(1, N):
        cur_atr = atr[i] if atr[i] > 0.5 else 1.5
        retrace_dist = 1.5 * cur_atr

        if direction == 1:
            if h[i] > ext_p: ext_p = h[i]; ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                if ext_idx > start_idx:
                    swings.append({"dir": "BULL", "start_idx": start_idx, "end_idx": ext_idx, "start_p": start_p})
                direction = -1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = l[i]
        else:
            if l[i] < ext_p: ext_p = l[i]; ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                if ext_idx > start_idx:
                    swings.append({"dir": "BEAR", "start_idx": start_idx, "end_idx": ext_idx, "start_p": start_p})
                direction = 1; start_idx = ext_idx; start_p = ext_p; ext_idx = i; ext_p = h[i]

    # Step 2: Early Detection Candidate Points
    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        for k in range(s_idx + 1, min(s_idx + 8, e_idx + 1)):
            cur_atr = atr[k] if atr[k] > 0.5 else 1.5
            dist = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr
            if 0.35 <= dist <= 1.20:
                candidate_records.append({
                    "bar_idx": k, "dir": s_dir, "dist_at_detection": dist,
                    "is_train": train_mask[k], "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    bar_indices = cand_df["bar_idx"].values
    cand_dirs = cand_df["dir"].values
    dir_multiplier = np.where(cand_dirs == "BULL", 1.0, -1.0)

    # Feature processing
    df_vol = pd.Series(df["volume"].values)
    df["vol_ratio_20"] = df_vol / (df_vol.rolling(20).mean() + 1e-6)
    df["vol_surge"] = (df["vol_ratio_20"] > 1.5).astype(int)

    X_raw = df.loc[bar_indices, feature_cols].fillna(0).replace([np.inf, -np.inf], 0).copy()
    for col in dir_sensitive_cols:
        X_raw[col] = X_raw[col].values * dir_multiplier

    X_raw["rsi_norm"] = 50.0 + dir_multiplier * (X_raw["rsi_norm"].values - 50.0)
    X_raw["h1_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["h1_rsi_norm"].values - 50.0)
    X_raw["h4_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["h4_rsi_norm"].values - 50.0)
    X_raw["d1_rsi_norm"] = 50.0 + dir_multiplier * (X_raw["d1_rsi_norm"].values - 50.0)
    X_raw["close_loc"] = np.where(cand_dirs == "BULL", X_raw["close_loc"].values, 1.0 - X_raw["close_loc"].values)

    cand_df["prob"] = clf.predict_proba(X_raw.values)[:, 1]

    # Filter to User Selected Optimal Threshold: Prob >= 0.40
    selected_signals = cand_df[cand_df["prob"] >= 0.40].copy()
    print(f"Total Qualified Signals (Prob >= 0.40): {len(selected_signals)} ({selected_signals['is_oos'].sum()} in Blind OOS)")

    # -------------------------------------------------------------
    # 1. MACRO TIMING EXPERIMENTS (12-YEAR FULL DATASET)
    # Target Geometry: SL = 2.50x ATR, TP = 2.75x ATR
    # -------------------------------------------------------------
    sl_mult = 2.50
    tp_mult = 2.75

    def backtest_execution_strategy(mode="T0", tranche_weights=None, limit_offset=0.0):
        trades = []
        last_exit = -1

        for _, r in selected_signals.iterrows():
            b_idx = int(r["bar_idx"])
            if b_idx <= last_exit: continue

            # Filter session: 07:00 to 18:00 UTC
            if not (7 <= hours[b_idx] <= 18): continue
            if dows[b_idx] == 6 or (dows[b_idx] == 4 and hours[b_idx] >= 19): continue

            sig = r["dir"]
            cur_atr = atr[b_idx] if atr[b_idx] > 0.5 else 1.5
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr

            # Mode A: Single Entry at T-0 (Bar b_idx + 1 Open)
            if mode == "T0":
                e_bar = b_idx + 1
                if e_bar >= N: continue
                entry_p = o[e_bar] + SPREAD_VAL if sig == "BUY" else o[e_bar]
                sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(e_bar, min(e_bar + 24, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(e_bar + 23, N - 1)
                    diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r})
                last_exit = exit_idx

            # Mode B: Single Entry Delayed to T-15 min (Bar b_idx + 2 Open)
            elif mode == "T15":
                e_bar = b_idx + 2
                if e_bar >= N: continue
                # Anchor SL and TP from the new entry price
                entry_p = o[e_bar] + SPREAD_VAL if sig == "BUY" else o[e_bar]
                sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(e_bar, min(e_bar + 24, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(e_bar + 23, N - 1)
                    diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r})
                last_exit = exit_idx

            # Mode C: Single Entry Delayed to T-30 min (Bar b_idx + 3 Open)
            elif mode == "T30":
                e_bar = b_idx + 3
                if e_bar >= N: continue
                entry_p = o[e_bar] + SPREAD_VAL if sig == "BUY" else o[e_bar]
                sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(e_bar, min(e_bar + 24, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(e_bar + 23, N - 1)
                    diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r})
                last_exit = exit_idx

            # Mode D: 2-Tranche Split (50% T-0, 50% T-15 min)
            elif mode == "SPLIT_2T":
                b1 = b_idx + 1
                b2 = b_idx + 2
                if b2 >= N: continue

                p1 = o[b1] + SPREAD_VAL if sig == "BUY" else o[b1]
                p2 = o[b2] + SPREAD_VAL if sig == "BUY" else o[b2]
                avg_entry = 0.5 * p1 + 0.5 * p2

                sl_p = avg_entry - sl_dist if sig == "BUY" else avg_entry + sl_dist + SPREAD_VAL
                tp_p = avg_entry + tp_dist if sig == "BUY" else avg_entry - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(b2, min(b2 + 24, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - avg_entry) if sig == "BUY" else (avg_entry - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(b2 + 23, N - 1)
                    diff = (c[exit_idx] - avg_entry) if sig == "BUY" else (avg_entry - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({"is_oos": test_mask[b1], "net_r": unscaled_r})
                last_exit = exit_idx

            # Mode E: 3-Tranche Split (33.3% T-0, 33.3% T-15m, 33.3% T-30m)
            elif mode == "SPLIT_3T":
                b1 = b_idx + 1
                b2 = b_idx + 2
                b3 = b_idx + 3
                if b3 >= N: continue

                p1 = o[b1] + SPREAD_VAL if sig == "BUY" else o[b1]
                p2 = o[b2] + SPREAD_VAL if sig == "BUY" else o[b2]
                p3 = o[b3] + SPREAD_VAL if sig == "BUY" else o[b3]
                avg_entry = (p1 + p2 + p3) / 3.0

                sl_p = avg_entry - sl_dist if sig == "BUY" else avg_entry + sl_dist + SPREAD_VAL
                tp_p = avg_entry + tp_dist if sig == "BUY" else avg_entry - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(b3, min(b3 + 24, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - avg_entry) if sig == "BUY" else (avg_entry - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(b3 + 23, N - 1)
                    diff = (c[exit_idx] - avg_entry) if sig == "BUY" else (avg_entry - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({"is_oos": test_mask[b1], "net_r": unscaled_r})
                last_exit = exit_idx

            # Mode F: Pullback Limit Tranche (50% Market at T-0 + 50% Limit at -0.35x ATR discount)
            elif mode == "PULLBACK_SPLIT":
                e_bar = b_idx + 1
                if e_bar >= N: continue
                p_mkt = o[e_bar] + SPREAD_VAL if sig == "BUY" else o[e_bar]
                discount = limit_offset * cur_atr
                p_lmt = p_mkt - discount if sig == "BUY" else p_mkt + discount

                # Check if limit fills within 4 bars
                lmt_filled = False
                for k in range(e_bar, min(e_bar + 4, N)):
                    if sig == "BUY" and l[k] <= p_lmt:
                        lmt_filled = True; break
                    elif sig == "SELL" and h[k] >= p_lmt:
                        lmt_filled = True; break

                avg_entry = (p_mkt + p_lmt) / 2.0 if lmt_filled else p_mkt
                effective_weight = 1.0 if lmt_filled else 0.50 # if limit not filled, trade is half size

                sl_p = avg_entry - sl_dist if sig == "BUY" else avg_entry + sl_dist + SPREAD_VAL
                tp_p = avg_entry + tp_dist if sig == "BUY" else avg_entry - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(e_bar, min(e_bar + 24, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - avg_entry) if sig == "BUY" else (avg_entry - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(e_bar + 23, N - 1)
                    diff = (c[exit_idx] - avg_entry) if sig == "BUY" else (avg_entry - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({"is_oos": test_mask[e_bar], "net_r": unscaled_r * effective_weight})
                last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) > 0:
            oos = tdf[tdf["is_oos"]]
            wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
            lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
            wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
            pfo = wo / lo if lo > 0 else 99.0
            net_o = oos["net_r"].sum() if len(oos) > 0 else 0
            co = oos["net_r"].cumsum() if len(oos) > 0 else pd.Series([0])
            ddo = (co.cummax() - co).max() if len(oos) > 0 else 0

            w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
            l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
            wr12 = (tdf["net_r"] > 0).mean() * 100.0
            pf12 = w12 / l12 if l12 > 0 else 99.0
            net_12 = tdf["net_r"].sum()
            c12 = tdf["net_r"].cumsum()
            dd12 = (c12.cummax() - c12).max()
            return len(oos), net_o, pfo, wro, ddo, len(tdf), net_12, pf12, wr12, dd12
        return 0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0

    print("\n" + "=" * 135)
    print("COMPARATIVE PERFORMANCE OF ENTRY TIMING & SPLIT TRANCHES (2014-2026, 12 YEARS)")
    print("=" * 135)
    print(f"{'Execution Strategy':<45} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS DD':<7} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y DD'}")
    print("-" * 135)

    strategies = [
        ("Base: 100% Market Entry at T-0 min", "T0", None, 0.0),
        ("Delayed: 100% Single Entry at T-15 min", "T15", None, 0.0),
        ("Delayed: 100% Single Entry at T-30 min", "T30", None, 0.0),
        ("Split: 50% T-0 min + 50% T-15 min", "SPLIT_2T", None, 0.0),
        ("Split: 33% T-0 + 33% T-15m + 33% T-30m", "SPLIT_3T", None, 0.0),
        ("Pullback Split: 50% T-0 + 50% Limit (-0.25x ATR)", "PULLBACK_SPLIT", None, 0.25),
        ("Pullback Split: 50% T-0 + 50% Limit (-0.35x ATR)", "PULLBACK_SPLIT", None, 0.35),
        ("Pullback Split: 50% T-0 + 50% Limit (-0.50x ATR)", "PULLBACK_SPLIT", None, 0.50),
    ]

    macro_results = []
    for s_name, s_mode, w, off in strategies:
        no, neto, pfo, wro, ddo, n12, net12, pf12, wr12, dd12 = backtest_execution_strategy(mode=s_mode, limit_offset=off)
        print(f"{s_name:<45} | {no:<9d} | {neto:<+10.1f} | {pfo:<7.2f} | {wro:<6.1f}% | {ddo:<6.1f}R | {net12:<+10.1f} | {pf12:<7.2f} | {dd12:.1f}R")
        macro_results.append({
            "Strategy": s_name, "OOS_Trades": no, "OOS_Net_R": neto, "OOS_PF": pfo, "OOS_WR": wro, "OOS_DD": ddo,
            "12Y_Trades": n12, "12Y_Net_R": net12, "12Y_PF": pf12, "12Y_WR": wr12, "12Y_DD": dd12
        })

    # Save Macro Results
    pd.DataFrame(macro_results).to_csv(PROJECT_ROOT / "research" / "xauusd_entry_timing_split_macro_results.csv", index=False)

    # -------------------------------------------------------------
    # 2. HIGH-GRANULARITY M5 STUDY (T-0, T-5, T-10, T-15, T-20, T-25, T-30 MIN)
    # Evaluated on 100,000 M5 Bars (2025-2026 Live Regime)
    # -------------------------------------------------------------
    print("\n" + "=" * 115)
    print("HIGH-GRANULARITY 5-MINUTE ENTRY DELAY AUDIT (2025-2026 M5 DATA)")
    print("=" * 115)

    m5_path = PROJECT_ROOT / "data" / "historical" / "XAUUSD_M5.parquet"
    if m5_path.exists():
        df_m5 = pd.read_parquet(m5_path)
        df_m5["time"] = pd.to_datetime(df_m5["time"], utc=True)
        df_m5.sort_values("time", inplace=True)
        df_m5.reset_index(drop=True, inplace=True)

        m5_times = df_m5["time"].values
        m5_o = df_m5["open"].values
        m5_h = df_m5["high"].values
        m5_l = df_m5["low"].values
        m5_c = df_m5["close"].values
        N_m5 = len(df_m5)

        # Match selected signals to M5 time
        time_to_m5_idx = {pd.to_datetime(t, utc=True): idx for idx, t in enumerate(m5_times)}

        offsets_min = [0, 5, 10, 15, 20, 25, 30]
        offset_results = []

        print(f"{'Entry Delay Offset':<25} | {'M5 Trades':<10} | {'Net Alpha (R)':<14} | {'Profit Factor':<14} | {'Win Rate %':<12} | {'Avg Entry Slippage'}")
        print("-" * 115)

        for delay_m in offsets_min:
            bars_delay = delay_m // 5 # 0, 1, 2, 3, 4, 5, 6 M5 bars
            m5_trades = []

            for _, r in selected_signals.iterrows():
                b_idx = int(r["bar_idx"])
                sig_time = pd.to_datetime(times[b_idx], utc=True)
                if sig_time not in time_to_m5_idx: continue

                m5_trigger_idx = time_to_m5_idx[sig_time]
                m5_entry_idx = m5_trigger_idx + 1 + bars_delay # entry bar
                if m5_entry_idx >= N_m5 - 72: continue

                sig = r["dir"]
                cur_atr = atr[int(r["bar_idx"])] if atr[int(r["bar_idx"])] > 0.5 else 1.5
                sl_dist = sl_mult * cur_atr
                tp_dist = tp_mult * cur_atr

                # Price at T-0
                p_t0 = m5_o[m5_trigger_idx + 1]
                # Price at delayed entry
                p_entry = m5_o[m5_entry_idx] + SPREAD_VAL if sig == "BUY" else m5_o[m5_entry_idx]

                # Price improvement / adverse slippage relative to T-0
                diff_t0 = (p_entry - p_t0) if sig == "BUY" else (p_t0 - p_entry)

                sl_p = p_entry - sl_dist if sig == "BUY" else p_entry + sl_dist + SPREAD_VAL
                tp_p = p_entry + tp_dist if sig == "BUY" else p_entry - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                # 72 M5 bars = 6 hours max hold
                for k in range(m5_entry_idx, min(m5_entry_idx + 72, N_m5)):
                    cur_h = m5_h[k]; cur_l = m5_l[k]
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    exit_idx = min(m5_entry_idx + 71, N_m5 - 1)
                    diff = (m5_c[exit_idx] - p_entry) if sig == "BUY" else (p_entry - (m5_c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                m5_trades.append({"net_r": unscaled_r, "slippage_dollars": diff_t0})

            tdf_m5 = pd.DataFrame(m5_trades)
            if len(tdf_m5) > 0:
                w = tdf_m5[tdf_m5["net_r"] > 0]["net_r"].sum()
                l_val = abs(tdf_m5[tdf_m5["net_r"] <= 0]["net_r"].sum())
                pf = w / l_val if l_val > 0 else 99.0
                wr = (tdf_m5["net_r"] > 0).mean() * 100.0
                net = tdf_m5["net_r"].sum()
                avg_slip = tdf_m5["slippage_dollars"].mean()
                print(f"Delay = {delay_m:2d} min ({bars_delay} M5 bars)  | {len(tdf_m5):<10d} | {net:<+13.1f}R | {pf:<14.2f} | {wr:<11.1f}% | {avg_slip:+.2f}$ ({avg_slip/10:+.1f}p)")
                offset_results.append({
                    "Delay_Min": delay_m, "M5_Bars": bars_delay, "Trades": len(tdf_m5),
                    "Net_R": net, "PF": pf, "WR": wr, "Avg_Slippage": avg_slip
                })

        pd.DataFrame(offset_results).to_csv(PROJECT_ROOT / "research" / "xauusd_entry_timing_m5_offsets.csv", index=False)

if __name__ == "__main__":
    run_split_optimization()
