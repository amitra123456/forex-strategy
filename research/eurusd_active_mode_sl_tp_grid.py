"""
EUR/USD Active Mode (Cutoff >= 0.30, M1 >= 52%) Fine SL/TP Grid Experimentation
==============================================================================
Parameters tested:
- Stop-Loss (SL): 1.1x, 1.2x, 1.4x, 1.5x ATR
- Take-Profit (TP): 2.0x, 2.2x, 2.5x, 2.6x, 2.8x ATR
Total combinations: 4 x 5 = 20 pairs.

Candidate filtering:
- Early Expansion Ignition (EEI) Cutoff >= 0.30
- M1 Directional Edge >= 52.0%
- Session: London & NY Overlap (07:00 - 18:00 UTC)
- Weekend & Sunday Blackout observed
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

from analysis.simulation_engine import compute_ml_probabilities

PIP_MULT = 10000.0  # 1 pip = 0.0001
SPREAD_VAL = 0.00008 # 0.8 pips institutional spread on EUR/USD

def run_grid():
    print("=" * 115)
    print("EUR/USD ACTIVE MODE FINE SL/TP GRID EXPERIMENTATION (CUTOFF >= 0.30, M1 >= 52%)")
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

    # 1. Natural Swing Extraction
    print("Extracting natural swings across 12+ years...")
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

    # 2. Extract Early Detection Candidates
    candidate_records = []
    for s in swings:
        s_idx = s["start_idx"]; e_idx = s["end_idx"]; s_p = s["start_p"]; s_dir = s["dir"]
        is_success = int(s["is_3_5atr"])

        for k in range(s_idx + 1, min(s_idx + 8, e_idx + 1)):
            cur_atr = atr[k]
            dist_from_start = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr

            if 0.35 <= dist_from_start <= 1.20:
                candidate_records.append({
                    "bar_idx": k,
                    "time": times[k],
                    "dir": s_dir,
                    "dist_at_detection": dist_from_start,
                    "bars_from_start": k - s_idx,
                    "target_3_5atr": is_success,
                    "year": years[k],
                    "is_train": train_mask[k],
                    "is_oos": test_mask[k]
                })
                break

    cand_df = pd.DataFrame(candidate_records)
    print(f"Total Early Candidates: {len(cand_df):,d}")

    # 3. Feature Engineering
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
    df["is_london_open"] = ((hours >= 7) & (hours <= 10)).astype(int)
    df["is_ny_overlap"] = ((hours >= 12) & (hours <= 16)).astype(int)
    df["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)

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

    # 4. Train Directionally Invariant LightGBM
    print("Training LightGBM Classifier on 2014-2021...")
    clf = lgb.LGBMClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.03, num_leaves=14,
        scale_pos_weight=2.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf.fit(X[tr_mask], y[tr_mask])

    auc_tr = roc_auc_score(y[tr_mask], clf.predict_proba(X[tr_mask])[:, 1])
    auc_te = roc_auc_score(y[te_mask], clf.predict_proba(X[te_mask])[:, 1])
    print(f"Model AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f}")

    cand_df["prob_eei"] = clf.predict_proba(X)[:, 1]

    # 5. Precompute M1 Directional Probabilities
    print("Computing M1 Directional Probabilities for EURUSD M15...")
    m1_probs = compute_ml_probabilities(df, "EURUSD", "M15")

    cand_m1 = []
    for idx, r in cand_df.iterrows():
        b_idx = int(r["bar_idx"])
        is_bull = (r["dir"] == "BULL")
        raw_m1 = m1_probs[b_idx]
        m1_edge = (raw_m1 if is_bull else (1.0 - raw_m1)) * 100.0
        cand_m1.append(m1_edge)
    cand_df["m1_edge"] = cand_m1

    # 6. Apply Active Mode Filter: Cutoff >= 0.30 AND M1 Edge >= 52.0%
    active_candidates = cand_df[(cand_df["prob_eei"] >= 0.30) & (cand_df["m1_edge"] >= 52.0)].copy()
    print(f"\nFiltered Active Mode Candidates (Cutoff >= 0.30, M1 >= 52%): {len(active_candidates):,d} setups")
    print(f"  * Train (2014-2021): {active_candidates['is_train'].sum():,d}")
    print(f"  * Blind OOS (2022-2026): {active_candidates['is_oos'].sum():,d}")

    # 7. Fine Grid Parameters
    sl_levels = [1.1, 1.2, 1.4, 1.5]
    tp_levels = [2.0, 2.2, 2.5, 2.6, 2.8]

    def simulate_execution(df_cands, sl_m, tp_m, max_h=24):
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
        exp_tot = net_r_tot / tot_tr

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
            exp_oos = net_r_oos / tot_oos
            cum_oos = oos_tdf["r"].cumsum()
            peak_oos = cum_oos.cummax()
            max_dd_oos = (peak_oos - cum_oos).max()
        else:
            wr_oos = 0.0; pf_oos = 0.0; net_r_oos = 0.0; oos_tr_yr = 0.0; exp_oos = 0.0; max_dd_oos = 0.0

        ret_to_dd = net_r_tot / (max_dd + 1e-9)

        stats = {
            "total_trades": tot_tr,
            "trades_per_yr": round(tot_tr / 12.7, 1),
            "tot_wr": round(wr_tot, 1),
            "tot_pf": round(pf_tot, 2),
            "tot_net_r": round(net_r_tot, 1),
            "tot_exp_r": round(exp_tot, 3),
            "max_dd_r": round(max_dd, 1),
            "ret_to_dd": round(ret_to_dd, 1),
            "oos_trades": tot_oos,
            "oos_trades_per_yr": round(oos_tr_yr, 1),
            "oos_wr": round(wr_oos, 1),
            "oos_pf": round(pf_oos, 2),
            "oos_net_r": round(net_r_oos, 1),
            "oos_exp_r": round(exp_oos, 3),
            "oos_max_dd_r": round(max_dd_oos, 1)
        }
        return tdf, stats

    # 8. Iterate over all 20 combinations
    grid_results = []
    trade_series = {}

    print("\nRunning systematic 20-pair grid simulation...")
    for sl_m in sl_levels:
        for tp_m in tp_levels:
            tdf, stats = simulate_execution(active_candidates, sl_m, tp_m)
            rr_val = round(tp_m / sl_m, 2)
            combo_key = f"SL_{sl_m:.1f}_TP_{tp_m:.1f}"
            trade_series[combo_key] = tdf
            res_row = {
                "sl_mult": sl_m,
                "tp_mult": tp_m,
                "rr_ratio": rr_val,
                **stats
            }
            grid_results.append(res_row)

    gdf = pd.DataFrame(grid_results)
    out_csv = PROJECT_ROOT / "research" / "eurusd_active_mode_sl_tp_grid_results.csv"
    gdf.to_csv(out_csv, index=False)
    print(f"Saved results to: {out_csv}")

    # Print comprehensive table sorted by Blind OOS PF
    print("\n" + "=" * 135)
    print("EUR/USD ACTIVE MODE (CUTOFF >= 0.30, M1 >= 52%): ALL 20 SL/TP COMBINATIONS")
    print("=" * 135)
    print(f"{'SL':<5} | {'TP':<5} | {'R:R':<5} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS Net R':<10} | {'OOS Tr/Yr':<10} | {'OOS DD':<7} | {'12Y PF':<7} | {'12Y WR':<7} | {'12Y Net R':<10} | {'12Y DD':<7} | {'Ret/DD':<7}")
    print("-" * 135)
    for _, r in gdf.sort_values("oos_pf", ascending=False).iterrows():
        print(f"{r['sl_mult']:<5.1f} | {r['tp_mult']:<5.1f} | {r['rr_ratio']:<5.2f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<5.1f} % | {r['oos_net_r']:>+8.1f} R | {r['oos_trades_per_yr']:<10.1f} | {r['oos_max_dd_r']:<5.1f} R | {r['tot_pf']:<7.2f} | {r['tot_wr']:<5.1f} % | {r['tot_net_r']:>+8.1f} R | {r['max_dd_r']:<5.1f} R | {r['ret_to_dd']:<7.1f}")

    # 9. Create 4-Panel Visualization Dashboard
    print("\nGenerating 4-panel heatmap and equity comparison dashboard...")
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    fig.patch.set_facecolor('#0E1117')
    for row_ax in axes:
        for ax in row_ax:
            ax.set_facecolor('#151922')

    # Pivot tables for heatmaps: rows = SL, cols = TP
    pf_pivot = gdf.pivot(index="sl_mult", columns="tp_mult", values="oos_pf").loc[sl_levels, tp_levels]
    wr_pivot = gdf.pivot(index="sl_mult", columns="tp_mult", values="oos_wr").loc[sl_levels, tp_levels]
    dd_pivot = gdf.pivot(index="sl_mult", columns="tp_mult", values="max_dd_r").loc[sl_levels, tp_levels]

    # Panel 1: Heatmap of Blind OOS Profit Factor
    ax1 = axes[0, 0]
    im1 = ax1.imshow(pf_pivot.values, cmap='viridis', aspect='auto')
    ax1.set_xticks(range(len(tp_levels)))
    ax1.set_xticklabels([f"{tp:.1f}x" for tp in tp_levels], fontsize=10, color='#E2E8F0')
    ax1.set_yticks(range(len(sl_levels)))
    ax1.set_yticklabels([f"{sl:.1f}x" for sl in sl_levels], fontsize=10, color='#E2E8F0')
    ax1.set_title("Blind OOS Profit Factor (2022-2026)", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax1.set_xlabel("Take-Profit Multiplier (x ATR)", fontsize=10, color='#A0AEC0')
    ax1.set_ylabel("Stop-Loss Multiplier (x ATR)", fontsize=10, color='#A0AEC0')
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label("OOS PF", color='#A0AEC0')
    cbar1.ax.yaxis.set_tick_params(color='#A0AEC0')
    plt.setp(plt.getp(cbar1.ax.axes, 'yticklabels'), color='#A0AEC0')
    for r in range(len(sl_levels)):
        for c_idx in range(len(tp_levels)):
            val = pf_pivot.values[r, c_idx]
            text_color = '#000000' if val > (pf_pivot.values.max() * 0.85) else '#FFFFFF'
            ax1.text(c_idx, r, f"{val:.2f}", ha='center', va='center', color=text_color, fontweight='bold', fontsize=11)

    # Panel 2: Heatmap of Blind OOS Win Rate (%)
    ax2 = axes[0, 1]
    im2 = ax2.imshow(wr_pivot.values, cmap='plasma', aspect='auto')
    ax2.set_xticks(range(len(tp_levels)))
    ax2.set_xticklabels([f"{tp:.1f}x" for tp in tp_levels], fontsize=10, color='#E2E8F0')
    ax2.set_yticks(range(len(sl_levels)))
    ax2.set_yticklabels([f"{sl:.1f}x" for sl in sl_levels], fontsize=10, color='#E2E8F0')
    ax2.set_title("Blind OOS Win Rate (%) (2022-2026)", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax2.set_xlabel("Take-Profit Multiplier (x ATR)", fontsize=10, color='#A0AEC0')
    ax2.set_ylabel("Stop-Loss Multiplier (x ATR)", fontsize=10, color='#A0AEC0')
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label("Win Rate %", color='#A0AEC0')
    cbar2.ax.yaxis.set_tick_params(color='#A0AEC0')
    plt.setp(plt.getp(cbar2.ax.axes, 'yticklabels'), color='#A0AEC0')
    for r in range(len(sl_levels)):
        for c_idx in range(len(tp_levels)):
            val = wr_pivot.values[r, c_idx]
            text_color = '#000000' if val > (wr_pivot.values.max() * 0.85) else '#FFFFFF'
            ax2.text(c_idx, r, f"{val:.1f}%", ha='center', va='center', color=text_color, fontweight='bold', fontsize=11)

    # Panel 3: Heatmap of 12-Year Max Drawdown (R)
    ax3 = axes[1, 0]
    im3 = ax3.imshow(dd_pivot.values, cmap='coolwarm_r', aspect='auto')
    ax3.set_xticks(range(len(tp_levels)))
    ax3.set_xticklabels([f"{tp:.1f}x" for tp in tp_levels], fontsize=10, color='#E2E8F0')
    ax3.set_yticks(range(len(sl_levels)))
    ax3.set_yticklabels([f"{sl:.1f}x" for sl in sl_levels], fontsize=10, color='#E2E8F0')
    ax3.set_title("12-Year Maximum Drawdown (R) [Lower = Safer]", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax3.set_xlabel("Take-Profit Multiplier (x ATR)", fontsize=10, color='#A0AEC0')
    ax3.set_ylabel("Stop-Loss Multiplier (x ATR)", fontsize=10, color='#A0AEC0')
    cbar3 = plt.colorbar(im3, ax=ax3)
    cbar3.set_label("Max DD (R)", color='#A0AEC0')
    cbar3.ax.yaxis.set_tick_params(color='#A0AEC0')
    plt.setp(plt.getp(cbar3.ax.axes, 'yticklabels'), color='#A0AEC0')
    for r in range(len(sl_levels)):
        for c_idx in range(len(tp_levels)):
            val = dd_pivot.values[r, c_idx]
            text_color = '#000000' if val < (dd_pivot.values.min() * 1.2) else '#FFFFFF'
            ax3.text(c_idx, r, f"{val:.1f}R", ha='center', va='center', color=text_color, fontweight='bold', fontsize=11)

    # Panel 4: Equity Curves of Top 4 Geometries
    ax4 = axes[1, 1]
    top_combos = [
        ("SL 1.2x, TP 2.0x (Baseline)", "SL_1.2_TP_2.0", '#00E676', 2.0),
        ("SL 1.4x, TP 2.5x (Balanced)", "SL_1.4_TP_2.5", '#00B0FF', 1.8),
        ("SL 1.5x, TP 2.6x (High Alpha)", "SL_1.5_TP_2.6", '#FFD700', 1.8),
        ("SL 1.1x, TP 2.0x (Tight Risk)", "SL_1.1_TP_2.0", '#E040FB', 1.6)
    ]
    # Check actual best combinations by OOS PF to pick the most meaningful curves
    top_by_oos_pf = gdf.sort_values("oos_pf", ascending=False)
    best_combo_row = top_by_oos_pf.iloc[0]
    second_combo_row = top_by_oos_pf.iloc[1]
    lowest_dd_row = gdf.sort_values("max_dd_r", ascending=True).iloc[0]
    highest_net_row = gdf.sort_values("oos_net_r", ascending=False).iloc[0]

    selected_keys = []
    combo_plot_specs = []

    def add_plot_spec(row, label_tag, col, width):
        k = f"SL_{row['sl_mult']:.1f}_TP_{row['tp_mult']:.1f}"
        if k not in selected_keys:
            selected_keys.append(k)
            combo_plot_specs.append((f"{label_tag} (SL {row['sl_mult']:.1f}x, TP {row['tp_mult']:.1f}x)", k, col, width))

    add_plot_spec(best_combo_row, "Champion OOS PF", '#00E676', 2.2)
    add_plot_spec(highest_net_row, "Champion Net Alpha", '#00B0FF', 1.8)
    add_plot_spec(lowest_dd_row, "Safest / Lowest DD", '#FFD700', 1.8)
    # Also add baseline SL 1.2x, TP 2.0x if not yet included
    base_row = gdf[(gdf["sl_mult"] == 1.2) & (gdf["tp_mult"] == 2.0)].iloc[0]
    add_plot_spec(base_row, "Baseline Reference", '#FF5252', 1.5)

    for label, k, col, lw in combo_plot_specs:
        tdf_sub = trade_series[k]
        cum_equity = tdf_sub["r"].cumsum()
        ax4.plot(cum_equity.values, label=f"{label} [Net: {cum_equity.iloc[-1]:+.1f}R]", color=col, linewidth=lw)

    ax4.set_title("12-Year Cumulative Alpha Curves (Top Geometries)", fontsize=13, fontweight='bold', color='#FFFFFF', pad=12)
    ax4.set_xlabel("Cumulative Trade Count", fontsize=10, color='#A0AEC0')
    ax4.set_ylabel("Cumulative Profit (Multiples of R)", fontsize=10, color='#A0AEC0')
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8.5, loc='upper left')

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "eurusd_active_mode_sl_tp_grid.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved dashboard chart to: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\eurusd_active_mode_sl_tp_grid.png")
    shutil.copyfile(chart_path, brain_chart)
    print(f"Copied dashboard chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_grid()
