"""
XAU/USD (Gold) Refined Sniper & Combinatorial M1/M3 Laboratory (2014-2026)
==========================================================================
Analyzes 100% Volatility-Normalized Gold Dataset across 12 Years:
1. Target Setups (First-Principles Discoveries):
   - BULL_BULL_BEAR -> BULL_BULL_BULL (BUY, Pullback Turn Long)
   - BEAR_BEAR_BULL -> BEAR_BEAR_BEAR (SELL, Pullback Turn Short)
   - BEAR_BULL_BEAR -> BEAR_BULL_BULL (SELL, HTF Reversal Breakdown Short)
   - BEAR_BEAR_BULL -> BEAR_BULL_BULL (SELL, Reversal Breakdown Short)
   - BEAR_BULL_BEAR -> BEAR_BEAR_BEAR (SELL, Full Bear Alignment Short)
   - BULL_BULL_BULL -> BULL_BULL_BEAR (SELL, Pullback Rejection Short)
   - BULL_BULL_BEAR -> BULL_BEAR_BEAR (LONG, Mean Reversion Long)
   - BEAR_BEAR_BEAR -> BEAR_BEAR_BULL (SHORT, Bear Extension Short)
2. Target Geometry:
   - 24-Bar Max Hold Horizon (6 hours)
   - 1.5x ATR SL, 2.5x ATR TP (Standard Institutional Geometry)
3. Session Window:
   - London Open through New York Core: 07:00 to 17:00 UTC
4. 4x4 Combinatorial Grid for M1 (3, 6, 9, 12 Feats) & M3 (6, 9, 12, 15 Feats):
   - Strict Zero Data Leakage: 2014-2021 Train, 2022-2026 Blind OOS
   - 5-Fold OOF Meta-Stacking for M1 fed into M3
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10.0   # $0.10 per pip ($1.00 move = 10 pips)
SPREAD_VAL = 0.25  # Institutional spread on Gold ($0.25 = 2.5 pips)

def run_gold_lab():
    print("=" * 115)
    print("XAU/USD (GOLD) REFINED SNIPER & COMBINATORIAL M1/M3 LABORATORY (2014-2026)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values
    print(f"Loaded {N:,d} bars | Train: {train_mask.sum():,d} | Blind OOS: {test_mask.sum():,d}")

    # Non-parametric MTF States
    df["d1_bull"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull"] = df["h1_norm_ema_spread_20_50"] > 0

    df["state_3tier"] = (
        np.where(df["d1_bull"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull"], "BULL", "BEAR")
    )
    df["prev_state_3tier"] = df["state_3tier"].shift(1)

    c_arr = df["close"].values
    o_arr = df["open"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    atr_arr = df["atr_15"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    st_arr = df["state_3tier"].values
    pst_arr = df["prev_state_3tier"].values
    times = df["time"].values

    # Pre-compute Target M3: 2.5x TP vs 1.5x SL within 24 bars (~6 hours)
    print("\nComputing Causal Target M3 for Gold (24-bar horizon, 1.5x SL, 2.5x TP)...")
    target_m3_bull = np.zeros(N, dtype=int)
    target_m3_bear = np.zeros(N, dtype=int)

    for i in range(100, N - 25):
        cur_atr = atr_arr[i] if atr_arr[i] > 0.5 else 1.5
        entry = c_arr[i]
        tp_b = entry + (2.5 * cur_atr)
        sl_b = entry - (1.5 * cur_atr)
        for k in range(1, 25):
            idx = i + k
            if l_arr[idx] <= sl_b: break
            if h_arr[idx] >= tp_b: target_m3_bull[i] = 1; break

        tp_s = entry - (2.5 * cur_atr)
        sl_s = entry + (1.5 * cur_atr)
        for k in range(1, 25):
            idx = i + k
            if h_arr[idx] >= sl_s: break
            if l_arr[idx] <= tp_s: target_m3_bear[i] = 1; break

    print(f"Target M3 Base Rate: Bullish={target_m3_bull[train_mask].mean():.3f} | Bearish={target_m3_bear[train_mask].mean():.3f}")

    # Extract Valid Signals in Session Window (07:00 to 17:00 UTC) with Elite Sniper Setups
    elite_map = {
        "BEAR_BULL_BEAR -> BEAR_BULL_BULL": "SELL",
        "BEAR_BEAR_BULL -> BEAR_BULL_BULL": "SELL",
        "BEAR_BULL_BEAR -> BEAR_BEAR_BEAR": "SELL",
        "BULL_BULL_BEAR -> BULL_BULL_BULL": "BUY",
        "BEAR_BEAR_BULL -> BEAR_BEAR_BEAR": "SELL",
        "BULL_BULL_BULL -> BULL_BULL_BEAR": "SELL",
        "BULL_BULL_BEAR -> BULL_BEAR_BEAR": "BUY",
        "BEAR_BEAR_BEAR -> BEAR_BEAR_BULL": "SELL"
    }

    valid_signals = []
    setup_counts = {}

    for i in range(100, N - 25):
        hr = hours[i]; dow = dows[i]
        if not (7 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 19): continue

        p_st = pst_arr[i]; c_st = st_arr[i]
        t_key = f"{p_st} -> {c_st}"
        if t_key in elite_map:
            sig = elite_map[t_key]
            valid_signals.append((i, sig, t_key))
            setup_counts[t_key] = setup_counts.get(t_key, 0) + 1

    print(f"Total Refined Elite Sniper Setups in London/NY Session: {len(valid_signals)}")
    for s_name, cnt in setup_counts.items():
        print(f"  * {s_name:<35}: {cnt} setups")

    # M1 and M3 Feature Tiers for Gold
    m1_tier_defs = {
        "M1-T1 (3 Feats)": ["norm_ret_1b", "norm_ret_3b", "rsi_norm"],
        "M1-T2 (6 Feats)": ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "close_loc", "rsi_norm"],
        "M1-T3 (9 Feats)": ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "close_loc", "rsi_norm", "norm_body", "norm_upper_wick", "norm_lower_wick"],
        "M1-T4 (12 Feats)": ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "close_loc", "rsi_norm", "norm_body", "norm_upper_wick", "norm_lower_wick", "h1_norm_ret_4b", "h1_norm_ema_spread_20_50", "h1_rsi_norm"]
    }

    m3_tier_aux_defs = {
        "M3-T1 (6 Feats)": ["norm_ema_spread_20_50", "atr_ratio", "close_loc", "bb_width_norm"],
        "M3-T2 (9 Feats)": ["norm_ema_spread_20_50", "atr_ratio", "close_loc", "bb_width_norm", "norm_dist_ema200", "norm_upper_wick", "norm_lower_wick"],
        "M3-T3 (12 Feats)": ["norm_ema_spread_20_50", "atr_ratio", "close_loc", "bb_width_norm", "norm_dist_ema200", "norm_upper_wick", "norm_lower_wick", "h1_norm_ema_spread_20_50", "h4_norm_ema_spread_20_50", "d1_norm_dist_ema50"],
        "M3-T4 (15 Feats)": ["norm_ema_spread_20_50", "atr_ratio", "close_loc", "bb_width_norm", "norm_dist_ema200", "norm_upper_wick", "norm_lower_wick", "h1_norm_ema_spread_20_50", "h4_norm_ema_spread_20_50", "d1_norm_dist_ema50", "w1_norm_dist_ema50", "h1_rsi_norm", "norm_ret_16b"]
    }

    target_m1 = df["target_dir_4b"].values

    # Train M1 with 5-Fold OOF Meta-Stacking
    print("\nTraining M1 Tiers with 5-Fold OOF Meta-Stacking...")
    m1_models = {}
    m1_preds_df = pd.DataFrame(index=df.index)
    kf = KFold(n_splits=5, shuffle=False)

    for m1_name, f_cols in m1_tier_defs.items():
        clf = lgb.LGBMClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
        )
        clf.fit(df.loc[train_mask, f_cols].values, target_m1[train_mask])
        p_te = clf.predict_proba(df.loc[test_mask, f_cols].values)[:, 1]

        oof_p = np.zeros(train_mask.sum())
        X_tr = df.loc[train_mask, f_cols].values
        y_tr = target_m1[train_mask]
        for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr)):
            f_clf = lgb.LGBMClassifier(
                n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
                subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, verbosity=-1
            )
            f_clf.fit(X_tr[tr_idx], y_tr[tr_idx])
            oof_p[val_idx] = f_clf.predict_proba(X_tr[val_idx])[:, 1]

        col_m1 = f"p_{m1_name[:5]}"
        p_full = np.zeros(N)
        p_full[train_mask] = oof_p
        p_full[test_mask] = p_te
        m1_preds_df[col_m1] = p_full
        m1_models[m1_name] = clf

    # Evaluate 4x4 Grid
    print("\nEvaluating 4x4 Combinatorial Grid on Refined Sniper Setups for Gold...")
    grid_results = []
    trade_logs = {}

    for m1_name in m1_tier_defs.keys():
        col_m1 = f"p_{m1_name[:5]}"
        p_m1_series = m1_preds_df[col_m1].values
        m1_conv_series = np.abs(p_m1_series - 0.50)
        m1_dir_series = np.where(p_m1_series >= 0.50, 1, -1)

        target_m3_aligned = np.where(m1_dir_series == 1, target_m3_bull, target_m3_bear)

        for m3_name, aux_cols in m3_tier_aux_defs.items():
            X_m3 = np.column_stack([p_m1_series, m1_conv_series, df[aux_cols].values])
            f_count_m3 = X_m3.shape[1]

            clf_m3 = lgb.LGBMClassifier(
                n_estimators=120, max_depth=3, learning_rate=0.03, num_leaves=8,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
            )
            clf_m3.fit(X_m3[train_mask], target_m3_aligned[train_mask])

            p_tr_m3 = clf_m3.predict_proba(X_m3[train_mask])[:, 1]
            p_te_m3 = clf_m3.predict_proba(X_m3[test_mask])[:, 1]

            auc_tr_m3 = roc_auc_score(target_m3_aligned[train_mask], p_tr_m3)
            auc_te_m3 = roc_auc_score(target_m3_aligned[test_mask], p_te_m3)
            gap_m3 = auc_tr_m3 - auc_te_m3

            m3_thresh = float(np.percentile(p_tr_m3, 50))
            p_m3_full = clf_m3.predict_proba(X_m3)[:, 1]

            # Backtest strategy with 24-bar hold
            trades = []
            last_exit = -1

            for i, sig, setup in valid_signals:
                if i <= last_exit: continue

                raw_p_m1 = p_m1_series[i]
                dir_p_m1 = raw_p_m1 if sig == "BUY" else (1.0 - raw_p_m1)

                # M1 Gate: 0.46
                if dir_p_m1 < 0.46: continue
                # M3 Gate: Median
                if p_m3_full[i] < m3_thresh: continue

                size = float(np.clip(1.0 + 5.0 * (dir_p_m1 - 0.50), 0.3, 1.5))
                e_bar = i + 1
                cur_atr = atr_arr[i] if atr_arr[i] > 0.5 else 1.5
                sl_dist = 1.5 * cur_atr
                tp_dist = 2.5 * cur_atr
                p_open = o_arr[e_bar]
                entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
                sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(e_bar, min(e_bar + 24, N)):
                    cur_h = h_arr[k]; cur_l = l_arr[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c_arr[k] - entry_p) if sig == "BUY" else (entry_p - (c_arr[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = 2.5 / 1.5; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.5 / 1.5; exit_idx = k; break
                else:
                    exit_idx = min(e_bar + 23, N - 1)
                    diff = (c_arr[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c_arr[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({
                    "time": times[e_bar],
                    "net_r": unscaled_r * size,
                    "setup": setup,
                    "is_oos": test_mask[e_bar]
                })
                last_exit = exit_idx

            tdf = pd.DataFrame(trades)
            combo_label = f"{m1_name[:5]}+{m3_name[:5]}"
            trade_logs[combo_label] = tdf

            if len(tdf) > 0:
                w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
                l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
                wr12 = (tdf["net_r"] > 0).mean() * 100.0
                pf12 = w12 / l12 if l12 > 0 else 99.0
                c12 = tdf["net_r"].cumsum()
                dd12 = (c12.cummax() - c12).max()

                oos = tdf[tdf["is_oos"]]
                wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
                lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
                wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
                pfo = wo / lo if lo > 0 else 99.0
                net_o = oos["net_r"].sum() if len(oos) > 0 else 0
                co = oos["net_r"].cumsum() if len(oos) > 0 else pd.Series([0])
                ddo = (co.cummax() - co).max() if len(oos) > 0 else 0
            else:
                wr12 = pf12 = dd12 = wro = pfo = ddo = 0.0
                net_o = 0.0
                oos = []

            grid_results.append({
                "M1_Tier": m1_name,
                "M3_Tier": m3_name,
                "Combo": combo_label,
                "M1_Feats": len(m1_tier_defs[m1_name]),
                "M3_Feats": f_count_m3,
                "M3_Train_AUC": auc_tr_m3,
                "M3_OOS_AUC": auc_te_m3,
                "M3_Gap": gap_m3,
                "12Y_Trds": len(tdf),
                "12Y_Net": tdf["net_r"].sum() if len(tdf) > 0 else 0.0,
                "12Y_PF": pf12,
                "12Y_WR": wr12,
                "12Y_DD": dd12,
                "OOS_Trds": len(oos),
                "OOS_Net": net_o,
                "OOS_PF": pfo,
                "OOS_WR": wro,
                "OOS_DD": ddo
            })

    grid_df = pd.DataFrame(grid_results)
    grid_df.sort_values(by=["OOS_PF", "OOS_Net"], ascending=False, inplace=True)
    grid_df.reset_index(drop=True, inplace=True)

    print("\n" + "=" * 135)
    print("RANKED XAU/USD (GOLD) REFINED 4x4 COMBINATORIAL GRID RESULTS (SORTED BY BLIND OOS PROFIT FACTOR)")
    print("=" * 135)
    print(f"{'Combo':<14} | {'M1 (Feats)':<12} | {'M3 (Feats)':<12} | {'M3 OOS AUC':<10} | {'M3 Gap':<8} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR':<6} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y DD'}")
    print("-" * 135)
    for _, r in grid_df.iterrows():
        print(f"{r['Combo']:<14} | {r['M1_Tier'][:5]+' ('+str(r['M1_Feats'])+')':<12} | {r['M3_Tier'][:5]+' ('+str(r['M3_Feats'])+')':<12} | {r['M3_OOS_AUC']:<10.4f} | {r['M3_Gap']:<8.4f} | {r['OOS_Trds']:<8d} | {r['OOS_Net']:<+10.1f} | {r['OOS_PF']:<6.2f} | {r['OOS_WR']:<5.1f}% | {r['12Y_Net']:<+10.1f} | {r['12Y_PF']:<6.2f} | {r['12Y_DD']:.1f}R")

    # Generate Chart
    print("\nGenerating comprehensive XAU/USD (Gold) refined research dashboard...")
    fig, axes = plt.subplots(2, 2, figsize=(17, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Heatmap
    ax1 = axes[0, 0]
    m1_labels = list(m1_tier_defs.keys())
    m3_labels = list(m3_tier_aux_defs.keys())
    pf_matrix = np.zeros((4, 4))

    for idx1, m1_k in enumerate(m1_labels):
        for idx2, m3_k in enumerate(m3_labels):
            match = grid_df[(grid_df["M1_Tier"] == m1_k) & (grid_df["M3_Tier"] == m3_k)]
            if len(match) > 0:
                pf_matrix[idx1, idx2] = match["OOS_PF"].iloc[0]

    im = ax1.imshow(pf_matrix, cmap='viridis', aspect='auto')
    ax1.set_title("XAU/USD (Gold) Blind OOS Profit Factor Heatmap (M1 vs M3 Tiers)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels([f"M3-T{i+1}" for i in range(4)], color='#E2E8F0', fontsize=10)
    ax1.set_yticklabels([f"M1-T{i+1}" for i in range(4)], color='#E2E8F0', fontsize=10)
    ax1.set_xlabel("M3 Architecture Tier", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("M1 Architecture Tier", color='#A0AEC0', fontsize=10)

    for i in range(4):
        for j in range(4):
            val = pf_matrix[i, j]
            ax1.text(j, i, f"{val:.2f}", ha='center', va='center', color='white' if val < 1.5 else 'black', fontweight='bold', fontsize=10)

    cbar = plt.colorbar(im, ax=ax1)
    cbar.ax.tick_params(colors='#A0AEC0')

    # Panel 2: Generalization Gap
    ax2 = axes[0, 1]
    gaps_m3 = [grid_df[grid_df["M3_Tier"] == m3_k]["M3_Gap"].mean() for m3_k in m3_labels]
    aucs_m3 = [grid_df[grid_df["M3_Tier"] == m3_k]["M3_OOS_AUC"].mean() for m3_k in m3_labels]
    x_pos = np.arange(4)
    width = 0.35
    ax2.bar(x_pos - width/2, aucs_m3, width=width, color='#FFD700', label='Mean M3 OOS AUC', alpha=0.85)
    ax2_twin = ax2.twinx()
    ax2_twin.tick_params(colors='#A0AEC0', labelsize=10)
    ax2_twin.plot(x_pos, gaps_m3, color='#FF5252', marker='o', linewidth=2.0, label='Mean Overfit Gap')
    ax2.set_title("Gold M3 Out-of-Sample AUC vs Overfitting Gap Across Tiers", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["T1 (6F)", "T2 (9F)", "T3 (12F)", "T4 (15F)"], color='#E2E8F0', fontsize=10)
    ax2.set_ylabel("M3 OOS AUC", color='#FFD700', fontsize=10)
    ax2_twin.set_ylabel("Generalization Gap", color='#FF5252', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)

    # Panel 3: Blind OOS Equity Curves for Top 4 Combos
    ax3 = axes[1, 0]
    top_4_combos = grid_df.head(4)["Combo"].tolist()
    colors_top = ['#FFD700', '#00E676', '#00E5FF', '#AB47BC']

    for c_idx, c_label in enumerate(top_4_combos):
        tdf = trade_logs[c_label]
        oos = tdf[tdf["is_oos"]].sort_values("time")
        if len(oos) > 0:
            ax3.plot(oos["time"], oos["net_r"].cumsum(), label=f"{c_label} (PF {grid_df.loc[grid_df['Combo']==c_label, 'OOS_PF'].iloc[0]:.2f})", color=colors_top[c_idx], linewidth=2.0)

    ax3.set_title("XAU/USD Refined Blind OOS Cumulative Equity Curves (Top 4 Combos)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylabel("OOS Net Alpha (R)", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=8)

    # Panel 4: Top 5 Combos Bar Comparison
    ax4 = axes[1, 1]
    top_5_df = grid_df.head(5)
    x_5 = np.arange(5)
    bars_pf = ax4.bar(x_5 - width/2, top_5_df["OOS_PF"], width=width, color='#FFD700', alpha=0.85, label='OOS Profit Factor')
    ax4_twin2 = ax4.twinx()
    ax4_twin2.tick_params(colors='#A0AEC0', labelsize=10)
    bars_dd = ax4_twin2.bar(x_5 + width/2, top_5_df["12Y_DD"], width=width, color='#FF5252', alpha=0.85, label='12Y Max DD (R)')
    ax4.set_title("Gold Top 5 Combos: OOS Profit Factor vs 12Y Max Drawdown", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xticks(x_5)
    ax4.set_xticklabels(top_5_df["Combo"], color='#E2E8F0', fontsize=9)
    ax4.set_ylabel("Profit Factor", color='#FFD700', fontsize=10)
    ax4_twin2.set_ylabel("12Y Max Drawdown (R)", color='#FF5252', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "xauusd_refined_sniper_ml_lab.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved refined research chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\xauusd_refined_sniper_ml_lab.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

    # Save grid dataframe
    csv_path = PROJECT_ROOT / "research" / "xauusd_sniper_ml_champion_lab_results.csv"
    grid_df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path}")

if __name__ == "__main__":
    run_gold_lab()
