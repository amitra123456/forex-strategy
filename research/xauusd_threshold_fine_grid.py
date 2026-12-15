"""
XAU/USD Fine-Grained M1 & M3 Threshold Sensitivity Laboratory (Champion M1-T2 + M3-T2 / M3-T4)
=============================================================================================
Analyzes threshold sensitivity for the Gold Champion Architectures:
- M1-T2 (6 Features): norm_ret_1b, norm_ret_3b, norm_ret_8b, norm_dist_ema20, close_loc, rsi_norm
- M3-T2 (9 Features): p_m1, m1_conviction + 7 volatility/structure features
- M3-T4 (15 Features): p_m1, m1_conviction + 13 volatility/MTF features

Explores:
- M1 Directional Probability Cutoffs: 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52
- M3 Percentile Cutoffs: P40, P45, P50 (Median), P55, P60, P65

Evaluates:
- 12-Year (2014-2026) & Blind Out-of-Sample (2022-2026)
- Metrics: Trade Count, Win Rate %, Profit Factor, Net Alpha (R), Max Drawdown (R)
- Generates 2D Heatmaps & Summary Reports
"""

import sys
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
import joblib
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10.0      # $0.10 per pip ($1.00 move = 10 pips)
SPREAD_VAL = 0.25    # Institutional spread on Gold ($0.25 = 2.5 pips)

def run_xauusd_threshold_grid():
    print("=" * 115)
    print("XAU/USD FINE-GRAINED M1 & M3 THRESHOLD SENSITIVITY GRID")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    print(f"Loading unified dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values
    print(f"Loaded {N:,d} bars | Train (2014-2021): {train_mask.sum():,d} | Blind OOS (2022-2026): {test_mask.sum():,d}")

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

    base_rate_b = target_m3_bull[train_mask].mean()
    base_rate_s = target_m3_bear[train_mask].mean()
    print(f"Target M3 Base Rate: Bullish={base_rate_b:.3f} | Bearish={base_rate_s:.3f} | Combined={(base_rate_b + base_rate_s)/2:.3f}")

    # Extract Valid Signals in Session Window (07:00 to 17:00 UTC) with 8 Elite Setups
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
    for i in range(100, N - 25):
        hr = hours[i]; dow = dows[i]
        if not (7 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 19): continue

        p_st = pst_arr[i]; c_st = st_arr[i]
        t_key = f"{p_st} -> {c_st}"
        if t_key in elite_map:
            valid_signals.append((i, elite_map[t_key], t_key))

    print(f"Total Refined Elite Sniper Setups (London/NY): {len(valid_signals)}")

    # Feature definitions for Champion M1-T2
    m1_fcols = ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "close_loc", "rsi_norm"]
    target_m1 = df["target_dir_4b"].values

    print("\nTraining Champion M1-T2 with 5-Fold OOF Meta-Stacking...")
    clf_m1 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_m1.fit(df.loc[train_mask, m1_fcols].values, target_m1[train_mask])
    p_te_m1 = clf_m1.predict_proba(df.loc[test_mask, m1_fcols].values)[:, 1]

    kf = KFold(n_splits=5, shuffle=False)
    oof_p = np.zeros(train_mask.sum())
    X_tr = df.loc[train_mask, m1_fcols].values
    y_tr = target_m1[train_mask]
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr)):
        f_clf = lgb.LGBMClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, verbosity=-1
        )
        f_clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_p[val_idx] = f_clf.predict_proba(X_tr[val_idx])[:, 1]

    p_m1_full = np.zeros(N)
    p_m1_full[train_mask] = oof_p
    p_m1_full[test_mask] = p_te_m1

    m1_conv_series = np.abs(p_m1_full - 0.50)
    m1_dir_series = np.where(p_m1_full >= 0.50, 1, -1)
    target_m3_aligned = np.where(m1_dir_series == 1, target_m3_bull, target_m3_bear)

    # Train Champion M3-T2 (9 Feats: robust, minimal drawdown)
    m3_aux_cols = ["norm_ema_spread_20_50", "atr_ratio", "close_loc", "bb_width_norm", "norm_dist_ema200", "norm_upper_wick", "norm_lower_wick"]
    X_m3 = np.column_stack([p_m1_full, m1_conv_series, df[m3_aux_cols].values])
    print(f"\nTraining Champion M3-T2 (Total Features: {X_m3.shape[1]})...")

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_m3.fit(X_m3[train_mask], target_m3_aligned[train_mask])
    p_tr_m3 = clf_m3.predict_proba(X_m3[train_mask])[:, 1]
    p_te_m3 = clf_m3.predict_proba(X_m3[test_mask])[:, 1]
    p_m3_full = clf_m3.predict_proba(X_m3)[:, 1]

    auc_tr = roc_auc_score(target_m3_aligned[train_mask], p_tr_m3)
    auc_te = roc_auc_score(target_m3_aligned[test_mask], p_te_m3)
    print(f"M3-T2 AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f} | Gap={auc_tr - auc_te:.4f}")

    # Threshold sweeps
    m1_cutoffs = [0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52]
    pct_cutoffs = [40, 45, 50, 55, 60, 65]
    m3_thresholds = {p: float(np.percentile(p_tr_m3, p)) for p in pct_cutoffs}

    print("\nM3 Percentile Cutoff Values (Train Distribution):")
    for p, val in m3_thresholds.items():
        print(f"  * P{p:02d} = {val:.4f}")

    grid_results = []

    print("\nRunning Fine-Grained 2D Sensitivity Grid...")
    for m1_cut in m1_cutoffs:
        for p_pct, m3_cut in m3_thresholds.items():
            trades = []
            last_exit = -1

            for i, sig, setup in valid_signals:
                if i <= last_exit: continue

                raw_p_m1 = p_m1_full[i]
                dir_p_m1 = raw_p_m1 if sig == "BUY" else (1.0 - raw_p_m1)

                if dir_p_m1 < m1_cut: continue
                if p_m3_full[i] < m3_cut: continue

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
                    "is_oos": test_mask[e_bar]
                })
                last_exit = exit_idx

            tdf = pd.DataFrame(trades)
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
                wr12 = pf12 = dd12 = wro = pfo = ddo = net_o = 0.0
                oos = []

            grid_results.append({
                "M1_Cut": m1_cut,
                "M3_Pct": f"P{p_pct}",
                "M3_Cut": m3_cut,
                "12Y_Trades": len(tdf),
                "12Y_Net_R": tdf["net_r"].sum() if len(tdf) > 0 else 0.0,
                "12Y_PF": pf12,
                "12Y_WR": wr12,
                "12Y_DD": dd12,
                "OOS_Trades": len(oos),
                "OOS_Net_R": net_o,
                "OOS_PF": pfo,
                "OOS_WR": wro,
                "OOS_DD": ddo
            })

    res_df = pd.DataFrame(grid_results)

    # Print summary table
    print("\n" + "=" * 125)
    print("XAU/USD THRESHOLD SENSITIVITY GRID RESULTS (M1 Cutoff x M3 Percentile)")
    print("=" * 125)
    print(f"{'M1 Cut':<8} | {'M3 Pct':<8} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'12Y Trds':<9} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y DD'}")
    print("-" * 125)
    for _, r in res_df.iterrows():
        print(f"{r['M1_Cut']:<8.2f} | {r['M3_Pct']:<8} | {r['OOS_Trades']:<9d} | {r['OOS_Net_R']:<+10.1f} | {r['OOS_PF']:<7.2f} | {r['OOS_WR']:<6.1f}% | {r['12Y_Trades']:<9d} | {r['12Y_Net_R']:<+10.1f} | {r['12Y_PF']:<7.2f} | {r['12Y_DD']:.1f}R")

    # Generate 2D Heatmap & Comparison Charts
    print("\nGenerating XAU/USD Threshold Fine Grid Heatmap & Diagnostic Charts...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: OOS Profit Factor Heatmap
    ax1 = axes[0, 0]
    pivot_pf = res_df.pivot(index="M1_Cut", columns="M3_Pct", values="OOS_PF")
    im1 = ax1.imshow(pivot_pf.values, cmap='viridis', aspect='auto')
    ax1.set_title("Blind OOS Profit Factor Heatmap (M1 Cut vs M3 Percentile)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(range(len(pivot_pf.columns)))
    ax1.set_yticks(range(len(pivot_pf.index)))
    ax1.set_xticklabels(pivot_pf.columns, color='#E2E8F0', fontsize=10)
    ax1.set_yticklabels([f"{y:.2f}" for y in pivot_pf.index], color='#E2E8F0', fontsize=10)
    ax1.set_xlabel("M3 Percentile Cutoff", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("M1 Cutoff Threshold", color='#A0AEC0', fontsize=10)

    for i in range(len(pivot_pf.index)):
        for j in range(len(pivot_pf.columns)):
            v = pivot_pf.values[i, j]
            ax1.text(j, i, f"{v:.2f}", ha='center', va='center', color='white' if v < 1.6 else 'black', fontweight='bold', fontsize=9)

    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.ax.tick_params(colors='#A0AEC0')

    # Panel 2: OOS Net Alpha (R) Heatmap
    ax2 = axes[0, 1]
    pivot_net = res_df.pivot(index="M1_Cut", columns="M3_Pct", values="OOS_Net_R")
    im2 = ax2.imshow(pivot_net.values, cmap='plasma', aspect='auto')
    ax2.set_title("Blind OOS Net Alpha (R) Heatmap (2022-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(range(len(pivot_net.columns)))
    ax2.set_yticks(range(len(pivot_net.index)))
    ax2.set_xticklabels(pivot_net.columns, color='#E2E8F0', fontsize=10)
    ax2.set_yticklabels([f"{y:.2f}" for y in pivot_net.index], color='#E2E8F0', fontsize=10)
    ax2.set_xlabel("M3 Percentile Cutoff", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("M1 Cutoff Threshold", color='#A0AEC0', fontsize=10)

    for i in range(len(pivot_net.index)):
        for j in range(len(pivot_net.columns)):
            v = pivot_net.values[i, j]
            ax2.text(j, i, f"+{v:.1f}", ha='center', va='center', color='white' if v < 20 else 'black', fontweight='bold', fontsize=9)

    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.ax.tick_params(colors='#A0AEC0')

    # Panel 3: OOS Trade Frequency vs M1 Cutoff
    ax3 = axes[1, 0]
    for p_pct in ["P40", "P50", "P60"]:
        sub = res_df[res_df["M3_Pct"] == p_pct]
        ax3.plot(sub["M1_Cut"], sub["OOS_Trades"], marker='o', linewidth=2.0, label=f"M3 {p_pct}")
    ax3.set_title("OOS Trade Count (4.5 Years) vs M1 Threshold", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_xlabel("M1 Probability Cutoff", color='#A0AEC0', fontsize=10)
    ax3.set_ylabel("Trade Count", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 4: 12-Year Max Drawdown vs M1 Cutoff
    ax4 = axes[1, 1]
    for p_pct in ["P40", "P50", "P60"]:
        sub = res_df[res_df["M3_Pct"] == p_pct]
        ax4.plot(sub["M1_Cut"], sub["12Y_DD"], marker='s', linewidth=2.0, label=f"M3 {p_pct}")
    ax4.set_title("12-Year Max Drawdown (R) vs M1 Threshold", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_xlabel("M1 Probability Cutoff", color='#A0AEC0', fontsize=10)
    ax4.set_ylabel("Max Drawdown (R)", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "xauusd_threshold_fine_grid.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved threshold grid chart: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\xauusd_threshold_fine_grid.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

    # Save CSV
    csv_path = PROJECT_ROOT / "research" / "xauusd_threshold_fine_grid_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path}")

    # Persist the champion trained models bundle for Gold
    models_dir = PROJECT_ROOT / "models"
    bundle_path = models_dir / "xauusd_champion_bundle.joblib"
    joblib.dump({
        "m1_model": clf_m1,
        "m3_model": clf_m3,
        "m1_features": m1_fcols,
        "m3_features": ["p_m1", "m1_conviction"] + m3_aux_cols,
        "m3_median_threshold": m3_thresholds[50],
        "m1_cutoff_default": 0.46,
        "target_geometry": {"sl_mult": 1.5, "tp_mult": 2.5, "max_bars": 24},
        "session_hours": [7, 17],
        "elite_setups": list(elite_map.keys())
    }, bundle_path)
    print(f"\nPersisted Champion Gold Model Bundle: {bundle_path}")

if __name__ == "__main__":
    run_xauusd_threshold_grid()
