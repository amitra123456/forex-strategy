"""
EUR/USD Fine-Grained M1 & M3 Threshold Sensitivity Laboratory (Champion M1-T2 + M3-T3)
=====================================================================================
Analyzes threshold sensitivity for the EUR/USD Champion Architecture:
- M1-T2 (6 Features): norm_ret_1b, norm_ret_3b, norm_ret_8b, norm_dist_ema20, close_loc, rsi_norm
- M3-T3 (12 Features): p_m1, m1_conviction + 10 structural MTF features

Explores:
- M1 Directional Probability Cutoffs: 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52
- M3 Probability Cutoffs: sweeping around and above the empirical median

Evaluates:
- 12-Year (2014-2026) & Blind Out-of-Sample (2022-2026)
- Metrics: Trade Count, Win Rate %, Profit Factor, Net Alpha (R), Max Drawdown (R)
- Generates 2D Heatmap & Persists Champion Bundle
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
PIP_MULT = 10000.0
SPREAD_VAL = 0.6 / PIP_MULT  # 0.6 pips institutional fixed spread for EUR/USD

def run_eurusd_threshold_grid():
    print("=" * 115)
    print("EUR/USD FINE-GRAINED M1 & M3 THRESHOLD SENSITIVITY GRID (CHAMPION M1-T2 + M3-T3)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_5tier_normalized_12y.parquet"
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
    print("\nComputing Causal Target M3 for EUR/USD (24-bar horizon, 1.5x SL, 2.5x TP)...")
    target_m3_bull = np.zeros(N, dtype=int)
    target_m3_bear = np.zeros(N, dtype=int)

    for i in range(100, N - 25):
        cur_atr = atr_arr[i] if atr_arr[i] > 0.0003 else 0.0008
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

    # Extract Valid Signals in NY Core (12:00 - 17:00 UTC) with Refined Sniper Setups
    valid_signals = []
    for i in range(100, N - 25):
        hr = hours[i]; dow = dows[i]
        if not (12 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 19): continue

        p_st = pst_arr[i]; c_st = st_arr[i]
        sig = None
        setup = None

        # Setup 1: H4 Expansion Wave Long
        if p_st == "BULL_BEAR_BULL" and c_st == "BULL_BULL_BULL":
            sig = "BUY"; setup = "H4_EXPANSION_LONG"
        # Setup 2: H1 Pullback Turn Long
        elif p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL":
            sig = "BUY"; setup = "H1_PULLBACK_LONG"
        # Setup 3: H4 Expansion Wave Short
        elif p_st == "BEAR_BULL_BEAR" and c_st == "BEAR_BEAR_BEAR":
            sig = "SELL"; setup = "H4_EXPANSION_SHORT"
        # Setup 4: HTF Breakdown Reversal Short
        elif p_st == "BULL_BULL_BEAR" and c_st == "BULL_BEAR_BEAR":
            sig = "SELL"; setup = "HTF_BREAKDOWN_SHORT"

        if sig is not None:
            valid_signals.append((i, sig, setup))

    print(f"Total Base Sniper Setups Available in NY Core: {len(valid_signals)}")

    # Feature Specifications for Champion
    m1_features = ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "close_loc", "rsi_norm"]
    m3_aux_features = [
        "norm_ema_spread_20_50", "atr_ratio", "close_loc", "bb_width_norm",
        "norm_dist_ema200", "norm_upper_wick", "norm_lower_wick",
        "h1_norm_ema_spread_20_50", "h4_norm_ema_spread_20_50", "d1_norm_dist_ema50"
    ]

    target_m1 = df["target_dir_4b"].values

    # Train M1-T2 with 5-Fold OOF Meta-Stacking
    print("\nTraining M1-T2 (6 Features) with 5-Fold OOF Meta-Stacking...")
    clf_m1 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_m1.fit(df.loc[train_mask, m1_features].values, target_m1[train_mask])
    p_te_m1 = clf_m1.predict_proba(df.loc[test_mask, m1_features].values)[:, 1]

    oof_p_m1 = np.zeros(train_mask.sum())
    X_tr_m1 = df.loc[train_mask, m1_features].values
    y_tr_m1 = target_m1[train_mask]
    kf = KFold(n_splits=5, shuffle=False)

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr_m1)):
        f_clf = lgb.LGBMClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, verbosity=-1
        )
        f_clf.fit(X_tr_m1[tr_idx], y_tr_m1[tr_idx])
        oof_p_m1[val_idx] = f_clf.predict_proba(X_tr_m1[val_idx])[:, 1]

    p_m1_full = np.zeros(N)
    p_m1_full[train_mask] = oof_p_m1
    p_m1_full[test_mask] = p_te_m1

    m1_conv_full = np.abs(p_m1_full - 0.50)
    m1_dir_full = np.where(p_m1_full >= 0.50, 1, -1)
    target_m3_aligned = np.where(m1_dir_full == 1, target_m3_bull, target_m3_bear)

    # Train M3-T3 (12 Features: p_m1, m1_conv + 10 aux)
    print("Training M3-T3 (12 Features) on OOF Meta-Stacked Signals...")
    X_m3 = np.column_stack([p_m1_full, m1_conv_full, df[m3_aux_features].values])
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
    print(f"M3-T3 ROC-AUC -> Train: {auc_tr:.4f} | Blind OOS: {auc_te:.4f} | Overfit Gap: {auc_tr - auc_te:.4f}")

    # Check M3 Distribution Quantiles
    m3_quantiles = np.percentile(p_tr_m3, [20, 30, 40, 50, 60, 70, 80, 90])
    print(f"\nM3 Training Probabilities Distribution Quantiles:")
    for q_pct, val in zip([20, 30, 40, 50, 60, 70, 80, 90], m3_quantiles):
        print(f"  * {q_pct}th Percentile: {val:.4f}")

    median_m3 = float(np.percentile(p_tr_m3, 50))
    print(f"\nEmpirical M3 Median Threshold: {median_m3:.4f}")

    # Save Bundle to models/live/
    bundle_dest = PROJECT_ROOT / "models" / "live" / "EURUSD_M15_M1T2_M3T3_bundle.joblib"
    bundle = {
        "pair": "EURUSD",
        "timeframe": "M15",
        "m1_model": clf_m1,
        "m3_model": clf_m3,
        "m1_features": m1_features,
        "m3_aux_features": m3_aux_features,
        "m1_feature_count": len(m1_features),
        "m3_feature_count": 2 + len(m3_aux_features),
        "target_m3_horizon_bars": 24,
        "sl_mult": 1.5,
        "tp_mult": 2.5,
        "empirical_m3_median": median_m3,
        "m3_train_auc": auc_tr,
        "m3_oos_auc": auc_te,
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat()
    }
    joblib.dump(bundle, bundle_dest)
    print(f"Persisted Champion Bundle: {bundle_dest}")

    # Grid Sweep Definition
    m1_cutoffs = [0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51, 0.52]
    # Sweep M3 around median (~0.27) to selective (~0.34)
    m3_cutoffs = [0.2400, 0.2550, 0.2700, round(median_m3, 4), 0.2850, 0.3000, 0.3200, 0.3400]
    m3_cutoffs = sorted(list(set(m3_cutoffs)))

    results = []

    def simulate(m1_cut, m3_cut):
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
            cur_atr = atr_arr[i] if atr_arr[i] > 0.0003 else 0.0008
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
        if len(tdf) == 0:
            return {
                "m1_cut": m1_cut, "m3_cut": m3_cut,
                "12y_trades": 0, "oos_trades": 0,
                "12y_net": 0.0, "oos_net": 0.0,
                "12y_pf": 0.0, "oos_pf": 0.0,
                "12y_wr": 0.0, "oos_wr": 0.0,
                "12y_dd": 0.0, "oos_dd": 0.0
            }

        w = tdf[tdf["net_r"] > 0]["net_r"].sum()
        l = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
        pf = w / l if l > 0 else (99.0 if w > 0 else 0.0)
        wr = (tdf["net_r"] > 0).mean() * 100.0
        net = tdf["net_r"].sum()
        c = tdf["net_r"].cumsum()
        dd = (c.cummax() - c).max()

        oos = tdf[tdf["is_oos"]]
        if len(oos) > 0:
            oos_w = oos[oos["net_r"] > 0]["net_r"].sum()
            oos_l = abs(oos[oos["net_r"] <= 0]["net_r"].sum())
            oos_pf = oos_w / oos_l if oos_l > 0 else (99.0 if oos_w > 0 else 0.0)
            oos_wr = (oos["net_r"] > 0).mean() * 100.0
            oos_net = oos["net_r"].sum()
            co = oos["net_r"].cumsum()
            oos_dd = (co.cummax() - co).max()
        else:
            oos_pf = oos_wr = oos_net = oos_dd = 0.0

        return {
            "m1_cut": m1_cut, "m3_cut": m3_cut,
            "12y_trades": len(tdf), "oos_trades": len(oos),
            "12y_net": net, "oos_net": oos_net,
            "12y_pf": pf, "oos_pf": oos_pf,
            "12y_wr": wr, "oos_wr": oos_wr,
            "12y_dd": dd, "oos_dd": oos_dd
        }

    print("\nRunning Threshold Sensitivity Grid Simulations...")
    for m1_c in m1_cutoffs:
        for m3_c in m3_cutoffs:
            res = simulate(m1_c, m3_c)
            results.append(res)

    res_df = pd.DataFrame(results)

    # Print summary table
    print("\n" + "=" * 135)
    print(f"{'M1 Cut':<8} | {'M3 Cut':<8} | {'12Y Trds':<9} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y WR':<7} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'OOS DD'}")
    print("-" * 135)
    for _, r in res_df.iterrows():
        print(f"{r['m1_cut']:<8.2f} | {r['m3_cut']:<8.4f} | {int(r['12y_trades']):<9d} | {r['12y_net']:<+10.1f} | {r['12y_pf']:<7.2f} | {r['12y_wr']:<6.1f}% | {int(r['oos_trades']):<9d} | {r['oos_net']:<+10.1f} | {r['oos_pf']:<7.2f} | {r['oos_wr']:<6.1f}% | {r['oos_dd']:.1f}R")

    # Generate 2D Heatmaps
    print("\nGenerating Fine-Grained Threshold Heatmap...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax in axes:
        ax.set_facecolor('#111622')
        ax.tick_params(colors='#A0AEC0', labelsize=9)
        for spine in ax.spines.values():
            spine.set_color('#2D3748')

    # Matrix 1: OOS Profit Factor
    ax1 = axes[0]
    pf_mat = np.zeros((len(m1_cutoffs), len(m3_cutoffs)))
    trd_mat = np.zeros((len(m1_cutoffs), len(m3_cutoffs)))

    for i, m1_c in enumerate(m1_cutoffs):
        for j, m3_c in enumerate(m3_cutoffs):
            row = res_df[(res_df["m1_cut"] == m1_c) & (res_df["m3_cut"] == m3_c)].iloc[0]
            pf_mat[i, j] = min(row["oos_pf"], 6.0) # cap display at 6 for color contrast
            trd_mat[i, j] = row["oos_trades"]

    im1 = ax1.imshow(pf_mat, cmap='viridis', aspect='auto')
    ax1.set_title("EUR/USD Champion (M1-T2+M3-T3): Blind OOS Profit Factor", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(range(len(m3_cutoffs)))
    ax1.set_yticks(range(len(m1_cutoffs)))
    ax1.set_xticklabels([f"{v:.4f}" for v in m3_cutoffs], color='#E2E8F0', fontsize=8, rotation=35)
    ax1.set_yticklabels([f"{v:.2f}" for v in m1_cutoffs], color='#E2E8F0', fontsize=9)
    ax1.set_xlabel("M3 Cutoff (p_m3 >= threshold)", color='#A0AEC0', fontsize=10)
    ax1.set_ylabel("M1 Cutoff (P_dir >= threshold)", color='#A0AEC0', fontsize=10)

    for i in range(len(m1_cutoffs)):
        for j in range(len(m3_cutoffs)):
            val = pf_mat[i, j]
            ax1.text(j, i, f"{val:.2f}", ha='center', va='center', color='white' if val < 2.0 else 'black', fontweight='bold', fontsize=8)

    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.ax.tick_params(colors='#A0AEC0')

    # Matrix 2: Blind OOS Net Alpha (R) with Trade Count Annotations
    ax2 = axes[1]
    net_mat = np.zeros((len(m1_cutoffs), len(m3_cutoffs)))
    for i, m1_c in enumerate(m1_cutoffs):
        for j, m3_c in enumerate(m3_cutoffs):
            row = res_df[(res_df["m1_cut"] == m1_c) & (res_df["m3_cut"] == m3_c)].iloc[0]
            net_mat[i, j] = row["oos_net"]

    im2 = ax2.imshow(net_mat, cmap='coolwarm', aspect='auto')
    ax2.set_title("EUR/USD Blind OOS Net Alpha (R) [Text = Trades, Net R]", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xticks(range(len(m3_cutoffs)))
    ax2.set_yticks(range(len(m1_cutoffs)))
    ax2.set_xticklabels([f"{v:.4f}" for v in m3_cutoffs], color='#E2E8F0', fontsize=8, rotation=35)
    ax2.set_yticklabels([f"{v:.2f}" for v in m1_cutoffs], color='#E2E8F0', fontsize=9)
    ax2.set_xlabel("M3 Cutoff (p_m3 >= threshold)", color='#A0AEC0', fontsize=10)
    ax2.set_ylabel("M1 Cutoff (P_dir >= threshold)", color='#A0AEC0', fontsize=10)

    for i in range(len(m1_cutoffs)):
        for j in range(len(m3_cutoffs)):
            net_v = net_mat[i, j]
            cnt_v = int(trd_mat[i, j])
            ax2.text(j, i, f"{cnt_v}T\n{net_v:+.1f}R", ha='center', va='center', color='white' if abs(net_v) > 6 else 'black', fontsize=7, fontweight='bold')

    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.ax.tick_params(colors='#A0AEC0')

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "eurusd_threshold_fine_grid.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nSaved threshold grid heatmap: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\eurusd_threshold_fine_grid.png")
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

    # Save summary dataframe
    csv_path = PROJECT_ROOT / "research" / "eurusd_threshold_fine_grid_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"Saved results CSV: {csv_path}")

if __name__ == "__main__":
    run_eurusd_threshold_grid()
