"""
USD/CAD Volatility-Normalized 5-Tier ML Research Experiment (2014-2026)
======================================================================
Investigates:
1. Feature Attribution & Information Ranking on Volatility-Normalized Features across W1, D1, H4, H1, M15.
2. Compares 3 Feature Complexity Tiers:
   - Tier A: 4-Feature Minimalist
   - Tier B: 6-Feature Balanced
   - Tier C: 8-Feature Enhanced
3. Trains 5-Tier Models on Train Set (2014-2021) and evaluates on Blind OOS (2022-2026).
4. Computes SHAP Feature Attributions.
5. Backtests the resulting models under calibrated duration (16-bar hold) and realistic TP (2.5x / 3.0x ATR).
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def run_experiment():
    print("=" * 105)
    print("USD/CAD VOLATILITY-NORMALIZED 5-TIER MACHINE LEARNING RESEARCH LAB")
    print("=" * 105)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_5tier_normalized_12y.parquet"
    print(f"Loading master normalized parquet: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Master Dataset Loaded: {len(df):,d} bars (from {df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # Train / Test Split (Strict Zero Leakage)
    train_mask = df["year"] <= 2021
    test_mask = df["year"] >= 2022

    print(f"Train Bars (2014-2021): {train_mask.sum():,d} | Blind OOS Bars (2022-2026): {test_mask.sum():,d}")

    # Define Feature Sets for Timeframes
    # 1. Feature sets across the 3 complexity tiers for M15:
    feats_m15_4 = ["norm_ret_1b", "norm_ret_3b", "norm_dist_ema20", "rsi_norm"]
    feats_m15_6 = ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "norm_dist_ema50", "rsi_norm"]
    feats_m15_8 = ["norm_ret_1b", "norm_ret_3b", "norm_ret_8b", "norm_dist_ema20", "norm_dist_ema50", "norm_ema_spread_20_50", "rsi_norm", "bb_width_norm"]

    # HTF Features (Normalized)
    feats_h1 = ["h1_norm_ret_1b", "h1_norm_ret_4b", "h1_norm_dist_ema20", "h1_norm_dist_ema50", "h1_rsi_norm", "h1_macd_norm"]
    feats_h4 = ["h4_norm_ret_1b", "h4_norm_ret_4b", "h4_norm_dist_ema20", "h4_norm_dist_ema50", "h4_rsi_norm", "h4_macd_norm"]
    feats_d1 = ["d1_norm_ret_1d", "d1_norm_ret_5d", "d1_norm_dist_ema20", "d1_norm_dist_ema50", "d1_rsi_norm", "d1_macd_norm"]
    feats_w1 = ["w1_norm_ret_1b", "w1_norm_ret_4b", "w1_norm_dist_ema20", "w1_norm_dist_ema50", "w1_rsi_norm"]

    # Target: Forward 4-bar return direction
    y_train = df.loc[train_mask, "target_dir_4b"].values
    y_test = df.loc[test_mask, "target_dir_4b"].values

    # Train Higher Timeframe Anchor Models (H1, H4, D1, W1)
    print("\n--- Training Higher Timeframe Anchor Models (2014-2021 Train) ---")
    htf_models = {}
    for tf_name, tf_feats, target_col in [
        ("D1", feats_d1, "d1_target_dir_1d"),
        ("H4", feats_h4, "h4_target_dir_1b"),
        ("H1", feats_h1, "h1_target_dir_1b")
    ]:
        clf_htf = lgb.LGBMClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
        )
        clf_htf.fit(df.loc[train_mask, tf_feats].values, df.loc[train_mask, target_col].values)
        p_train_h = clf_htf.predict_proba(df.loc[train_mask, tf_feats].values)[:, 1]
        p_test_h = clf_htf.predict_proba(df.loc[test_mask, tf_feats].values)[:, 1]
        auc_tr = roc_auc_score(df.loc[train_mask, target_col].values, p_train_h)
        auc_te = roc_auc_score(df.loc[test_mask, target_col].values, p_test_h)
        htf_models[tf_name] = clf_htf
        df[f"p_{tf_name.lower()}"] = clf_htf.predict_proba(df[tf_feats].values)[:, 1]
        print(f"  {tf_name} Model: Train AUC: {auc_tr:.4f} | Blind OOS AUC: {auc_te:.4f} | Generalization Gap: {auc_tr - auc_te:.4f}")

    # Compute States for 5-Tier Setups
    df["d1_state"] = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    df["h4_state"] = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    df["h1_state"] = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    df["state_3tier"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"]
    df["prev_state_3tier"] = df["state_3tier"].shift(1)

    # 2. Evaluate M15 Feature Complexity Tiers
    print("\n" + "=" * 105)
    print("COMPARATIVE EVALUATION: 4-FEATURE vs. 6-FEATURE vs. 8-FEATURE NORMALIZED MODELS")
    print("=" * 105)

    tier_configs = [
        ("Tier A: 4-Feature Minimalist", feats_m15_4),
        ("Tier B: 6-Feature Balanced", feats_m15_6),
        ("Tier C: 8-Feature Enhanced", feats_m15_8),
    ]

    tier_results = []
    trained_m15_models = {}

    for label, f_cols in tier_configs:
        clf_m15 = lgb.LGBMClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.03, num_leaves=15,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
        )
        clf_m15.fit(df.loc[train_mask, f_cols].values, y_train)
        trained_m15_models[label] = (clf_m15, f_cols)

        p_train = clf_m15.predict_proba(df.loc[train_mask, f_cols].values)[:, 1]
        p_test = clf_m15.predict_proba(df.loc[test_mask, f_cols].values)[:, 1]

        auc_train = roc_auc_score(y_train, p_train)
        auc_test = roc_auc_score(y_test, p_test)
        gen_gap = auc_train - auc_test
        brier = brier_score_loss(y_test, p_test)

        # Store predictions in dataframe for backtest
        col_name = f"p_m15_{len(f_cols)}"
        df[col_name] = clf_m15.predict_proba(df[f_cols].values)[:, 1]

        tier_results.append({
            "Tier": label,
            "Feat_Count": len(f_cols),
            "Train_AUC": round(auc_train, 4),
            "OOS_AUC": round(auc_test, 4),
            "Gen_Gap(Overfit)": round(gen_gap, 4),
            "Brier_Score": round(brier, 4)
        })

    tier_df = pd.DataFrame(tier_results)
    print(tier_df.to_string(index=False))

    # 3. SHAP Analysis on the 6-Feature Model
    print("\n--- Computing SHAP Feature Attributions (6-Feature Balanced Model) ---")
    clf_6, feats_6 = trained_m15_models["Tier B: 6-Feature Balanced"]
    explainer = shap.TreeExplainer(clf_6)
    sample_oos = df.loc[test_mask, feats_6].sample(min(3000, test_mask.sum()), random_state=42)
    shap_vals = explainer.shap_values(sample_oos)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif len(shap_vals.shape) == 3:
        shap_vals = shap_vals[:, :, 1]

    mean_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = pd.DataFrame({
        "Feature": feats_6,
        "Mean_|SHAP|": mean_shap
    }).sort_values("Mean_|SHAP|", ascending=False).reset_index(drop=True)
    print(shap_df.to_string(index=True))

    # 4. Backtesting End-to-End Strategy under Duration-Calibrated Framework
    print("\n" + "=" * 105)
    print("BACKTEST COMPARISON: 4-FEAT vs 6-FEAT vs 8-FEAT (CALIBRATED 16-BAR HOLD, 2.5x TP)")
    print("=" * 105)

    # Simulation engine function
    def simulate_tier(pred_col, m1_gate=0.52, max_bars=16, tp_mult=2.5, sl_mult=1.5):
        N = len(df)
        times = df["time"].values
        opens = df["open"].values
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        atrs = df["atr_15"].values
        hours = df["time"].dt.hour.values
        dows = df["time"].dt.dayofweek.values
        st_3t = df["state_3tier"].values
        p_st_3t = df["prev_state_3tier"].values
        preds = df[pred_col].values

        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit:
                continue

            hr = hours[i]
            dow = dows[i]

            # Session: London & NY active core hours (06:00 to 15:00 UTC)
            if not (6 <= hr <= 15):
                continue

            # Sunday blackout & Friday cutoff
            if dow == 6: continue
            if dow == 4 and hr >= 15: continue

            c_st = st_3t[i]
            p_st = p_st_3t[i]

            sig = None
            setup_name = None

            # Asymmetric Elite 3 Setups (Pruning toxic BULL_BULL_BEAR)
            if p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL":
                sig = "BUY"; setup_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR":
                sig = "SELL"; setup_name = "BEAR_BEAR_BEAR"
            elif p_st == "BEAR_BEAR_BEAR" and c_st == "BEAR_BEAR_BULL":
                sig = "SELL"; setup_name = "BEAR_BEAR_BULL"

            if sig is None:
                continue

            # M1 Gating
            p_m = preds[i]
            if sig == "BUY" and p_m < m1_gate:
                continue
            if sig == "SELL" and p_m > (1.0 - m1_gate):
                continue

            entry_p = opens[i + 1]
            cur_atr = atrs[i] if atrs[i] > 0.0005 else 0.0010
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr

            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

            exit_p = None
            exit_idx = None

            for k in range(i + 1, min(i + 1 + max_bars, N)):
                if dows[k] == 4 and hours[k] >= 19:
                    exit_p = closes[k]; exit_idx = k; break
                if sig == "BUY":
                    if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
                else:
                    if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break

            if exit_p is None:
                exit_idx = min(i + max_bars, N - 1)
                exit_p = closes[exit_idx]

            pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
            risk_pips = sl_dist * 10000.0
            pnl_r = pnl_pips / (risk_pips + 1e-9)

            entry_dt = times[i + 1]
            is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))

            trades.append({
                "entry_time": entry_dt,
                "sig": sig,
                "setup": setup_name,
                "pnl_r": pnl_r,
                "is_oos": is_oos
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0:
            return None

        w12 = tdf[tdf["pnl_r"] > 0]["pnl_r"].sum()
        l12 = abs(tdf[tdf["pnl_r"] <= 0]["pnl_r"].sum())
        wr12 = (tdf["pnl_r"] > 0).mean() * 100.0
        pf12 = w12 / l12 if l12 > 0 else 99.0
        net12 = tdf["pnl_r"].sum()
        cum = tdf["pnl_r"].cumsum()
        max_dd = (cum.cummax() - cum).max()

        oos = tdf[tdf["is_oos"]]
        wo = oos[oos["pnl_r"] > 0]["pnl_r"].sum()
        lo = abs(oos[oos["pnl_r"] <= 0]["pnl_r"].sum())
        wro = (oos["pnl_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
        pfo = wo / lo if lo > 0 else 99.0
        net_o = oos["pnl_r"].sum()

        return {
            "12y_trd": len(tdf), "12y_net": net12, "12y_pf": pf12, "12y_wr": wr12, "max_dd": max_dd,
            "oos_trd": len(oos), "oos_net": net_o, "oos_pf": pfo, "oos_wr": wro
        }

    # Run simulations
    sim_configs = [
        ("No M1 Gating (Baseline MTF)", "p_m15_6", 0.0),
        ("Tier A: 4-Feat Model (P >= 0.52)", "p_m15_4", 0.52),
        ("Tier B: 6-Feat Model (P >= 0.52)", "p_m15_6", 0.52),
        ("Tier C: 8-Feat Model (P >= 0.52)", "p_m15_8", 0.52),
        ("Tier B: 6-Feat Model (High Conviction P >= 0.55)", "p_m15_6", 0.55),
    ]

    print(f"{'Strategy Architecture':<48} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'Max DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 128)

    sim_results = []
    for label, col, gate in sim_configs:
        r = simulate_tier(col, m1_gate=gate, max_bars=16, tp_mult=2.5, sl_mult=1.5)
        sim_results.append((label, r))
        print(f"{label:<48} | {r['12y_trd']:<8d} | {r['12y_net']:<+10.1f} | {r['12y_pf']:<6.2f} | {r['12y_wr']:<5.1f}% | {r['max_dd']:<7.1f} | {r['oos_trd']:<8d} | {r['oos_net']:<+10.1f} | {r['oos_pf']:<6.2f} | {r['oos_wr']:.1f}%")

    # 5. Visual Artifact Chart
    print("\nGenerating visual artifact chart...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: OOS Net Alpha
    ax1 = axes[0, 0]
    labels_clean = ["No M1", "4-Feat (0.52)", "6-Feat (0.52)", "8-Feat (0.52)", "6-Feat (0.55)"]
    oos_nets = [r["oos_net"] for _, r in sim_results]
    colors = ['#FF5252', '#00E5FF', '#00E676', '#7C4DFF', '#FFD700']
    bars = ax1.bar(labels_clean, oos_nets, color=colors, alpha=0.85, edgecolor='#2D3748')
    ax1.set_title("USD/CAD Blind Out-Of-Sample Net Profit (2022-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax1.set_ylabel("Net Alpha (R)", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2., h + (1 if h>=0 else -3), f"{h:+.1f}R", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    # Panel 2: OOS Win Rate
    ax2 = axes[0, 1]
    oos_wrs = [r["oos_wr"] for _, r in sim_results]
    bars2 = ax2.bar(labels_clean, oos_wrs, color=colors, alpha=0.85, edgecolor='#2D3748')
    ax2.axhline(33.3, color='#A0AEC0', linestyle=':', label='Breakeven at 2:1 RR (33.3%)')
    ax2.set_title("Blind Out-Of-Sample Win Rate (%)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax2.set_ylabel("Win Rate (%)", color='#A0AEC0', fontsize=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2., h + 0.8, f"{h:.1f}%", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    # Panel 3: 12-Year Max Drawdown (R)
    ax3 = axes[1, 0]
    dds = [r["max_dd"] for _, r in sim_results]
    bars3 = ax3.bar(labels_clean, dds, color=colors, alpha=0.85, edgecolor='#2D3748')
    ax3.set_title("12-Year Maximum Drawdown (R) [Lower is Safer]", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax3.set_ylabel("Max Drawdown (R)", color='#A0AEC0', fontsize=10)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in bars3:
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width()/2., h + 0.5, f"{h:.1f}R", ha='center', color='#FFFFFF', fontsize=9, fontweight='bold')

    # Panel 4: SHAP Ranking (6-Feature Model)
    ax4 = axes[1, 1]
    y_pos = np.arange(len(shap_df))
    shap_sorted = shap_df.sort_values("Mean_|SHAP|", ascending=True)
    ax4.barh(y_pos, shap_sorted["Mean_|SHAP|"], color='#00E676', alpha=0.85, edgecolor='#2E7D32')
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(shap_sorted["Feature"], color='#E2E8F0', fontsize=9)
    ax4.set_title("Top Volatility-Normalized Features (SHAP Values)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax4.set_xlabel("Mean Absolute SHAP Value", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_normalized_ml_research.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nResearch Chart saved to {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_normalized_ml_research.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    run_experiment()
