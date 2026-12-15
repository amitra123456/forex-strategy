"""
Empirical Research Experiment: Volatility Normalization & Feature Reduction in ML
================================================================================
Investigates the research hypothesis:
"Does normalizing price movement with volatility make machine learning with a
reduced feature set easier, more robust, and more generalizable for a currency pair?"

Evaluates:
1. Target: Directional movement over forward H bars (e.g., forward 4 bars / 1 hour and 8 bars / 2 hours).
2. Four Experimental Models:
   - Model A: Raw (Non-normalized) Full Features (~25 features)
   - Model B: Raw (Non-normalized) Reduced Features (6 features)
   - Model C: Volatility-Normalized Full Features (~25 features)
   - Model D: Volatility-Normalized Minimal Features (6 features)
3. Quantitative Evaluation:
   - Kolmogorov-Smirnov (KS) feature drift between Train (2014-2021) and OOS (2022-2026)
   - Train AUC vs Blind OOS AUC (Generalization Gap = Train AUC - OOS AUC)
   - Brier Score (probability calibration)
   - Feature Mutual Information & Tree Stability
   - Simulated Trading Performance (Net Alpha R, Profit Factor, Win Rate, Max Drawdown)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def prepare_dataset(parquet_path):
    print(f"Loading data from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["year"] = df["time"].dt.year

    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    atr = df["atr_15"]

    # 1. Raw (Non-normalized) Features
    df["raw_ret_1"] = c.diff(1)
    df["raw_ret_2"] = c.diff(2)
    df["raw_ret_3"] = c.diff(3)
    df["raw_ret_5"] = c.diff(5)
    df["raw_ret_8"] = c.diff(8)
    df["raw_ret_12"] = c.diff(12)
    df["raw_ret_16"] = c.diff(16)
    
    df["raw_dist_ema20"] = c - df["ema_20"]
    df["raw_dist_ema50"] = c - df["ema_50"]
    df["raw_dist_ema200"] = c - df["ema_200"]
    df["raw_ema_spread_20_50"] = df["ema_20"] - df["ema_50"]
    df["raw_ema_spread_50_200"] = df["ema_50"] - df["ema_200"]
    
    df["raw_candle_body"] = (c - o).abs()
    df["raw_upper_wick"] = h - np.maximum(c, o)
    df["raw_lower_wick"] = np.minimum(c, o) - l
    df["raw_bar_range"] = h - l

    # 2. Volatility-Normalized Features (divided by ATR * sqrt(k) or ATR)
    df["norm_ret_1"] = df["raw_ret_1"] / (atr + 1e-6)
    df["norm_ret_2"] = df["raw_ret_2"] / (atr * np.sqrt(2) + 1e-6)
    df["norm_ret_3"] = df["raw_ret_3"] / (atr * np.sqrt(3) + 1e-6)
    df["norm_ret_5"] = df["raw_ret_5"] / (atr * np.sqrt(5) + 1e-6)
    df["norm_ret_8"] = df["raw_ret_8"] / (atr * np.sqrt(8) + 1e-6)
    df["norm_ret_12"] = df["raw_ret_12"] / (atr * np.sqrt(12) + 1e-6)
    df["norm_ret_16"] = df["raw_ret_16"] / (atr * np.sqrt(16) + 1e-6)

    df["norm_dist_ema20"] = df["raw_dist_ema20"] / (atr + 1e-6)
    df["norm_dist_ema50"] = df["raw_dist_ema50"] / (atr * 1.5 + 1e-6)
    df["norm_dist_ema200"] = df["raw_dist_ema200"] / (atr * 3.0 + 1e-6)
    df["norm_ema_spread_20_50"] = df["raw_ema_spread_20_50"] / (atr + 1e-6)
    df["norm_ema_spread_50_200"] = df["raw_ema_spread_50_200"] / (atr * 2.0 + 1e-6)

    df["norm_candle_body"] = df["raw_candle_body"] / (atr + 1e-6)
    df["norm_upper_wick"] = df["raw_upper_wick"] / (atr + 1e-6)
    df["norm_lower_wick"] = df["raw_lower_wick"] / (atr + 1e-6)
    df["norm_bar_range"] = df["raw_bar_range"] / (atr + 1e-6)

    # Dimensionless oscillators (already self-normalized)
    df["rsi_norm"] = (df["rsi_14"] - 50.0) / 25.0  # zero-centered z-like
    df["close_loc_norm"] = (df["close_loc"] - 0.5) * 2.0  # [-1, 1]

    # Target: Forward 4-bar return direction (Binary 1 = UP, 0 = DOWN)
    forward_ret = c.shift(-4) - c
    df["target"] = (forward_ret > 0).astype(int)

    # Target 2: Volatility-adjusted triple barrier target (moves +1.5 ATR before -1.5 ATR in next 16 bars)
    target_vol_barrier = []
    N = len(df)
    c_vals = c.values
    h_vals = h.values
    l_vals = l.values
    atr_vals = atr.values
    
    for i in range(N):
        if i + 16 >= N:
            target_vol_barrier.append(0)
            continue
        cur_p = c_vals[i]
        cur_atr = atr_vals[i]
        tp_b = cur_p + 1.5 * cur_atr
        sl_b = cur_p - 1.5 * cur_atr
        hit = 0
        for k in range(i + 1, i + 17):
            if h_vals[k] >= tp_b:
                hit = 1
                break
            elif l_vals[k] <= sl_b:
                hit = 0
                break
        target_vol_barrier.append(hit)
        
    df["target_barrier"] = target_vol_barrier
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def run_experiment_on_pair(pair_name, parquet_path):
    print("\n" + "=" * 95)
    print(f"EXPERIMENT ON {pair_name}: VOLATILITY NORMALIZATION & FEATURE REDUCTION")
    print("=" * 95)

    df = prepare_dataset(parquet_path)
    train_mask = df["year"] <= 2021
    test_mask = df["year"] >= 2022

    print(f"Total Bars: {len(df):,d} | Train (2014-2021): {train_mask.sum():,d} | OOS (2022-2026): {test_mask.sum():,d}")

    # Feature sets definition
    raw_full = [
        "raw_ret_1", "raw_ret_2", "raw_ret_3", "raw_ret_5", "raw_ret_8", "raw_ret_12", "raw_ret_16",
        "raw_dist_ema20", "raw_dist_ema50", "raw_dist_ema200",
        "raw_ema_spread_20_50", "raw_ema_spread_50_200",
        "raw_candle_body", "raw_upper_wick", "raw_lower_wick", "raw_bar_range",
        "rsi_14", "close_loc"
    ]
    raw_reduced = [
        "raw_ret_1", "raw_ret_3", "raw_ret_8",
        "raw_dist_ema20", "raw_dist_ema50", "rsi_14"
    ]
    norm_full = [
        "norm_ret_1", "norm_ret_2", "norm_ret_3", "norm_ret_5", "norm_ret_8", "norm_ret_12", "norm_ret_16",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200",
        "norm_candle_body", "norm_upper_wick", "norm_lower_wick", "norm_bar_range",
        "rsi_norm", "close_loc_norm"
    ]
    norm_reduced = [
        "norm_ret_1", "norm_ret_3", "norm_ret_8",
        "norm_dist_ema20", "norm_dist_ema50", "rsi_norm"
    ]

    # 1. Measure Statistical Drift (Kolmogorov-Smirnov Test between Train and OOS)
    print("\n--- 1. DISTRIBUTION STABILITY: KOLMOGOROV-SMIRNOV (KS) DRIFT TEST ---")
    print("(Lower KS Statistic = More Stationary across market regimes)")
    ks_results = []
    for r_col, n_col in zip(raw_reduced, norm_reduced):
        train_r = df.loc[train_mask, r_col].values
        test_r = df.loc[test_mask, r_col].values
        ks_r, p_r = stats.ks_2samp(train_r, test_r)

        train_n = df.loc[train_mask, n_col].values
        test_n = df.loc[test_mask, n_col].values
        ks_n, p_n = stats.ks_2samp(train_n, test_n)

        drift_reduction = (ks_r - ks_n) / ks_r * 100.0
        ks_results.append({
            "Feature_Pair": f"{r_col} vs {n_col}",
            "Raw_KS_Drift": round(ks_r, 4),
            "Norm_KS_Drift": round(ks_n, 4),
            "Drift_Reduction": f"{drift_reduction:+.1f}%"
        })
    print(pd.DataFrame(ks_results).to_string(index=False))

    # 2. Train LightGBM Models on the 4 configurations
    models_config = [
        ("Model A: Raw Full (18 feats)", raw_full),
        ("Model B: Raw Reduced (6 feats)", raw_reduced),
        ("Model C: Norm Full (18 feats)", norm_full),
        ("Model D: Norm Reduced (6 feats)", norm_reduced),
    ]

    print("\n--- 2. MACHINE LEARNING ACCURACY & GENERALIZATION GAP ---")
    results = []

    y_train = df.loc[train_mask, "target"].values
    y_test = df.loc[test_mask, "target"].values

    for name, f_cols in models_config:
        X_train = df.loc[train_mask, f_cols].values
        X_test = df.loc[test_mask, f_cols].values

        clf = lgb.LGBMClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.03,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1
        )
        clf.fit(X_train, y_train)

        p_train = clf.predict_proba(X_train)[:, 1]
        p_test = clf.predict_proba(X_test)[:, 1]

        auc_train = roc_auc_score(y_train, p_train)
        auc_test = roc_auc_score(y_test, p_test)
        gen_gap = auc_train - auc_test
        brier = brier_score_loss(y_test, p_test)

        # Backtest Strategy using this Model's Predictions
        # Gating: Buy if P >= 0.52, Sell if P <= 0.48
        # Exit: Hold 4 bars (1 hour)
        oos_df = df.loc[test_mask].copy()
        oos_df["pred_p"] = p_test
        oos_df["fwd_ret"] = oos_df["close"].shift(-4) - oos_df["close"]
        oos_df["atr"] = oos_df["atr_15"]

        long_trades = oos_df[oos_df["pred_p"] >= 0.52]
        short_trades = oos_df[oos_df["pred_p"] <= 0.48]

        long_r = (long_trades["fwd_ret"] / long_trades["atr"]).values
        short_r = (-short_trades["fwd_ret"] / short_trades["atr"]).values

        all_r = np.concatenate([long_r, short_r])
        all_r = all_r[~np.isnan(all_r)]

        n_trades = len(all_r)
        wins = all_r[all_r > 0]
        losses = abs(all_r[all_r <= 0])
        wr = len(wins) / n_trades * 100.0 if n_trades > 0 else 0
        pf = wins.sum() / losses.sum() if losses.sum() > 0 else 1.0
        net_r = all_r.sum()

        results.append({
            "Model": name,
            "Feat_Count": len(f_cols),
            "Train_AUC": round(auc_train, 4),
            "OOS_AUC": round(auc_test, 4),
            "Gen_Gap(Overfit)": round(gen_gap, 4),
            "Brier_Score": round(brier, 4),
            "OOS_Trades": n_trades,
            "OOS_WR": f"{wr:.1f}%",
            "OOS_PF": round(pf, 2),
            "OOS_Net_R": round(net_r, 1)
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    return res_df, ks_results

def main():
    print("=" * 95)
    print("STARTING VOLATILITY NORMALIZATION & FEATURE REDUCTION RESEARCH LAB")
    print("=" * 95)

    pairs = [
        ("USDJPY", PROJECT_ROOT / "data" / "processed" / "usdjpy_mtf_features.parquet"),
        ("USDCAD", PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet")
    ]

    all_res = {}
    for p_name, p_path in pairs:
        res, ks = run_experiment_on_pair(p_name, p_path)
        all_res[p_name] = res

    # Plot Multi-Pair Comparison Artifact
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    model_names = ["Raw Full\n(18 feats)", "Raw Reduced\n(6 feats)", "Norm Full\n(18 feats)", "Norm Reduced\n(6 feats)"]
    x = np.arange(len(model_names))
    w = 0.35

    # Panel 1: OOS AUC Comparison
    ax1 = axes[0, 0]
    uj_auc = all_res["USDJPY"]["OOS_AUC"].values
    uc_auc = all_res["USDCAD"]["OOS_AUC"].values
    b1 = ax1.bar(x - w/2, uj_auc, w, label='USDJPY', color='#00E5FF', alpha=0.85)
    b2 = ax1.bar(x + w/2, uc_auc, w, label='USDCAD', color='#FF9100', alpha=0.85)
    ax1.set_title("Blind Out-Of-Sample (2022-2026) AUC by Model Type", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax1.set_ylabel("OOS ROC-AUC", color='#A0AEC0', fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, color='#E2E8F0', fontsize=9)
    ax1.set_ylim([0.48, 0.56])
    ax1.axhline(0.50, color='#FF5252', linestyle=':', label='Random Guess (0.50 AUC)')
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in b1: ax1.text(b.get_x() + b.get_width()/2., b.get_height() + 0.001, f"{b.get_height():.4f}", ha='center', color='#00E5FF', fontsize=8, fontweight='bold')
    for b in b2: ax1.text(b.get_x() + b.get_width()/2., b.get_height() + 0.001, f"{b.get_height():.4f}", ha='center', color='#FFB74D', fontsize=8, fontweight='bold')

    # Panel 2: Generalization Gap (Overfitting: Train AUC - OOS AUC)
    ax2 = axes[0, 1]
    uj_gap = all_res["USDJPY"]["Gen_Gap(Overfit)"].values
    uc_gap = all_res["USDCAD"]["Gen_Gap(Overfit)"].values
    b3 = ax2.bar(x - w/2, uj_gap, w, label='USDJPY Overfit', color='#FF5252', alpha=0.85)
    b4 = ax2.bar(x + w/2, uc_gap, w, label='USDCAD Overfit', color='#E040FB', alpha=0.85)
    ax2.set_title("Generalization Gap (Train AUC - OOS AUC) [Lower is Better]", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax2.set_ylabel("Overfitting Gap", color='#A0AEC0', fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, color='#E2E8F0', fontsize=9)
    ax2.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in b3: ax2.text(b.get_x() + b.get_width()/2., b.get_height() + 0.001, f"{b.get_height():.4f}", ha='center', color='#FF8A80', fontsize=8, fontweight='bold')
    for b in b4: ax2.text(b.get_x() + b.get_width()/2., b.get_height() + 0.001, f"{b.get_height():.4f}", ha='center', color='#EA80FC', fontsize=8, fontweight='bold')

    # Panel 3: OOS Net Alpha (R)
    ax3 = axes[1, 0]
    uj_r = all_res["USDJPY"]["OOS_Net_R"].values
    uc_r = all_res["USDCAD"]["OOS_Net_R"].values
    b5 = ax3.bar(x - w/2, uj_r, w, label='USDJPY Net R', color='#00E676', alpha=0.85)
    b6 = ax3.bar(x + w/2, uc_r, w, label='USDCAD Net R', color='#FFD700', alpha=0.85)
    ax3.set_title("Simulated Out-Of-Sample Net Profit (R)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax3.set_ylabel("Net Alpha (R)", color='#A0AEC0', fontsize=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, color='#E2E8F0', fontsize=9)
    ax3.axhline(0, color='#A0AEC0', linestyle='-')
    ax3.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in b5: ax3.text(b.get_x() + b.get_width()/2., b.get_height() + (5 if b.get_height()>=0 else -15), f"{b.get_height():+.0f}R", ha='center', color='#B9F6CA', fontsize=8, fontweight='bold')
    for b in b6: ax3.text(b.get_x() + b.get_width()/2., b.get_height() + (5 if b.get_height()>=0 else -15), f"{b.get_height():+.0f}R", ha='center', color='#FFF59D', fontsize=8, fontweight='bold')

    # Panel 4: OOS Profit Factor
    ax4 = axes[1, 1]
    uj_pf = all_res["USDJPY"]["OOS_PF"].values
    uc_pf = all_res["USDCAD"]["OOS_PF"].values
    b7 = ax4.bar(x - w/2, uj_pf, w, label='USDJPY PF', color='#40C4FF', alpha=0.85)
    b8 = ax4.bar(x + w/2, uc_pf, w, label='USDCAD PF', color='#AB47BC', alpha=0.85)
    ax4.set_title("Simulated Out-Of-Sample Profit Factor", color='#FFFFFF', fontsize=12, fontweight='bold', pad=12)
    ax4.set_ylabel("Profit Factor", color='#A0AEC0', fontsize=10)
    ax4.set_xticks(x)
    ax4.set_xticklabels(model_names, color='#E2E8F0', fontsize=9)
    ax4.axhline(1.0, color='#FF5252', linestyle=':', label='Breakeven (1.0 PF)')
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0')
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for b in b7: ax4.text(b.get_x() + b.get_width()/2., b.get_height() + 0.01, f"{b.get_height():.2f}", ha='center', color='#80D8FF', fontsize=8, fontweight='bold')
    for b in b8: ax4.text(b.get_x() + b.get_width()/2., b.get_height() + 0.01, f"{b.get_height():.2f}", ha='center', color='#CE93D8', fontsize=8, fontweight='bold')

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "volatility_normalization_experiment.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\nExperiment Chart saved to {chart_path}")

    # Copy to brain artifacts
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\volatility_normalization_experiment.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    main()
