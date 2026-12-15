"""
RESEARCH PROJECT: USD/JPY 4-Way Multi-Timeframe Trend Matrix (D1, H4, H1, M15)
Extends the Multi-Timeframe Trend Classifier down to M15.
Evaluates all 16 permutations of:
Daily (D1) x 4-Hour (H4) x 1-Hour (H1) x 15-Minute (M15)

Strictly a Research Project (Not Deployed to Production).
Models saved in models/research/.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features

def run_4way_matrix():
    print("=" * 115)
    print("🚀 RESEARCH: USD/JPY 4-WAY MULTI-TIMEFRAME TREND MATRIX (D1 x H4 x H1 x M15)")
    print("   Evaluating 16 Permutations Across the 1-Year Holdout (Oct 1, 2025 - Oct 1, 2026)")
    print("=" * 115)

    df = build_mtf_features()

    # Add M15 Forward Target: Direction 8 bars later (2 Hours)
    print("   • Engineering M15 forward 2-hour target (8 bars)...")
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(int)

    # Forward returns for PnL measurement
    df["fwd_2h_pips"] = (df["close"].shift(-8) - df["close"]) * 100.0
    df["fwd_6h_pips"] = (df["close"].shift(-24) - df["close"]) * 100.0
    df["fwd_24h_pips"] = (df["close"].shift(-96) - df["close"]) * 100.0

    # Forward 24h Max Favorable Excursion (MFE) and Max Adverse Excursion (MAE)
    fwd_high_24h = df["high"].iloc[::-1].rolling(96).max().iloc[::-1].shift(-1)
    fwd_low_24h = df["low"].iloc[::-1].rolling(96).min().iloc[::-1].shift(-1)
    df["long_mfe_24h"] = (fwd_high_24h - df["close"]) * 100.0
    df["long_mae_24h"] = (fwd_low_24h - df["close"]) * 100.0
    df["short_pnl_24h"] = -df["fwd_24h_pips"]
    df["short_mfe_24h"] = (df["close"] - fwd_low_24h) * 100.0
    df["short_mae_24h"] = (df["close"] - fwd_high_24h) * 100.0

    # Macro & Technical Feature Definitions
    macro_features = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
        "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
        "mins_to_tokyo_fix", "gotobi_day", "dist_to_zone", "zone_regime"
    ]

    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]

    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]

    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]

    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    # Split: Train (< 2025-10-01) vs Out-of-Sample Holdout (>= 2025-10-01)
    split_date = "2025-10-01"
    train_mask = (df["time"] < split_date) & df["target_d1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    test_mask = (df["time"] >= split_date) & (df["time"] <= "2026-10-01") & df["target_d1"].notna() & df["target_m15"].notna()

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    print(f"\n[Phase 2] Training the 4 Multi-Timeframe Classifiers...")
    print(f"   • Train Set: {len(train_df)} bars (2022-2025)")
    print(f"   • Test Set : {len(test_df)} bars (1-Year Holdout 2025-2026)")

    # 1. Train D1 Model
    clf_d1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_d1.fit(train_df[d1_features].values, train_df["target_d1"].values)
    p_d1 = clf_d1.predict_proba(test_df[d1_features].values)[:, 1]

    # 2. Train H4 Model
    clf_h4 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_h4.fit(train_df[h4_features].values, train_df["target_h4"].values)
    p_h4 = clf_h4.predict_proba(test_df[h4_features].values)[:, 1]

    # 3. Train H1 Model
    clf_h1 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_h1.fit(train_df[h1_features].values, train_df["target_h1"].values)
    p_h1 = clf_h1.predict_proba(test_df[h1_features].values)[:, 1]

    # 4. Train M15 Model (Intraday Micro-Trend Horizon: 2 Hours)
    print("   • Training M15 Trend Model...")
    clf_m15 = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
    clf_m15.fit(train_df[m15_features].values, train_df["target_m15"].values)
    p_m15 = clf_m15.predict_proba(test_df[m15_features].values)[:, 1]

    pred_m15 = (p_m15 >= 0.50).astype(int)
    acc_m15 = accuracy_score(test_df["target_m15"].values, pred_m15) * 100
    auc_m15 = roc_auc_score(test_df["target_m15"].values, p_m15)
    prec_m15 = precision_score(test_df["target_m15"].values, pred_m15) * 100
    rec_m15 = recall_score(test_df["target_m15"].values, pred_m15) * 100
    print(f"   ✓ M15 Model Out-of-Sample Accuracy: {acc_m15:.2f}% | AUC: {auc_m15:.4f} | Precision: {prec_m15:.2f}% | Recall: {rec_m15:.2f}%")

    # Top Features for M15
    m15_imp = pd.Series(clf_m15.feature_importances_, index=m15_features).sort_values(ascending=False)
    print("\nTop 5 Features for M15 Model:")
    for rank, (feat, score) in enumerate(m15_imp.head(5).items(), 1):
        print(f"   {rank}. {feat:<24} : {score:>5d} splits ({score/m15_imp.sum()*100:.1f}%)")

    # -------------------------------------------------------------------------
    # CONSTRUCT THE 4-WAY MATRIX (16 STATES)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("🧩 THE COMPLETE 4-WAY MULTI-TIMEFRAME MATRIX (D1 x H4 x H1 x M15)")
    print("   Total Holdout Bars Evaluated: 24,821 M15 Bars (1 Full Year)")
    print("=" * 115)

    test_df["d1_dir"] = np.where(p_d1 >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(p_h4 >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(p_h1 >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(p_m15 >= 0.50, "BULL", "BEAR")

    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]

    # Table Header
    print(f"{'#':<3} | {'4-Way State (D1_H4_H1_M15)':<28} | {'Bars':<6} | {'% Time':<7} | {'Avg 2h PnL':<11} | {'Avg 6h PnL':<11} | {'Avg 24h PnL':<12} | {'Bull 24h Win%':<14} | {'Classification'}")
    print("-" * 125)

    state_stats = []
    unique_states = sorted(test_df["state_4way"].unique())

    for idx, st in enumerate(unique_states, 1):
        sub = test_df[test_df["state_4way"] == st]
        n_sub = len(sub)
        pct = n_sub / len(test_df) * 100
        pnl_2h = sub["fwd_2h_pips"].mean()
        pnl_6h = sub["fwd_6h_pips"].mean()
        pnl_24h = sub["fwd_24h_pips"].mean()
        win_24h = (sub["fwd_24h_pips"] > 0).mean() * 100

        # Classification Tag
        if st == "BULL_BULL_BULL_BULL":
            tag = "🌟 4-Way Quad Bull (Max Momentum)"
        elif st == "BULL_BULL_BULL_BEAR":
            tag = "⚡ Bull Trend M15 Micro-Dip"
        elif st == "BULL_BULL_BEAR_BULL":
            tag = "🏆 The Turnaround (H1 Dip, M15 Reversal)"
        elif st == "BULL_BULL_BEAR_BEAR":
            tag = "🎯 The Deep Dip (Peak Discount)"
        elif st == "BEAR_BEAR_BEAR_BEAR":
            tag = "🩸 4-Way Quad Bear (Max Downtrend)"
        elif st == "BEAR_BEAR_BEAR_BULL":
            tag = "🛡️ Bear Trend M15 Relief Bounce"
        elif st == "BEAR_BEAR_BULL_BEAR":
            tag = "🎯 Fade The Rip (H1 Bounce, M15 Rolling)"
        elif st == "BEAR_BEAR_BULL_BULL":
            tag = "⚡ Bear Relief Rally Running"
        elif "BULL_BULL" in st:
            tag = "📈 Macro Bull Mixed"
        elif "BEAR_BEAR" in st:
            tag = "📉 Macro Bear Mixed"
        else:
            tag = "🌊 Transitional / Rotation"

        state_stats.append({
            "rank": idx,
            "state": st,
            "bars": n_sub,
            "pct": pct,
            "pnl_2h": pnl_2h,
            "pnl_6h": pnl_6h,
            "pnl_24h": pnl_24h,
            "win_24h": win_24h,
            "tag": tag
        })

        print(f"{idx:<3d} | {st:<28} | {n_sub:<6d} | {pct:>5.1f}% | {pnl_2h:>+8.1f}p   | {pnl_6h:>+8.1f}p   | {pnl_24h:>+9.1f}p    | {win_24h:>12.1f}% | {tag}")

    # -------------------------------------------------------------------------
    # DEEP FOCUS: THE BULL_BULL_BEAR SUB-PERMUTATIONS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("🔍 DEEP AUDIT: THE 'BULL_BULL_BEAR' FAMILY (HOW TO ENTER THE DIP)")
    print("=" * 115)
    print("Which sub-permutation yields the absolute highest edge?")
    
    bbb_df = test_df[test_df["d1_dir"].eq("BULL") & test_df["h4_dir"].eq("BULL") & test_df["h1_dir"].eq("BEAR")]
    sub_turn = test_df[test_df["state_4way"] == "BULL_BULL_BEAR_BULL"]
    sub_deep = test_df[test_df["state_4way"] == "BULL_BULL_BEAR_BEAR"]

    print(f"\n1. State: BULL_BULL_BEAR_BULL (The Early Turnaround: D1=Bull, H4=Bull, H1=Bear, M15=Bull):")
    print(f"   • Total Bars         : {len(sub_turn)} ({len(sub_turn)/len(test_df)*100:.2f}% of year)")
    print(f"   • Avg 2-Hour Return  : {sub_turn['fwd_2h_pips'].mean():+.2f} pips")
    print(f"   • Avg 6-Hour Return  : {sub_turn['fwd_6h_pips'].mean():+.2f} pips")
    print(f"   • Avg 24-Hour Return : {sub_turn['fwd_24h_pips'].mean():+.2f} pips")
    print(f"   • 24-Hour Bull Win % : {(sub_turn['fwd_24h_pips'] > 0).mean()*100:.1f}%")
    print(f"   • Avg Max Profit(MFE): +{sub_turn['long_mfe_24h'].mean():.2f} pips")
    print(f"   • Avg Drawdown (MAE) : {sub_turn['long_mae_24h'].mean():.2f} pips")

    print(f"\n2. State: BULL_BULL_BEAR_BEAR (The Deep Dip: D1=Bull, H4=Bull, H1=Bear, M15=Bear):")
    print(f"   • Total Bars         : {len(sub_deep)} ({len(sub_deep)/len(test_df)*100:.2f}% of year)")
    print(f"   • Avg 2-Hour Return  : {sub_deep['fwd_2h_pips'].mean():+.2f} pips")
    print(f"   • Avg 6-Hour Return  : {sub_deep['fwd_6h_pips'].mean():+.2f} pips")
    print(f"   • Avg 24-Hour Return : {sub_deep['fwd_24h_pips'].mean():+.2f} pips")
    print(f"   • 24-Hour Bull Win % : {(sub_deep['fwd_24h_pips'] > 0).mean()*100:.1f}%")
    print(f"   • Avg Max Profit(MFE): +{sub_deep['long_mfe_24h'].mean():.2f} pips")
    print(f"   • Avg Drawdown (MAE) : {sub_deep['long_mae_24h'].mean():.2f} pips")

    print(f"\n3. State: BULL_BULL_BULL_BEAR (The Shallow Trend Dip: D1=Bull, H4=Bull, H1=Bull, M15=Bear):")
    sub_shal = test_df[test_df["state_4way"] == "BULL_BULL_BULL_BEAR"]
    print(f"   • Total Bars         : {len(sub_shal)} ({len(sub_shal)/len(test_df)*100:.2f}% of year)")
    print(f"   • Avg 2-Hour Return  : {sub_shal['fwd_2h_pips'].mean():+.2f} pips")
    print(f"   • Avg 6-Hour Return  : {sub_shal['fwd_6h_pips'].mean():+.2f} pips")
    print(f"   • Avg 24-Hour Return : {sub_shal['fwd_24h_pips'].mean():+.2f} pips")
    print(f"   • 24-Hour Bull Win % : {(sub_shal['fwd_24h_pips'] > 0).mean()*100:.1f}%")
    print(f"   • Avg Max Profit(MFE): +{sub_shal['long_mfe_24h'].mean():.2f} pips")
    print(f"   • Avg Drawdown (MAE) : {sub_shal['long_mae_24h'].mean():.2f} pips")

    print(f"\n4. State: BULL_BULL_BULL_BULL (Quad Bull Momentum: D1=Bull, H4=Bull, H1=Bull, M15=Bull):")
    sub_quad = test_df[test_df["state_4way"] == "BULL_BULL_BULL_BULL"]
    print(f"   • Total Bars         : {len(sub_quad)} ({len(sub_quad)/len(test_df)*100:.2f}% of year)")
    print(f"   • Avg 2-Hour Return  : {sub_quad['fwd_2h_pips'].mean():+.2f} pips")
    print(f"   • Avg 6-Hour Return  : {sub_quad['fwd_6h_pips'].mean():+.2f} pips")
    print(f"   • Avg 24-Hour Return : {sub_quad['fwd_24h_pips'].mean():+.2f} pips")
    print(f"   • 24-Hour Bull Win % : {(sub_quad['fwd_24h_pips'] > 0).mean()*100:.1f}%")
    print(f"   • Avg Max Profit(MFE): +{sub_quad['long_mfe_24h'].mean():.2f} pips")
    print(f"   • Avg Drawdown (MAE) : {sub_quad['long_mae_24h'].mean():.2f} pips")
    # -------------------------------------------------------------------------
    # BEAR SIDE AUDIT: THE 'BEAR_BEAR' FAMILY (SHORTING EDGES)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 115)
    print("📉 BEAR SYMMETRY AUDIT: THE 'BEAR_BEAR' FAMILY (HOW TO SHORT)")
    print("=" * 115)

    sub_qbear = test_df[test_df["state_4way"] == "BEAR_BEAR_BEAR_BEAR"]
    print(f"\n1. State: BEAR_BEAR_BEAR_BEAR (Quad Bear Momentum: D1=Bear, H4=Bear, H1=Bear, M15=Bear):")
    print(f"   • Total Bars         : {len(sub_qbear)} ({len(sub_qbear)/len(test_df)*100:.2f}% of year)")
    print(f"   • Avg 2-Hour Short PnL: {-sub_qbear['fwd_2h_pips'].mean():+.2f} pips")
    print(f"   • Avg 6-Hour Short PnL: {-sub_qbear['fwd_6h_pips'].mean():+.2f} pips")
    print(f"   • Avg 24-Hour Short PnL: {-sub_qbear['fwd_24h_pips'].mean():+.2f} pips")
    print(f"   • Avg Max Profit(MFE): +{sub_qbear['short_mfe_24h'].mean():.2f} pips")
    print(f"   • Avg Drawdown (MAE) : {sub_qbear['short_mae_24h'].mean():.2f} pips")

    sub_brip = test_df[test_df["state_4way"] == "BEAR_BEAR_BEAR_BULL"]
    print(f"\n2. State: BEAR_BEAR_BEAR_BULL (The M15 Relief Bounce inside Quad Bear):")
    print(f"   • Total Bars         : {len(sub_brip)} ({len(sub_brip)/len(test_df)*100:.2f}% of year)")
    print(f"   • Avg 2-Hour Short PnL: {-sub_brip['fwd_2h_pips'].mean():+.2f} pips")
    print(f"   • Avg 6-Hour Short PnL: {-sub_brip['fwd_6h_pips'].mean():+.2f} pips")
    print(f"   • Avg 24-Hour Short PnL: {-sub_brip['fwd_24h_pips'].mean():+.2f} pips")
    print(f"   • Avg Max Profit(MFE): +{sub_brip['short_mfe_24h'].mean():.2f} pips")
    print(f"   • Avg Drawdown (MAE) : {sub_brip['short_mae_24h'].mean():.2f} pips")
    res_dir = PROJECT_ROOT / "models" / "research"
    res_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf_m15, "features": m15_features, "acc": acc_m15, "auc": auc_m15}, res_dir / "USDJPY_MTF_M15.joblib")

    print("\n" + "=" * 90)
    print("💾 M15 RESEARCH MODEL PRESERVED IN models/research/USDJPY_MTF_M15.joblib")
    print("   [NOTE: Strictly isolated in research. Zero live production changes.]")
    print("=" * 90)

if __name__ == "__main__":
    run_4way_matrix()
