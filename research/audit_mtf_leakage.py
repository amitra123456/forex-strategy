import sys
import pandas as pd
import numpy as np
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.eurjpy_sniper_overlay import build_full_dataset, IS_SPLIT_DATE
from research.analyze_eurjpy_mtf_sniper import simulate_sniper_trades
import lightgbm as lgb
from sklearn.metrics import accuracy_score, roc_auc_score

def audit_mtf_leakage():
    print("=" * 80)
    print("AUDITING POTENTIAL MTF TARGET HORIZON LEAKAGE ACROSS SPLIT")
    print("=" * 80)
    df, m1_feat_cols = build_full_dataset()
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(float)
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(float)
    df["target_h1"] = (df["close"].shift(-24) > df["close"]).astype(float)
    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(float)

    # The D1 target looks 480 bars (5 days) into the future:
    # If training bars go up to May 31, 2025, their target labels look into June 1-5, 2025.
    # To enforce 100% airtight separation, In-Sample training MUST halt 7 days before June 1, 2025.
    PURGED_IS_CUTOFF = IS_SPLIT_DATE - pd.Timedelta(days=7)
    print(f"Original Split Date:    {IS_SPLIT_DATE}")
    print(f"Purged Training Cutoff: {PURGED_IS_CUTOFF} (7-Day Air Gap)")

    macro_base = [
        "mins_to_tokyo_fix", "gotobi_day", "usdjpy_dist_160",
        "triangular_concordance", "triangular_mispricing", "eu_ret4", "uj_ret4"
    ]
    d1_features = macro_base + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_base + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_base + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_base + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    is_mask_purged = (df["time"] <= PURGED_IS_CUTOFF) & df["target_d1"].notna() & df["target_h4"].notna() & df["target_h1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    oos_mask = (df["time"] >= IS_SPLIT_DATE) & df["target_d1"].notna() & df["target_h4"].notna() & df["target_h1"].notna() & df["target_m15"].notna()

    train_df = df[is_mask_purged].copy().reset_index(drop=True)
    test_df = df[oos_mask].copy().reset_index(drop=True)

    max_t = train_df["time"].max()
    days_diff = (max_t - train_df["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0).values

    def fit_purged(target_col, feat_cols):
        clf = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
        ).fit(train_df[feat_cols].values, train_df[target_col].values, sample_weight=weights)
        return clf

    clf_d1_purged = fit_purged("target_d1", d1_features)
    clf_h4_purged = fit_purged("target_h4", h4_features)
    clf_h1_purged = fit_purged("target_h1", h1_features)
    clf_m15_purged = fit_purged("target_m15", m15_features)

    # Predictions with purged models
    df["p_d1_purged"] = clf_d1_purged.predict_proba(df[d1_features].values)[:, 1]
    df["p_h4_purged"] = clf_h4_purged.predict_proba(df[h4_features].values)[:, 1]
    df["p_h1_purged"] = clf_h1_purged.predict_proba(df[h1_features].values)[:, 1]
    df["p_m15_purged"] = clf_m15_purged.predict_proba(df[m15_features].values)[:, 1]

    # Evaluate OOS metrics for the MTF Classifiers
    for name, target, p_col in [("D1 Trend", "target_d1", "p_d1_purged"), ("H4 Tide", "target_h4", "p_h4_purged"), ("H1 Wave", "target_h1", "p_h1_purged"), ("M15 Turn", "target_m15", "p_m15_purged")]:
        y_true = test_df[target].values
        p_val = clf_d1_purged.predict_proba(test_df[d1_features].values)[:, 1] if name == "D1 Trend" else (
            clf_h4_purged.predict_proba(test_df[h4_features].values)[:, 1] if name == "H4 Tide" else (
                clf_h1_purged.predict_proba(test_df[h1_features].values)[:, 1] if name == "H1 Wave" else
                clf_m15_purged.predict_proba(test_df[m15_features].values)[:, 1]
            )
        )
        acc = accuracy_score(y_true, (p_val >= 0.50).astype(int))
        auc = roc_auc_score(y_true, p_val)
        print(f"Airtight Purged OOS {name:10s} -> Accuracy: {acc*100:.1f}% | ROC-AUC: {auc:.3f}")

    # Now evaluate Setup C (HTF Bull + M15 Flip + M3 Gate >= 0.50) with PURGED MTF models
    m3_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m3.booster"))
    m3_feat_cols = [
        "p_m1", "conviction_strength", "trade_direction",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
        "prior_run_3_atr", "prior_run_6_atr", "rsi_14", "vol_ratio",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
        "eurusd_ret_4b", "usdjpy_ret_4b", "leg_driver", "jpy_broad_ret_4b",
        "triangular_concordance", "triangular_mispricing",
        "gotobi_day", "mins_to_tokyo_fix", "is_tokyo_fix_window", "usdjpy_dist_160",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d",
        "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread", "eurusd_rv_pctile"
    ]
    m1_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m1.booster"))
    df["p_m1"] = m1_booster.predict(df[m1_feat_cols].values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    df_bull = df[[c for c in m3_feat_cols if c != "trade_direction"]].copy(); df_bull["trade_direction"] = 1.0
    p_m3_bull = m3_booster.predict(df_bull[m3_feat_cols].values)
    df_bear = df[[c for c in m3_feat_cols if c != "trade_direction"]].copy(); df_bear["trade_direction"] = -1.0
    p_m3_bear = m3_booster.predict(df_bear[m3_feat_cols].values)

    htf_bull_p = (df["p_h4_purged"] >= 0.50) & (df["p_h1_purged"] >= 0.50)
    htf_bear_p = (df["p_h4_purged"] < 0.50) & (df["p_h1_purged"] < 0.50)
    ml_flip_bull_p = (df["p_m15_purged"].shift(1) < 0.50) & (df["p_m15_purged"] >= 0.50)
    ml_flip_bear_p = (df["p_m15_purged"].shift(1) >= 0.50) & (df["p_m15_purged"] < 0.50)

    setup_c50_long = htf_bull_p & ml_flip_bull_p & (p_m3_bull >= 0.50)
    setup_c50_short = htf_bear_p & ml_flip_bear_p & (p_m3_bear >= 0.50)

    sig = np.zeros(len(df), dtype=int)
    sig[setup_c50_long.values] = 1; sig[setup_c50_short.values] = -1
    sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
    res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

    print(f"\n--- AIRTIGHT PURGED MTF SNIPER OOS RESULT ---")
    print(f"OOS Trades:        {res_oos['trades']}")
    print(f"OOS Win Rate:      {res_oos['wr']}%")
    print(f"OOS Net Pips:      {res_oos['net_pips']:+.1f} p")
    print(f"OOS Profit Factor: {res_oos['pf']}")

if __name__ == "__main__":
    audit_mtf_leakage()
