"""
XAU/USD 2-ATR Capture Feature Discovery & Model Laboratory (2014-2026)
=====================================================================
First-principles search to reliably capture 2 ATR out of Gold's large
expansion moves within 16 bars (4 hours).

Evaluates:
1. Target Formulation: Clean 2.0x ATR gain before 1.2x or 1.5x ATR Stop-Loss within 16 bars.
2. Feature Screening across 133 Multi-Timeframe normalized features (M15, H1, H4, D1, W1).
3. Feature Engineering: Volatility Coiling, Squeeze Expansion, Order Flow Skew, Session Windows.
4. Model Training: LightGBM trained strictly on 2014-2021 (Train), tested on 2022-2026 (Blind OOS).
5. Precision-Recall Curves & Calibration: Empirical Win Rate at top model percentiles.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import matplotlib.pyplot as plt
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def run_discovery():
    print("=" * 115)
    print("XAU/USD 2-ATR CAPTURE FEATURE DISCOVERY & MACHINE LEARNING LABORATORY")
    print("=" * 115)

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
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values

    # Compute Target: Clean 2.0x ATR move before 1.5x SL within 16 bars (4 hours)
    print("\nComputing Causal 2-ATR Targets (2.0x TP vs 1.5x SL within 16 bars)...")
    y_bull = np.zeros(N, dtype=int)
    y_bear = np.zeros(N, dtype=int)

    for i in range(100, N - 18):
        cur_atr = atr[i]
        if cur_atr <= 0.5: continue
        e_p = o[i+1] # next bar open
        
        # Bullish
        tp_b = e_p + 2.0 * cur_atr
        sl_b = e_p - 1.5 * cur_atr
        for k in range(i+1, min(i+17, N)):
            if l[k] <= sl_b: break
            if h[k] >= tp_b: y_bull[i] = 1; break

        # Bearish
        tp_s = e_p - 2.0 * cur_atr
        sl_s = e_p + 1.5 * cur_atr
        for k in range(i+1, min(i+17, N)):
            if h[k] >= sl_s: break
            if l[k] <= tp_s: y_bear[i] = 1; break

    print(f"Bullish 2-ATR Base Rate: Train={y_bull[train_mask].mean()*100:.2f}% | OOS={y_bull[test_mask].mean()*100:.2f}%")
    print(f"Bearish 2-ATR Base Rate: Train={y_bear[train_mask].mean()*100:.2f}% | OOS={y_bear[test_mask].mean()*100:.2f}%")

    # Engineer Specialized Pre-Expansion Features
    print("\nEngineering Specialized Pre-Expansion & Coiling Features...")
    
    # 1. Volatility Squeeze / Coiling Ratio
    df["squeeze_ratio"] = df["bb_width_norm"] / (df["atr_ratio"] + 1e-6)
    
    # 2. Multi-bar Range Contraction (lowest 8-bar range relative to ATR)
    h_s = pd.Series(h)
    l_s = pd.Series(l)
    df["range_8b_norm"] = (h_s.rolling(8).max() - l_s.rolling(8).min()) / (pd.Series(atr) + 1e-6)
    df["range_16b_norm"] = (h_s.rolling(16).max() - l_s.rolling(16).min()) / (pd.Series(atr) + 1e-6)
    
    # 3. Breakout Impulse (Current close relative to 8-bar high/low)
    df["breakout_high_8b"] = (c - h_s.shift(1).rolling(8).max()) / (pd.Series(atr) + 1e-6)
    df["breakout_low_8b"] = (c - l_s.shift(1).rolling(8).min()) / (pd.Series(atr) + 1e-6)

    # 4. Multi-Timeframe Trend Coherence (Alignment score)
    df["mtf_ema_align"] = (
        np.sign(df["norm_ema_spread_20_50"]) +
        np.sign(df["h1_norm_ema_spread_20_50"]) +
        np.sign(df["h4_norm_ema_spread_20_50"]) +
        np.sign(df["d1_norm_ema_spread_20_50"])
    ) / 4.0

    # 5. Distance to Key Multi-Timeframe EMAs
    df["dist_h1_ema20"] = df["h1_norm_dist_ema20"]
    df["dist_h4_ema50"] = df["h4_norm_dist_ema50"]
    df["dist_d1_ema50"] = df["d1_norm_dist_ema50"]

    # Select Feature Candidate Pools
    exclude_cols = [
        "time", "open", "high", "low", "close", "volume", "year", "month", "day",
        "h1_time_completed", "h4_time_completed", "d1_time_completed", "w1_time_completed",
        "target_dir_1b", "target_dir_2b", "target_dir_4b", "target_dir_8b",
        "h1_target_dir_1b", "h4_target_dir_1b", "d1_target_dir_1d", "w1_target_dir_1w",
        "d1_ema20", "d1_ema50", "d1_ema200", "w1_ema20", "w1_ema50", "w1_ema200",
        "h4_ema20", "h4_ema50", "h4_ema200", "h1_ema20", "h1_ema50", "h1_ema200",
        "ema_20", "ema_50", "ema_200", "atr_15", "h1_atr14", "h4_atr14", "d1_atr14", "w1_atr14"
    ]
    candidate_features = [col for col in df.columns if col not in exclude_cols and np.issubdtype(df[col].dtype, np.number)]
    print(f"Total Candidate Predictive Features: {len(candidate_features)}")

    # Replace NaNs / Infs
    df_feats = df[candidate_features].fillna(0).replace([np.inf, -np.inf], 0)

    # Train Bullish 2-ATR Model
    print("\nTraining Bullish 2-ATR Capture Model (LightGBM)...")
    clf_bull = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03, num_leaves=12,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_bull.fit(df_feats.loc[train_mask].values, y_bull[train_mask])

    # Feature Importance (Bullish)
    imp_bull = pd.Series(clf_bull.feature_importances_, index=candidate_features).sort_values(ascending=False)
    print("\nTop 15 Most Predictive Features for Bullish 2-ATR Capture:")
    for f, v in imp_bull.head(15).items():
        print(f"  * {f:<30}: {v}")

    # Predict Probabilities
    p_tr_bull = clf_bull.predict_proba(df_feats.loc[train_mask].values)[:, 1]
    p_te_bull = clf_bull.predict_proba(df_feats.loc[test_mask].values)[:, 1]
    auc_tr_b = roc_auc_score(y_bull[train_mask], p_tr_bull)
    auc_te_b = roc_auc_score(y_bull[test_mask], p_te_bull)
    print(f"Bullish Model AUC: Train={auc_tr_b:.4f} | Blind OOS={auc_te_b:.4f} | Gap={auc_tr_b - auc_te_b:.4f}")

    # Train Bearish 2-ATR Model
    print("\nTraining Bearish 2-ATR Capture Model (LightGBM)...")
    clf_bear = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03, num_leaves=12,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_bear.fit(df_feats.loc[train_mask].values, y_bear[train_mask])

    imp_bear = pd.Series(clf_bear.feature_importances_, index=candidate_features).sort_values(ascending=False)
    print("\nTop 15 Most Predictive Features for Bearish 2-ATR Capture:")
    for f, v in imp_bear.head(15).items():
        print(f"  * {f:<30}: {v}")

    p_tr_bear = clf_bear.predict_proba(df_feats.loc[train_mask].values)[:, 1]
    p_te_bear = clf_bear.predict_proba(df_feats.loc[test_mask].values)[:, 1]
    auc_tr_s = roc_auc_score(y_bear[train_mask], p_tr_bear)
    auc_te_s = roc_auc_score(y_bear[test_mask], p_te_bear)
    print(f"Bearish Model AUC: Train={auc_tr_s:.4f} | Blind OOS={auc_te_s:.4f} | Gap={auc_tr_s - auc_te_s:.4f}")

    # Sweep Probability Deciles / Percentiles in Blind OOS (2022-2026)
    print("\n" + "=" * 115)
    print("BLIND OUT-OF-SAMPLE (2022-2026) PRECISION & WIN-RATE CURVE (2.0x TP vs 1.5x SL, 16 BARS)")
    print("=" * 115)
    print(f"{'Percentile Cutoff':<20} | {'Bull P_Cut':<10} | {'Bull OOS Win%':<14} | {'Bull Trds':<10} | {'Bear P_Cut':<10} | {'Bear OOS Win%':<14} | {'Bear Trds'}")
    print("-" * 115)

    percentiles = [50, 60, 70, 80, 85, 90, 92, 95, 97, 98, 99]
    curve_data = []

    for pct in percentiles:
        # Bullish
        cut_b = float(np.percentile(p_tr_bull, pct))
        mask_b = (p_te_bull >= cut_b)
        n_b = mask_b.sum()
        wr_b = y_bull[test_mask][mask_b].mean() * 100 if n_b > 0 else 0

        # Bearish
        cut_s = float(np.percentile(p_tr_bear, pct))
        mask_s = (p_te_bear >= cut_s)
        n_s = mask_s.sum()
        wr_s = y_bear[test_mask][mask_s].mean() * 100 if n_s > 0 else 0

        print(f"Top {100 - pct:>2}% (P{pct:02d}){'':<10} | {cut_b:<10.4f} | {wr_b:<13.1f}% | {n_b:<10d} | {cut_s:<10.4f} | {wr_s:<13.1f}% | {n_s:<10d}")
        curve_data.append({
            "Percentile": pct,
            "Top_Pct": 100 - pct,
            "Bull_Cut": cut_b, "Bull_WR": wr_b, "Bull_Count": n_b,
            "Bear_Cut": cut_s, "Bear_WR": wr_s, "Bear_Count": n_s
        })

    curve_df = pd.DataFrame(curve_data)
    curve_df.to_csv(PROJECT_ROOT / "research" / "xauusd_2atr_precision_curve.csv", index=False)

if __name__ == "__main__":
    run_discovery()
