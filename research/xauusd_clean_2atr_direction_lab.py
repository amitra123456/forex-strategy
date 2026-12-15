"""
XAU/USD Clean 2-ATR Direction & Timing Laboratory (2014-2026)
============================================================
Explores capturing 2 ATR out of the 178,170 clean 3-ATR expansions:
1. Labeling:
   - +1: Clean Bullish 2-ATR Expansion (+2.0 TP before -1.5 SL within 16 bars)
   - -1: Clean Bearish 2-ATR Expansion (-2.0 TP before +1.5 SL within 16 bars)
   - 0: Whipsaw / No expansion
2. Feature Screening & Importance:
   - Rank top 20 features that predict the direction of the expansion
3. Predictive Model Training:
   - LightGBM Binary / Multiclass Classifier (2014-2021 Train, 2022-2026 Blind OOS)
4. Trading Strategy Evaluation:
   - When P(Bullish) > Cutoff -> BUY
   - When P(Bearish) > Cutoff -> SELL
   - Evaluate across confidence thresholds: Win Rate, Net Alpha, Profit Factor
"""

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPREAD_VAL = 0.25 # $0.25 = 2.5 pips fixed spread on Gold

def run_lab():
    print("=" * 115)
    print("XAU/USD CLEAN 2-ATR DIRECTION & TIMING MACHINE LEARNING LABORATORY")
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

    # Pre-compute forward 16-bar outcomes
    print("\nComputing Forward 16-Bar Clean 2-ATR Outcomes...")
    y_target = np.zeros(N, dtype=int) # +1 Bullish, -1 Bearish, 0 Neither

    for i in range(100, N - 18):
        cur_atr = atr[i]
        if cur_atr <= 0.5: continue
        e_p = o[i+1] # enter at next open
        
        # Bullish check: +2.0 ATR before -1.5 ATR SL
        tp_b = e_p + 2.0 * cur_atr
        sl_b = e_p - 1.5 * cur_atr
        hit_bull = False
        hit_bull_sl = False
        for k in range(i+1, i+17):
            if l[k] <= sl_b: hit_bull_sl = True; break
            if h[k] >= tp_b: hit_bull = True; break
            
        # Bearish check: -2.0 ATR before +1.5 ATR SL
        tp_s = e_p - 2.0 * cur_atr
        sl_s = e_p + 1.5 * cur_atr
        hit_bear = False
        hit_bear_sl = False
        for k in range(i+1, i+17):
            if h[k] >= sl_s: hit_bear_sl = True; break
            if l[k] <= tp_s: hit_bear = True; break
            
        if hit_bull and not hit_bear:
            y_target[i] = 1
        elif hit_bear and not hit_bull:
            y_target[i] = -1

    # Feature Pool across all 5 tiers
    features = [
        # Microstructure (M15)
        "norm_ret_1b", "norm_ret_2b", "norm_ret_3b", "norm_ret_5b", "norm_ret_8b", "norm_ret_16b",
        "norm_dist_ema20", "norm_dist_ema50", "norm_dist_ema200",
        "norm_ema_spread_20_50", "norm_ema_spread_50_200",
        "norm_body", "norm_upper_wick", "norm_lower_wick", "close_loc",
        "atr_ratio", "bb_width_norm", "rsi_norm", "macd_norm",
        # H1
        "h1_norm_ret_1b", "h1_norm_ret_2b", "h1_norm_ret_4b", "h1_norm_ret_8b",
        "h1_norm_dist_ema20", "h1_norm_dist_ema50", "h1_norm_dist_ema200",
        "h1_norm_ema_spread_20_50", "h1_norm_ema_spread_50_200",
        "h1_close_loc", "h1_rsi_norm", "h1_macd_norm", "h1_atr_ratio",
        # H4
        "h4_norm_ret_1b", "h4_norm_ret_2b", "h4_norm_ret_4b", "h4_norm_ret_6b",
        "h4_norm_dist_ema20", "h4_norm_dist_ema50", "h4_norm_dist_ema200",
        "h4_norm_ema_spread_20_50", "h4_norm_ema_spread_50_200",
        "h4_close_loc", "h4_rsi_norm", "h4_macd_norm", "h4_atr_ratio",
        # D1
        "d1_norm_ret_1b", "d1_norm_ret_2b", "d1_norm_ret_3b", "d1_norm_ret_5b",
        "d1_norm_dist_ema20", "d1_norm_dist_ema50", "d1_norm_dist_ema200",
        "d1_norm_ema_spread_20_50", "d1_norm_ema_spread_50_200",
        "d1_close_loc", "d1_rsi_norm", "d1_macd_norm", "d1_atr_ratio",
        # W1
        "w1_norm_ret_1b", "w1_norm_ret_2b", "w1_norm_ret_4b",
        "w1_norm_dist_ema20", "w1_norm_dist_ema50", "w1_norm_dist_ema200",
        "w1_norm_ema_spread_20_50", "w1_rsi_norm", "w1_macd_norm", "w1_atr_ratio",
        # Time
        "hour", "minute", "dayofweek"
    ]

    print(f"Total Evaluated Features: {len(features)}")
    X = df[features].fillna(0).replace([np.inf, -np.inf], 0).values

    # Train Directional Model: Predict P(Bullish | Expansion)
    # We train binary model: 1 = Clean Bullish, 0 = Clean Bearish (on all directional expansions)
    exp_mask_train = train_mask & (y_target != 0)
    exp_mask_test = test_mask & (y_target != 0)

    y_binary = np.where(y_target == 1, 1, 0)

    print(f"\nTraining Directional Expansion Model on {exp_mask_train.sum():,d} Historical 3-ATR Expansion Moves...")
    clf_dir = lgb.LGBMClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.03, num_leaves=12,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_dir.fit(X[exp_mask_train], y_binary[exp_mask_train])

    p_tr_dir = clf_dir.predict_proba(X[exp_mask_train])[:, 1]
    p_te_dir = clf_dir.predict_proba(X[exp_mask_test])[:, 1]
    auc_tr = roc_auc_score(y_binary[exp_mask_train], p_tr_dir)
    auc_te = roc_auc_score(y_binary[exp_mask_test], p_te_dir)
    print(f"Directional Model AUC: Train={auc_tr:.4f} | Blind OOS={auc_te:.4f} | Generalization Gap={auc_tr - auc_te:.4f}")

    # Top Features for Predicting Direction
    imp_dir = pd.Series(clf_dir.feature_importances_, index=features).sort_values(ascending=False)
    print("\nTop 20 Most Predictive Features for 2-ATR Directional Selection:")
    for f, v in imp_dir.head(20).items():
        print(f"  * {f:<30}: {v}")

    # Train Timing / Trigger Model: Predict P(Impending Expansion vs Noise)
    # Binary: 1 = Clean Expansion (Bull or Bear), 0 = Whipsaw / Noise
    y_timing = (y_target != 0).astype(int)
    print(f"\nTraining Timing Model: Expansion Occurrence vs Noise (Base Rate: {y_timing[train_mask].mean()*100:.1f}%)...")
    clf_timing = lgb.LGBMClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03, num_leaves=12,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    clf_timing.fit(X[train_mask], y_timing[train_mask])
    p_tr_timing = clf_timing.predict_proba(X[train_mask])[:, 1]
    p_te_timing = clf_timing.predict_proba(X[test_mask])[:, 1]
    auc_tr_tim = roc_auc_score(y_timing[train_mask], p_tr_timing)
    auc_te_tim = roc_auc_score(y_timing[test_mask], p_te_timing)
    print(f"Timing Model AUC: Train={auc_tr_tim:.4f} | Blind OOS={auc_te_tim:.4f} | Gap={auc_tr_tim - auc_te_tim:.4f}")

    # Full Prediction on Test Set (2022-2026)
    p_dir_full = clf_dir.predict_proba(X)[:, 1]
    p_timing_full = clf_timing.predict_proba(X)[:, 1]

    # Evaluate Trading Strategy with Stacking:
    # Trigger Condition: p_timing >= timing_thresh (impending expansion)
    # Direction Condition: p_dir >= dir_bull (BUY) or p_dir <= dir_bear (SELL)
    print("\n" + "=" * 125)
    print("BACKTESTING TWO-STAGE ML EXPANSION CAPTURE DESK (BLIND OOS: 2022-2026)")
    print("=" * 125)
    print(f"{'Timing Threshold':<18} | {'Direction Threshold':<20} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'12Y Net R':<10} | {'12Y PF'}")
    print("-" * 125)

    for timing_pct in [60, 70, 80, 85]:
        t_thresh = np.percentile(p_tr_timing, timing_pct)
        for dir_cut in [0.55, 0.60, 0.65, 0.70]:
            trades = []
            last_exit = -1

            for i in range(100, N - 18):
                if not (7 <= hours[i] <= 17): continue # London/NY session
                if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
                if atr[i] <= 0.5: continue
                if i <= last_exit: continue

                # Stage 1: Timing Filter (Must expect impending clean expansion)
                if p_timing_full[i] < t_thresh: continue

                # Stage 2: Directional Conviction
                sig = None
                if p_dir_full[i] >= dir_cut:
                    sig = "BUY"
                elif p_dir_full[i] <= (1.0 - dir_cut):
                    sig = "SELL"
                else:
                    continue

                e_bar = i + 1
                cur_atr = atr[i]
                sl_dist = 1.5 * cur_atr
                tp_dist = 2.0 * cur_atr
                p_open = o[e_bar]
                entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
                sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                exit_idx = None
                unscaled_r = 0.0

                for k in range(e_bar, min(e_bar + 16, N)):
                    cur_h = h[k]; cur_l = l[k]
                    if dows[k] == 4 and hours[k] >= 19:
                        diff = (c[k] - entry_p) if sig == "BUY" else (entry_p - (c[k] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist; exit_idx = k; break
                    if sig == "BUY":
                        if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif cur_h >= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
                    else:
                        if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                        elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = 2.0 / 1.5; exit_idx = k; break
                else:
                    exit_idx = min(e_bar + 15, N - 1)
                    diff = (c[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c[exit_idx] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist

                trades.append({
                    "is_oos": test_mask[e_bar],
                    "net_r": unscaled_r
                })
                last_exit = exit_idx

            tdf = pd.DataFrame(trades)
            if len(tdf) > 0:
                oos = tdf[tdf["is_oos"]]
                wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
                lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
                wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
                pfo = wo / lo if lo > 0 else 99.0
                net_o = oos["net_r"].sum() if len(oos) > 0 else 0

                w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
                l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
                wr12 = (tdf["net_r"] > 0).mean() * 100.0
                pf12 = w12 / l12 if l12 > 0 else 99.0
                net_12 = tdf["net_r"].sum()

                print(f"P{timing_pct:02d} Timing Gate      | Dir >= {dir_cut:.2f} / <= {1-dir_cut:.2f}   | {len(oos):<9d} | {net_o:<+10.1f} | {pfo:<7.2f} | {wro:<6.1f}% | {net_12:<+10.1f} | {pf12:<7.2f}")

if __name__ == "__main__":
    run_lab()
