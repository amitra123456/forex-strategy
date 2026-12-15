"""
Comprehensive Training, In-Depth Auditing & Production Bundle Export
for USD/CAD Champion Architecture: M1-T3 (9 Feats) + M3-T2 (9 Feats)
====================================================================
Zero Data Leakage Protocol:
- Train: 2014-2021 (187,021 bars)
- Blind OOS: 2022-2026 (116,606 bars)
- 5-Fold OOF Meta-Stacking for M3

Outputs:
- Full Statistical Audit (AUC, Gaps, Briers, SHAP/Gain Importance)
- Yearly Breakdown (2014-2026)
- Trade Forensics (Long vs Short, Exit Reason Distribution, Holding Time)
- Visual Artifact: usdcad_m1t3_m3t2_audit.png
- Production Bundle: models/live/USDCAD_M15_M1T3_M3T2_bundle.joblib
"""

import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def main():
    print("=" * 110)
    print("USD/CAD CHAMPION ARCHITECTURE AUDIT: M1-T3 (9 FEATS) + M3-T2 (9 FEATS)")
    print("=" * 110)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_5tier_normalized_12y.parquet"
    print(f"Loading master normalized dataset: {data_path}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values
    print(f"Total dataset: {N:,d} bars (2014 to 2026)")
    print(f"In-Sample Train Set: {train_mask.sum():,d} bars (2014-2021)")
    print(f"Blind Out-Of-Sample Set: {test_mask.sum():,d} bars (2022-2026)")

    # 1. Feature Specifications
    m1_features = [
        "norm_ret_1b",
        "norm_ret_3b",
        "norm_ret_8b",
        "norm_dist_ema20",
        "close_loc",
        "rsi_norm",
        "norm_body",
        "norm_upper_wick",
        "norm_lower_wick"
    ]

    m3_aux_features = [
        "norm_ema_spread_20_50",
        "atr_ratio",
        "close_loc",
        "bb_width_norm",
        "norm_dist_ema200",
        "norm_upper_wick",
        "norm_lower_wick"
    ]
    # Full M3 will be: ["p_m1", "m1_conviction"] + m3_aux_features

    target_m1 = df["target_dir_4b"].values

    # =========================================================================
    # PHASE 1: TRAIN & AUDIT M1-T3 (WITH 5-FOLD CV ON TRAIN)
    # =========================================================================
    print("\n" + "=" * 90)
    print("PHASE 1: TRAINING & AUDITING MODEL 1 - TIER 3 (9 FEATURES)")
    print("=" * 90)

    X_m1 = df[m1_features].values
    y_m1 = target_m1

    kf = KFold(n_splits=5, shuffle=False)
    m1_cv_aucs = []
    oof_p_m1 = np.zeros(train_mask.sum())
    X_m1_tr = X_m1[train_mask]
    y_m1_tr = y_m1[train_mask]

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_m1_tr)):
        f_clf = lgb.LGBMClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, verbosity=-1
        )
        f_clf.fit(X_m1_tr[tr_idx], y_m1_tr[tr_idx])
        val_preds = f_clf.predict_proba(X_m1_tr[val_idx])[:, 1]
        oof_p_m1[val_idx] = val_preds
        fold_auc = roc_auc_score(y_m1_tr[val_idx], val_preds)
        m1_cv_aucs.append(fold_auc)
        print(f"  M1-T3 Fold {fold+1} Validation AUC: {fold_auc:.4f}")

    print(f"  --> M1-T3 5-Fold Mean CV AUC: {np.mean(m1_cv_aucs):.4f} (±{np.std(m1_cv_aucs):.4f})")

    # Fit Full Train M1
    m1_train_model = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    m1_train_model.fit(X_m1_tr, y_m1_tr)

    p_tr_m1 = m1_train_model.predict_proba(X_m1_tr)[:, 1]
    p_te_m1 = m1_train_model.predict_proba(X_m1[test_mask])[:, 1]

    auc_tr_m1 = roc_auc_score(y_m1_tr, p_tr_m1)
    auc_te_m1 = roc_auc_score(y_m1[test_mask], p_te_m1)
    gap_m1 = auc_tr_m1 - auc_te_m1
    brier_m1 = brier_score_loss(y_m1[test_mask], p_te_m1)
    logloss_m1 = log_loss(y_m1[test_mask], p_te_m1)

    print(f"  M1 Train AUC: {auc_tr_m1:.4f} | Blind OOS AUC: {auc_te_m1:.4f} | Overfit Gap: {gap_m1:.4f}")
    print(f"  M1 Blind OOS Brier Score: {brier_m1:.5f} | Log Loss: {logloss_m1:.5f}")

    # Feature Importance for M1
    m1_importance = pd.DataFrame({
        "Feature": m1_features,
        "Gain": m1_train_model.booster_.feature_importance(importance_type="gain"),
        "Split": m1_train_model.booster_.feature_importance(importance_type="split")
    }).sort_values(by="Gain", ascending=False)
    m1_importance["Gain_Pct"] = m1_importance["Gain"] / m1_importance["Gain"].sum() * 100.0

    print("\n  M1-T3 Feature Importance (Gain & Split):")
    print(m1_importance.to_string(index=False))

    # Assemble M1 Probabilities (OOF for train, pure predict for test)
    p_m1_full = np.zeros(N)
    p_m1_full[train_mask] = oof_p_m1
    p_m1_full[test_mask] = p_te_m1
    m1_conv_full = np.abs(p_m1_full - 0.50)
    m1_dir_full = np.where(p_m1_full >= 0.50, 1, -1)

    # =========================================================================
    # PHASE 2: COMPUTE CAUSAL TARGET M3 & TRAIN M3-T2
    # =========================================================================
    print("\n" + "=" * 90)
    print("PHASE 2: COMPUTING CAUSAL TARGET M3 & AUDITING MODEL 3 - TIER 2 (9 FEATURES)")
    print("=" * 90)

    c_arr = df["close"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    atr_arr = df["atr_15"].values

    target_m3_bull = np.zeros(N, dtype=int)
    target_m3_bear = np.zeros(N, dtype=int)

    for i in range(100, N - 17):
        cur_atr = atr_arr[i] if atr_arr[i] > 0.0005 else 0.0010
        entry = c_arr[i]
        tp_b = entry + (2.5 * cur_atr)
        sl_b = entry - (1.5 * cur_atr)
        for k in range(1, 17):
            idx = i + k
            if l_arr[idx] <= sl_b: break
            if h_arr[idx] >= tp_b: target_m3_bull[i] = 1; break

        tp_s = entry - (2.5 * cur_atr)
        sl_s = entry + (1.5 * cur_atr)
        for k in range(1, 17):
            idx = i + k
            if h_arr[idx] >= sl_s: break
            if l_arr[idx] <= tp_s: target_m3_bear[i] = 1; break

    target_m3_aligned = np.where(m1_dir_full == 1, target_m3_bull, target_m3_bear)
    print(f"  Target M3 computed. Aligned Base Rate: {target_m3_aligned[train_mask].mean():.3f} (Train) | {target_m3_aligned[test_mask].mean():.3f} (OOS)")

    # Build M3 feature matrix
    m3_features = ["p_m1", "m1_conviction"] + m3_aux_features
    X_m3 = np.column_stack([p_m1_full, m1_conv_full, df[m3_aux_features].values])
    y_m3 = target_m3_aligned

    X_m3_tr = X_m3[train_mask]
    y_m3_tr = y_m3[train_mask]

    # 5-Fold CV on M3
    m3_cv_aucs = []
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_m3_tr)):
        f_clf = lgb.LGBMClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.03, num_leaves=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, verbosity=-1
        )
        f_clf.fit(X_m3_tr[tr_idx], y_m3_tr[tr_idx])
        val_preds = f_clf.predict_proba(X_m3_tr[val_idx])[:, 1]
        fold_auc = roc_auc_score(y_m3_tr[val_idx], val_preds)
        m3_cv_aucs.append(fold_auc)
        print(f"  M3-T2 Fold {fold+1} Validation AUC: {fold_auc:.4f}")

    print(f"  --> M3-T2 5-Fold Mean CV AUC: {np.mean(m3_cv_aucs):.4f} (±{np.std(m3_cv_aucs):.4f})")

    # Fit Full Train M3
    m3_train_model = lgb.LGBMClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    m3_train_model.fit(X_m3_tr, y_m3_tr)

    p_tr_m3 = m3_train_model.predict_proba(X_m3_tr)[:, 1]
    p_te_m3 = m3_train_model.predict_proba(X_m3[test_mask])[:, 1]

    auc_tr_m3 = roc_auc_score(y_m3_tr, p_tr_m3)
    auc_te_m3 = roc_auc_score(y_m3[test_mask], p_te_m3)
    gap_m3 = auc_tr_m3 - auc_te_m3
    brier_m3 = brier_score_loss(y_m3[test_mask], p_te_m3)
    logloss_m3 = log_loss(y_m3[test_mask], p_te_m3)

    print(f"  M3 Train AUC: {auc_tr_m3:.4f} | Blind OOS AUC: {auc_te_m3:.4f} | Overfit Gap: {gap_m3:.4f}")
    print(f"  M3 Blind OOS Brier Score: {brier_m3:.5f} | Log Loss: {logloss_m3:.5f}")

    # Feature Importance for M3
    m3_importance = pd.DataFrame({
        "Feature": m3_features,
        "Gain": m3_train_model.booster_.feature_importance(importance_type="gain"),
        "Split": m3_train_model.booster_.feature_importance(importance_type="split")
    }).sort_values(by="Gain", ascending=False)
    m3_importance["Gain_Pct"] = m3_importance["Gain"] / m3_importance["Gain"].sum() * 100.0

    print("\n  M3-T2 Feature Importance (Gain & Split):")
    print(m3_importance.to_string(index=False))

    # Threshold calibration
    m3_thresh = float(np.percentile(p_tr_m3, 50))
    print(f"\n  Calibrated M3 In-Sample Median Threshold: {m3_thresh:.4f}")

    # Full M3 probability series
    p_m3_full = m3_train_model.predict_proba(X_m3)[:, 1]

    # =========================================================================
    # PHASE 3: EXECUTION & DETAILED TRADE AUDIT (2014-2026)
    # =========================================================================
    print("\n" + "=" * 90)
    print("PHASE 3: BACKTEST SIMULATION & DETAILED TRADE FORENSICS (2014-2026)")
    print("=" * 90)

    df["d1_bull_np"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull_np"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull_np"] = df["h1_norm_ema_spread_20_50"] > 0

    df["state_np"] = (
        np.where(df["d1_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull_np"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull_np"], "BULL", "BEAR")
    )
    df["prev_state_np"] = df["state_np"].shift(1)

    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    years = df["time"].dt.year.values
    st_np = df["state_np"].values
    p_st_np = df["prev_state_np"].values

    # Pre-extract transition indices in NY Core (12-17 UTC)
    valid_signals = []
    for i in range(100, N - 1):
        hr = hours[i]
        dow = dows[i]
        if not (12 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 15): continue

        c_st = st_np[i]
        p_st = p_st_np[i]
        sig = None
        setup = None
        if p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL":
            sig = "BUY"; setup = "BULL_BULL_BEAR->BULL_BULL_BULL"
        elif p_st == "BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR":
            sig = "SELL"; setup = "BEAR_BEAR_BULL->BEAR_BEAR_BEAR"
        elif p_st == "BEAR_BEAR_BEAR" and c_st == "BEAR_BEAR_BULL":
            sig = "SELL"; setup = "BEAR_BEAR_BEAR->BEAR_BEAR_BULL"

        if sig is not None:
            valid_signals.append((i, sig, setup))

    trades = []
    last_exit = -1

    for i, sig, setup in valid_signals:
        if i <= last_exit: continue

        # Directional M1 probability
        raw_p_m1 = p_m1_full[i]
        dir_p_m1 = raw_p_m1 if sig == "BUY" else (1.0 - raw_p_m1)

        # M3 gate
        p_m3 = p_m3_full[i]
        if p_m3 < m3_thresh:
            continue

        # Continuous sizing
        size = float(np.clip(1.0 + 5.0 * (dir_p_m1 - 0.50), 0.3, 1.5))

        e_bar = i + 1
        cur_atr = atr_arr[i] if atr_arr[i] > 0.0005 else 0.0010
        sl_dist = 1.5 * cur_atr
        tp_dist = 2.5 * cur_atr
        p_open = opens[e_bar]
        entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

        exit_idx = None
        unscaled_r = 0.0
        exit_reason = None

        for k in range(e_bar, min(e_bar + 16, N)):
            cur_h = highs[k]; cur_l = lows[k]
            # Friday cutoff
            if dows[k] == 4 and hours[k] >= 19:
                cur_c = closes[k]
                diff = (cur_c - entry_p) if sig == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
                unscaled_r = diff / sl_dist
                exit_idx = k
                exit_reason = "FRIDAY_CUTOFF"
                break
            if sig == "BUY":
                if cur_l <= sl_p:
                    unscaled_r = -1.0; exit_idx = k; exit_reason = "SL_HIT"; break
                elif cur_h >= tp_p:
                    unscaled_r = 2.5 / 1.5; exit_idx = k; exit_reason = "TP_HIT"; break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    unscaled_r = -1.0; exit_idx = k; exit_reason = "SL_HIT"; break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    unscaled_r = 2.5 / 1.5; exit_idx = k; exit_reason = "TP_HIT"; break
        else:
            exit_idx = min(e_bar + 15, N - 1)
            cur_c = closes[exit_idx]
            diff = (cur_c - entry_p) if sig == "BUY" else (entry_p - (cur_c + SPREAD_VAL))
            unscaled_r = diff / sl_dist
            exit_reason = "HORIZON_16B"

        entry_dt = times[e_bar]
        exit_dt = times[exit_idx]
        bars_held = exit_idx - e_bar + 1
        is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))
        scaled_r = unscaled_r * size

        trades.append({
            "entry_time": entry_dt,
            "exit_time": exit_dt,
            "year": pd.to_datetime(entry_dt).year,
            "direction": sig,
            "setup": setup,
            "p_m1_dir": dir_p_m1,
            "p_m3": p_m3,
            "size": size,
            "bars_held": bars_held,
            "exit_reason": exit_reason,
            "unscaled_r": unscaled_r,
            "net_r": scaled_r,
            "is_oos": is_oos
        })
        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    print(f"\nTotal Trades Executed: {len(tdf)}")

    # Overall Summary
    total_net = tdf["net_r"].sum()
    w_sum = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l_sum = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
    pf_total = w_sum / l_sum if l_sum > 0 else 99.0
    wr_total = (tdf["net_r"] > 0).mean() * 100.0
    equity = tdf["net_r"].cumsum()
    max_dd = (equity.cummax() - equity).max()

    # Train vs OOS Breakdown
    tr_df = tdf[~tdf["is_oos"]]
    oos_df = tdf[tdf["is_oos"]]

    tr_w = tr_df[tr_df["net_r"] > 0]["net_r"].sum()
    tr_l = abs(tr_df[tr_df["net_r"] <= 0]["net_r"].sum())
    tr_pf = tr_w / tr_l if tr_l > 0 else 99.0
    tr_wr = (tr_df["net_r"] > 0).mean() * 100.0 if len(tr_df) > 0 else 0
    tr_net = tr_df["net_r"].sum()
    tr_eq = tr_df["net_r"].cumsum()
    tr_dd = (tr_eq.cummax() - tr_eq).max() if len(tr_df) > 0 else 0

    oos_w = oos_df[oos_df["net_r"] > 0]["net_r"].sum()
    oos_l = abs(oos_df[oos_df["net_r"] <= 0]["net_r"].sum())
    oos_pf = oos_w / oos_l if oos_l > 0 else 99.0
    oos_wr = (oos_df["net_r"] > 0).mean() * 100.0 if len(oos_df) > 0 else 0
    oos_net = oos_df["net_r"].sum()
    oos_eq = oos_df["net_r"].cumsum()
    oos_dd = (oos_eq.cummax() - oos_eq).max() if len(oos_df) > 0 else 0

    print("\n" + "=" * 90)
    print("CORE SYSTEM PERFORMANCE SUMMARY")
    print("=" * 90)
    print(f"{'Metric':<25} | {'Full 12-Year (2014-2026)':<24} | {'Train (2014-2021)':<20} | {'Blind OOS (2022-2026)'}")
    print("-" * 90)
    print(f"{'Total Trades':<25} | {len(tdf):<24d} | {len(tr_df):<20d} | {len(oos_df):<d}")
    print(f"{'Net Alpha (R)':<25} | {total_net:<+24.2f} | {tr_net:<+20.2f} | {oos_net:<+.2f}")
    print(f"{'Profit Factor':<25} | {pf_total:<24.2f} | {tr_pf:<20.2f} | {oos_pf:<.2f}")
    print(f"{'Win Rate (%)':<25} | {wr_total:<23.1f}% | {tr_wr:<19.1f}% | {oos_wr:<.1f}%")
    print(f"{'Max Drawdown (R)':<25} | {max_dd:<23.2f}R | {tr_dd:<19.2f}R | {oos_dd:<.2f}R")

    # Directional Breakdown (Long vs Short)
    buy_df = tdf[tdf["direction"] == "BUY"]
    sell_df = tdf[tdf["direction"] == "SELL"]

    b_w = buy_df[buy_df["net_r"] > 0]["net_r"].sum()
    b_l = abs(buy_df[buy_df["net_r"] <= 0]["net_r"].sum())
    b_pf = b_w / b_l if b_l > 0 else 99.0
    b_wr = (buy_df["net_r"] > 0).mean() * 100.0 if len(buy_df) > 0 else 0

    s_w = sell_df[sell_df["net_r"] > 0]["net_r"].sum()
    s_l = abs(sell_df[sell_df["net_r"] <= 0]["net_r"].sum())
    s_pf = s_w / s_l if s_l > 0 else 99.0
    s_wr = (sell_df["net_r"] > 0).mean() * 100.0 if len(sell_df) > 0 else 0

    print("\n" + "=" * 90)
    print("DIRECTIONAL LONG VS SHORT FORENSICS (12-YEAR)")
    print("=" * 90)
    print(f"{'Direction':<10} | {'Trades':<8} | {'Net R':<10} | {'Profit Factor':<14} | {'Win Rate (%)':<12} | {'Avg Return (R)'}")
    print("-" * 90)
    print(f"{'BUY (Long)':<10} | {len(buy_df):<8d} | {buy_df['net_r'].sum():<+10.2f} | {b_pf:<14.2f} | {b_wr:<11.1f}% | {buy_df['net_r'].mean():<+.2f}R")
    print(f"{'SELL (Short)':<10} | {len(sell_df):<8d} | {sell_df['net_r'].sum():<+10.2f} | {s_pf:<14.2f} | {s_wr:<11.1f}% | {sell_df['net_r'].mean():<+.2f}R")

    # Exit Reason Distribution
    print("\n" + "=" * 90)
    print("EXIT REASON DISTRIBUTION")
    print("=" * 90)
    for reason, grp in tdf.groupby("exit_reason"):
        cnt = len(grp)
        pct = cnt / len(tdf) * 100.0
        avg_r = grp["net_r"].mean()
        tot_r = grp["net_r"].sum()
        print(f"  * {reason:<16}: {cnt:>3d} trades ({pct:>5.1f}%) | Total Net: {tot_r:>+6.2f}R | Avg Net: {avg_r:>+5.2f}R")

    # Bars Held / Trade Duration
    print("\n" + "=" * 90)
    print("HOLDING TIME & HORIZON STATISTICS")
    print("=" * 90)
    print(f"  * Overall Mean Duration: {tdf['bars_held'].mean():.1f} bars ({tdf['bars_held'].mean()*15:.0f} mins / {tdf['bars_held'].mean()*15/60:.1f} hours)")
    winners = tdf[tdf["net_r"] > 0]
    losers = tdf[tdf["net_r"] <= 0]
    print(f"  * Winning Trades Duration: {winners['bars_held'].mean():.1f} bars ({winners['bars_held'].mean()*15:.0f} mins)")
    print(f"  * Losing Trades Duration:  {losers['bars_held'].mean():.1f} bars ({losers['bars_held'].mean()*15:.0f} mins)")
    print(f"  * Average Winner Size:    {winners['net_r'].mean():+.2f} R")
    print(f"  * Average Loser Size:     {losers['net_r'].mean():+.2f} R")
    print(f"  * Win/Loss Payoff Ratio:  {abs(winners['net_r'].mean() / losers['net_r'].mean()):.2f}x")

    # Yearly Performance Breakdown (2014-2026)
    print("\n" + "=" * 90)
    print("YEAR-BY-YEAR PERFORMANCE BREAKDOWN (2014 - 2026)")
    print("=" * 90)
    print(f"{'Year':<6} | {'Trades':<8} | {'Win Rate':<10} | {'Net Alpha (R)':<14} | {'Profit Factor':<14} | {'Regime'}")
    print("-" * 90)

    yearly_stats = []
    for yr in range(2014, 2027):
        ydf = tdf[tdf["year"] == yr]
        cnt = len(ydf)
        if cnt == 0:
            regime = "TRAIN" if yr <= 2021 else "BLIND OOS"
            print(f"{yr:<6} | {0:<8d} | {'N/A':<10} | {0.0:<+14.2f} | {'N/A':<14} | {regime}")
            yearly_stats.append({"year": yr, "trades": 0, "wr": 0.0, "net_r": 0.0, "pf": 0.0, "regime": regime})
            continue

        w = ydf[ydf["net_r"] > 0]["net_r"].sum()
        l = abs(ydf[ydf["net_r"] <= 0]["net_r"].sum())
        pf = w / l if l > 0 else 99.0
        wr = (ydf["net_r"] > 0).mean() * 100.0
        net = ydf["net_r"].sum()
        regime = "TRAIN" if yr <= 2021 else "BLIND OOS"

        print(f"{yr:<6} | {cnt:<8d} | {wr:<9.1f}% | {net:<+14.2f} | {pf:<14.2f} | {regime}")
        yearly_stats.append({"year": yr, "trades": cnt, "wr": wr, "net_r": net, "pf": pf, "regime": regime})

    # =========================================================================
    # PHASE 4: TRAIN FULL-SAMPLE PRODUCTION BUNDLE (2014-2026)
    # =========================================================================
    print("\n" + "=" * 90)
    print("PHASE 4: TRAINING FULL-SAMPLE PRODUCTION MODEL BUNDLE (303,627 BARS)")
    print("=" * 90)

    # 1. Fit Full M1 on all 303k bars
    prod_m1 = lgb.LGBMClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    prod_m1.fit(X_m1, y_m1)
    prod_p_m1 = prod_m1.predict_proba(X_m1)[:, 1]
    prod_m1_conv = np.abs(prod_p_m1 - 0.50)

    # 2. Build full M3 features
    prod_X_m3 = np.column_stack([prod_p_m1, prod_m1_conv, df[m3_aux_features].values])

    # 3. Fit Full M3 on all 303k bars
    prod_m3 = lgb.LGBMClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.03, num_leaves=8,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1
    )
    prod_m3.fit(prod_X_m3, target_m3_aligned)

    prod_bundle = {
        "symbol": "USDCAD",
        "timeframe": "M15",
        "champion_name": "M1-T3_M3-T2",
        "m1_model": prod_m1,
        "m3_model": prod_m3,
        "m1_features": m1_features,
        "m3_features": m3_features,
        "m3_aux_features": m3_aux_features,
        "m3_threshold": m3_thresh,
        "base_lot": 0.20,
        "sl_mult": 1.5,
        "tp_mult": 2.5,
        "max_hold_bars": 16,
        "session_start_utc": 12,
        "session_end_utc": 17,
        "metadata": {
            "trained_bars": N,
            "trained_date": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "oos_auc_m1": auc_te_m1,
            "oos_auc_m3": auc_te_m3,
            "oos_pf": oos_pf,
            "oos_win_rate": oos_wr,
            "oos_net_r": oos_net,
            "full_12y_net_r": total_net,
            "full_12y_pf": pf_total
        }
    }

    bundle_path = PROJECT_ROOT / "models" / "live" / "USDCAD_M15_M1T3_M3T2_bundle.joblib"
    joblib.dump(prod_bundle, bundle_path)
    print(f"Production model bundle saved to: {bundle_path}")

    # =========================================================================
    # PHASE 5: VISUAL DASHBOARD GENERATION
    # =========================================================================
    print("\n" + "=" * 90)
    print("PHASE 5: GENERATING DETAILED RESEARCH DASHBOARD")
    print("=" * 90)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    fig.patch.set_facecolor('#0B0E14')

    for ax_row in axes:
        for ax in ax_row:
            ax.set_facecolor('#111622')
            ax.tick_params(colors='#A0AEC0', labelsize=10)
            for spine in ax.spines.values():
                spine.set_color('#2D3748')

    # Panel 1: Cumulative Equity Curve with Train/OOS Boundary
    ax1 = axes[0, 0]
    tdf_sorted = tdf.sort_values("entry_time").reset_index(drop=True)
    tdf_sorted["cum_r"] = tdf_sorted["net_r"].cumsum()
    ax1.plot(tdf_sorted["entry_time"], tdf_sorted["cum_r"], color='#00E676', linewidth=2.5, label=f"Champion Net Alpha (+{total_net:.1f} R, PF {pf_total:.2f})")
    
    # Mark OOS Boundary (2022-01-01)
    split_dt = pd.to_datetime("2022-01-01", utc=True)
    ax1.axvline(split_dt, color='#FFD700', linestyle='--', linewidth=1.8, label="Blind OOS Split (2022)")
    ax1.fill_between(tdf_sorted["entry_time"], 0, tdf_sorted["cum_r"], alpha=0.15, color='#00E676')
    ax1.set_title("M1-T3 + M3-T2: 12-Year Cumulative Alpha Curve (2014-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel("Cumulative Alpha (R)", color='#A0AEC0', fontsize=10)
    ax1.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax1.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    # Panel 2: Feature Importance Bar Chart (M1 & M3)
    ax2 = axes[0, 1]
    y_pos = np.arange(len(m3_importance))
    ax2.barh(y_pos, m3_importance["Gain_Pct"], color='#00E5FF', alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m3_importance["Feature"], color='#E2E8F0', fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative Information Gain (%)", color='#A0AEC0', fontsize=10)
    ax2.set_title("M3-T2 Meta-Confluence: Feature Gain Importance (%)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax2.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for i, v in enumerate(m3_importance["Gain_Pct"]):
        ax2.text(v + 0.5, i, f"{v:.1f}%", color='#E2E8F0', va='center', fontsize=9)

    # Panel 3: Annual Net Alpha Bar Chart
    ax3 = axes[1, 0]
    yr_df = pd.DataFrame(yearly_stats)
    colors = ['#00E676' if r >= 0 else '#FF5252' for r in yr_df["net_r"]]
    ax3.bar(yr_df["year"], yr_df["net_r"], color=colors, alpha=0.85, width=0.6)
    ax3.axhline(0, color='#A0AEC0', linestyle='-', linewidth=0.8)
    ax3.axvline(2021.5, color='#FFD700', linestyle='--', linewidth=1.5, label="OOS Boundary")
    ax3.set_title("Annual Net Alpha Distribution (2014-2026)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylabel("Net R-Multiple", color='#A0AEC0', fontsize=10)
    ax3.set_xticks(yr_df["year"])
    ax3.set_xticklabels(yr_df["year"], rotation=45, color='#E2E8F0', fontsize=9)
    ax3.grid(color='#2D3748', linestyle='--', alpha=0.5)
    for idx, row in yr_df.iterrows():
        yval = row["net_r"]
        offset = 0.4 if yval >= 0 else -0.8
        ax3.text(row["year"], yval + offset, f"{yval:+.1f}", ha='center', color='#FFFFFF', fontsize=8, fontweight='bold')

    # Panel 4: Rolling Drawdown Curve
    ax4 = axes[1, 1]
    running_max = tdf_sorted["cum_r"].cummax()
    drawdown = running_max - tdf_sorted["cum_r"]
    ax4.fill_between(tdf_sorted["entry_time"], 0, -drawdown, color='#FF5252', alpha=0.4)
    ax4.plot(tdf_sorted["entry_time"], -drawdown, color='#FF5252', linewidth=1.8, label=f"Max DD: -{max_dd:.1f} R")
    ax4.axvline(split_dt, color='#FFD700', linestyle='--', linewidth=1.5, label="OOS Split")
    ax4.set_title("System Drawdown Profile (R-Multiples)", color='#FFFFFF', fontsize=12, fontweight='bold', pad=10)
    ax4.set_ylabel("Underwater Drawdown (R)", color='#A0AEC0', fontsize=10)
    ax4.grid(color='#2D3748', linestyle='--', alpha=0.5)
    ax4.legend(facecolor='#1A202C', edgecolor='#4A5568', labelcolor='#E2E8F0', fontsize=9)

    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "usdcad_m1t3_m3t2_audit.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Audit chart saved to: {chart_path}")

    # Copy to brain artifact directory
    brain_chart = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\usdcad_m1t3_m3t2_audit.png")
    import shutil
    shutil.copy(chart_path, brain_chart)
    print(f"Copied audit chart to brain artifact: {brain_chart}")

if __name__ == "__main__":
    main()
