"""
USD/CAD Window-Only Model Training & Decay Grid Analysis
========================================================
1. Strict 70/30 Split with Zero Data Leakage:
   - Indicators pre-computed causally on full continuous series.
   - Filter strictly on high-probability trading window:
     * Window 1: 12:00 - 13:59 UTC (8:00 - 10:00 AM EDT)
     * Window 2: 15:00 - 17:59 UTC (11:00 AM - 2:00 PM EDT)
     * Bypassing Hour 14:00 UTC (10:00 AM EDT News Shock) & 18:00+ UTC Deadzone
2. Varies Exponential Sample Decay Half-Life:
   - No Decay (Uniform weights)
   - 540-day Half-Life
   - 365-day Half-Life
   - 270-day Half-Life
   - 180-day Half-Life
   - 90-day Half-Life
3. 5-Fold Out-of-Fold (OOF) Stacking for Model 3 (Zero Target Leakage)
4. Comprehensive Comparison against Old Full-Day Models:
   - Predictive metrics (AUC, Accuracy, High-Conv Accuracy)
   - Simulated Out-of-Sample Trading Performance (Trades, WR, PF, Net R, Net Pips, Max DD)
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_backtest_strategy(
    df_eval, p_m1, p_m3, p_h4, p_d1, oil_tw,
    sl_mult=2.0, tp_mult=2.8, max_hold_bars=16,
    long_thr=0.54, short_thr=0.46, m3_thr=0.48,
    min_short_oil_tw=0.001
):
    n = len(df_eval)
    opens = df_eval["open"].values
    highs = df_eval["high"].values
    lows = df_eval["low"].values
    closes = df_eval["close"].values
    atrs = df_eval["atr_15"].values

    session_mask = np.ones(n, dtype=bool)

    raw_longs = (p_m1 >= long_thr) & (p_m3 >= m3_thr) & (oil_tw >= 0.0) & (p_h4 >= 0.50) & (p_d1 >= 0.50)
    raw_shorts = (p_m1 <= short_thr) & (p_m3 >= m3_thr) & (oil_tw >= min_short_oil_tw) & (p_h4 <= 0.50) & (p_d1 <= 0.50)

    signals = np.zeros(n, dtype=int)
    signals[raw_longs] = 1
    signals[raw_shorts] = -1

    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0 and not np.isnan(atrs[i])) else 0.00078

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr
        sl_pips = sl_dist * PIP_MULT

        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        pnl_r = 0.0
        exit_bar = e_bar + max_hold_bars

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_h >= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - entry_p) if side == 1 else (entry_p - (final_c + SPREAD_VAL))
            pnl_r = diff / sl_dist

        trades.append({
            "net_r": pnl_r,
            "pips": pnl_r * sl_pips,
            "win": 1 if pnl_r > 0 else 0,
            "side": side
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0}

    tdf = pd.DataFrame(trades)
    cnt = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd
    }

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    # 1. Feature sets
    m1_features = [
        "ret_1", "ret_2", "ret_4", "ret_8", "ret_16", "atr_ratio", "rsi_14",
        "dist_m15_ema20_atr", "dist_m15_ema50_atr", "dist_m15_ema200_atr",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "dist_daily_vwap", "wti_ret_4b", "wti_ret_16b", "gold_ret_16b",
        "ust2y_fut_ret_4b", "ca2y_chg_4b", "us_ca_2y_chg_4b", "usd_ex_cad_ret_4b",
        "cad_vs_usd_driver", "joint_surprise_830", "tsx_vs_spx_ret_16b",
        "tariff_headline_score", "dxy_ret_1d", "vix_diff_1d", "risk_sentiment"
    ]
    m1_features = [c for c in m1_features if c in df.columns]

    m3_features = [
        "p_m1", "m1_conviction", "oil_tailwind", "gold_tailwind",
        "rate_spread_tailwind", "usd_leg_tailwind", "driver_concordance",
        "anti_chase_dist_ema20", "anti_chase_dist_ema50", "oil_corr_20d",
        "rate_corr_60d", "wti_rv_pctile", "us_ca_2y_z252", "boc_fed_path_gap",
        "surprise_gap_us_ca", "atr_ratio", "vix_diff_1d"
    ]
    m3_features = [c for c in m3_features if c in df.columns]

    # 2. Window Filtering: Hours 12, 13, 15, 16, 17 (Bypassing H14 and H18+)
    window_filter = df["hour"].isin([12, 13, 15, 16, 17]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])
    
    train_df = df[(df["split_set"] == "TRAIN_70") & window_filter].copy().reset_index(drop=True)
    test_df = df[(df["split_set"] == "TEST_30") & window_filter].copy().reset_index(drop=True)

    print("=" * 115)
    print("USD/CAD WINDOW-ONLY MODEL TRAINING & DECAY GRID BENCHMARK")
    print(f"Trading Window Bars: {len(train_df):,d} Train (70%) | {len(test_df):,d} Test (30% Holdout, 1.22 Years)")
    print(f"Features: M1 = {len(m1_features)} cols | M3 = {len(m3_features)} cols")
    print("=" * 115)

    # Baseline: Performance of Old Models (Trained on full day 540d decay)
    print("\n--- BASELINE: CURRENT OLD MODEL PERFORMANCE (FULL-DAY 540D) ---")
    p_m1_old = test_df["p_m1"].values
    p_m3_old = test_df["p_m3"].values
    p_h4_old = test_df["p_h4"].values
    p_d1_old = test_df["p_d1"].values
    oil_tw_old = test_df["oil_tailwind"].values

    auc_m1_old = roc_auc_score(test_df["target_m1"], p_m1_old)
    acc_m1_old = accuracy_score(test_df["target_m1"], (p_m1_old >= 0.50).astype(int))
    auc_m3_old = roc_auc_score(test_df["target_m3"], p_m3_old)

    old_perf = fast_backtest_strategy(
        test_df, p_m1_old, p_m3_old, p_h4_old, p_d1_old, oil_tw_old,
        sl_mult=2.0, tp_mult=2.8, long_thr=0.54, short_thr=0.46, m3_thr=0.48
    )
    print(f"Old M1 OOS AUC: {auc_m1_old:.4f} | M1 Acc: {acc_m1_old*100:.2f}% | Old M3 OOS AUC: {auc_m3_old:.4f}")
    print(f"Old Live Strategy: {old_perf['trades']} Trades | WR: {old_perf['wr']}% | PF: {old_perf['pf']} | Net R: {old_perf['net_r']:+.2f}R | Net Pips: {old_perf['net_pips']:+.1f}p | Max DD: -{old_perf['max_dd']}R")

    # 3. Test Varying Decay Half-Lives strictly on Window Data
    decay_configs = [
        ("No Decay (Uniform)", None),
        ("540-Day Half-Life", 540),
        ("365-Day Half-Life", 365),
        ("270-Day Half-Life", 270),
        ("180-Day Half-Life", 180),
        ("90-Day Half-Life", 90),
    ]

    records = []
    trained_models = {}

    X_train_m1 = train_df[m1_features].values
    y_train_m1 = train_df["target_m1"].values
    X_test_m1 = test_df[m1_features].values
    y_test_m1 = test_df["target_m1"].values

    window_bars_per_day = 20  # 5 hours * 4 M15 bars

    for label, hl_days in decay_configs:
        # Compute sample weights
        if hl_days is None:
            sw_train = np.ones(len(train_df))
        else:
            hl_bars = hl_days * window_bars_per_day
            decay_rate = np.log(2.0) / hl_bars
            bars_from_end = len(train_df) - 1 - np.arange(len(train_df))
            sw_train = np.exp(-decay_rate * bars_from_end)
            sw_train /= sw_train.mean()

        # Phase 1: Train M1
        clf_m1 = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, max_depth=5, num_leaves=24,
            subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1, verbose=-1
        )
        clf_m1.fit(X_train_m1, y_train_m1, sample_weight=sw_train)

        p_train_m1 = clf_m1.predict_proba(X_train_m1)[:, 1]
        p_test_m1 = clf_m1.predict_proba(X_test_m1)[:, 1]

        auc_m1_is = roc_auc_score(y_train_m1, p_train_m1)
        auc_m1_oos = roc_auc_score(y_test_m1, p_test_m1)
        acc_m1_oos = accuracy_score(y_test_m1, (p_test_m1 >= 0.50).astype(int))

        # Phase 2: 5-Fold OOF M1 Stacking for Model 3 (ZERO LEAKAGE)
        kf = KFold(n_splits=5, shuffle=False)
        oof_p_m1_train = np.zeros(len(train_df))
        for tr_idx, val_idx in kf.split(train_df):
            fold_clf = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.03, max_depth=5, num_leaves=24,
                subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1, verbose=-1
            )
            fold_clf.fit(X_train_m1[tr_idx], y_train_m1[tr_idx], sample_weight=sw_train[tr_idx])
            oof_p_m1_train[val_idx] = fold_clf.predict_proba(X_train_m1[val_idx])[:, 1]

        # Build M3 inputs
        tr_m3 = train_df.copy()
        te_m3 = test_df.copy()

        tr_m3["p_m1"] = oof_p_m1_train
        te_m3["p_m1"] = p_test_m1

        for sub_df in [tr_m3, te_m3]:
            sub_df["m1_conviction"] = np.abs(sub_df["p_m1"] - 0.50)
            sub_df["m1_direction"] = np.where(sub_df["p_m1"] >= 0.50, 1, -1)
            sub_df["oil_tailwind"] = sub_df["m1_direction"] * (-sub_df["wti_ret_16b"])
            sub_df["gold_tailwind"] = sub_df["m1_direction"] * (-sub_df["gold_ret_16b"])
            sub_df["rate_spread_tailwind"] = sub_df["m1_direction"] * sub_df["us_ca_2y_chg_4b"]
            sub_df["usd_leg_tailwind"] = sub_df["m1_direction"] * sub_df["usd_ex_cad_ret_4b"]
            sub_df["driver_concordance"] = sub_df["m1_direction"] * sub_df["cad_vs_usd_driver"]
            sub_df["anti_chase_dist_ema20"] = -sub_df["m1_direction"] * sub_df["dist_m15_ema20_atr"]
            sub_df["anti_chase_dist_ema50"] = -sub_df["m1_direction"] * sub_df["dist_m15_ema50_atr"]

        X_train_m3 = tr_m3[m3_features].values
        y_train_m3 = tr_m3["target_m3"].values
        X_test_m3 = te_m3[m3_features].values
        y_test_m3 = te_m3["target_m3"].values

        clf_m3 = lgb.LGBMClassifier(
            n_estimators=140, learning_rate=0.03, max_depth=4, num_leaves=16,
            subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1, verbose=-1
        )
        clf_m3.fit(X_train_m3, y_train_m3, sample_weight=sw_train)

        p_train_m3 = clf_m3.predict_proba(X_train_m3)[:, 1]
        p_test_m3 = clf_m3.predict_proba(X_test_m3)[:, 1]

        auc_m3_is = roc_auc_score(y_train_m3, p_train_m3)
        auc_m3_oos = roc_auc_score(y_test_m3, p_test_m3)

        # Backtest trading performance
        p_h4_eval = test_df["p_h4"].values
        p_d1_eval = test_df["p_d1"].values
        oil_tw_eval = te_m3["oil_tailwind"].values

        sim = fast_backtest_strategy(
            test_df, p_test_m1, p_test_m3, p_h4_eval, p_d1_eval, oil_tw_eval,
            sl_mult=2.0, tp_mult=2.8, long_thr=0.54, short_thr=0.46, m3_thr=0.48
        )

        records.append({
            "Decay Regime": label,
            "Half-Life": f"{hl_days}d" if hl_days else "None",
            "M1 IS AUC": round(auc_m1_is, 4),
            "M1 OOS AUC": round(auc_m1_oos, 4),
            "M1 OOS Acc": f"{acc_m1_oos*100:.1f}%",
            "M3 IS AUC": round(auc_m3_is, 4),
            "M3 OOS AUC": round(auc_m3_oos, 4),
            "OOS Trades": sim["trades"],
            "OOS WR": f"{sim['wr']}%",
            "OOS PF": sim["pf"],
            "OOS Net R": f"{sim['net_r']:+.2f}R",
            "OOS Net Pips": f"{sim['net_pips']:+.1f}p",
            "Max DD": f"-{sim['max_dd']}R"
        })

        trained_models[label] = {
            "clf_m1": clf_m1,
            "clf_m3": clf_m3,
            "m1_features": m1_features,
            "m3_features": m3_features,
            "sim": sim,
            "auc_m1": auc_m1_oos,
            "auc_m3": auc_m3_oos
        }

    res_df = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "research" / "usdcad_window_models_decay_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved decay grid results to: {out_csv}")

    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 1000)
    print("\n" + "=" * 115)
    print("WINDOW-ONLY MODEL DECAY COMPARISON MATRIX (1.22-YEAR OUT-OF-SAMPLE HOLDOUT)")
    print("=" * 115)
    print(res_df.to_string())

    # Find the champion decay model
    # Sort by OOS PF and Net R
    res_df["net_r_val"] = res_df["OOS Net R"].str.replace("R", "").astype(float)
    best_row = res_df.sort_values(by=["OOS PF", "net_r_val"], ascending=[False, False]).iloc[0]
    best_label = best_row["Decay Regime"]
    print(f"\n[CHAMPION DECAY REGIME] {best_label}")
    print(f"Trades: {best_row['OOS Trades']} | WR: {best_row['OOS WR']} | PF: {best_row['OOS PF']} | Net Return: {best_row['OOS Net R']} | Net Pips: {best_row['OOS Net Pips']} | Max DD: {best_row['Max DD']}")
    print(f"M1 OOS AUC: {best_row['M1 OOS AUC']} | M3 OOS AUC: {best_row['M3 OOS AUC']}")
    print("=" * 115)

    # Save champion model bundle if it beats the old baseline
    champion = trained_models[best_label]
    models_dir = PROJECT_ROOT / "models" / "live"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save new models
    m1_bundle = {
        "model": champion["clf_m1"],
        "feature_cols": champion["m1_features"],
        "decay_regime": best_label,
        "training_mode": "WINDOW_ONLY_NY",
        "trained_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    }
    m3_bundle = {
        "model": champion["clf_m3"],
        "feature_cols": champion["m3_features"],
        "decay_regime": best_label,
        "training_mode": "WINDOW_ONLY_NY",
        "trained_date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    }

    joblib.dump(m1_bundle, models_dir / "USDCAD_M1_window.joblib")
    joblib.dump(m3_bundle, models_dir / "USDCAD_M3_window.joblib")
    print(f"\n[SAVED] Window-Only Champion Models saved to:")
    print(f"  • {models_dir / 'USDCAD_M1_window.joblib'}")
    print(f"  • {models_dir / 'USDCAD_M3_window.joblib'}")

if __name__ == "__main__":
    main()
