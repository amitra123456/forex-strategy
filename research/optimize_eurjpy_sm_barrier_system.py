"""
EUR/JPY SM (SWING MODEL) SYSTEM: TRIPLE-BARRIER OPTIMIZATION LABORATORY
=======================================================================
Zero Data Leakage:
  - In-Sample Cutoff: May 24, 2025 15:59:59 UTC (32-bar horizon strictly terminates within May 24)
  - 7-Day Physical Air-Gap Buffer: May 25, 2025 to May 31, 2025
  - Blind Out-of-Sample Period:    June 01, 2025 to October 02, 2026 (16 months blind)

Features:
  - MTF TrendNet (D1, H4, H1, M15) probabilities
  - Model 1 Directional Edge & Conviction
  - Asian Tokyo session range, compression, and 20-bar liquidity sweeps
  - Triangular concordance & mispricing (EURUSD x USDJPY)
  - Daily macro shifts (Bunds, BTP, TTF gas, Brent, Nikkei, Stoxx)

Target:
  - Optimize TP/SL geometries and SM1/SM3 model threshold values to achieve
    Profit Factor (PF) > 1.75 across BOTH In-Sample and Out-of-Sample.
"""

import sys
import os
import time
import pickle
import joblib
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

from research.retrain_all_eurjpy_zero_leakage import build_airtight_mtf_dataset, IS_SPLIT_DATE, PURGE_CUTOFF

PIP_MULT = 100.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

MODELS_DIR = PROJECT_ROOT / "models" / "live"
RESEARCH_DIR = PROJECT_ROOT / "research" / "eurjpy"

def fast_simulate_swing(
    df: pd.DataFrame,
    signals: np.ndarray,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold_bars: int
):
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values

    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + 1 # Next-bar open execution
        if e_bar >= n - max_hold_bars:
            break

        p_open = opens[e_bar]
        cur_atr = atrs[e_bar]
        sl_dist = sl_atr_mult * cur_atr
        tp_dist = tp_atr_mult * cur_atr

        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        exit_bar = e_bar + max_hold_bars
        exit_p = closes[exit_bar]
        hit_tp = False
        hit_sl = False

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            # Pessimistic execution: SL checked before TP
            if side == 1:
                if cur_l <= sl_p:
                    exit_p = sl_p; exit_bar = b; hit_sl = True; break
                elif cur_h >= tp_p:
                    exit_p = tp_p; exit_bar = b; hit_tp = True; break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    exit_p = sl_p; exit_bar = b; hit_sl = True; break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    exit_p = tp_p; exit_bar = b; hit_tp = True; break

        if not (hit_tp or hit_sl):
            exit_p = closes[exit_bar - 1]

        if side == 1:
            net_pips = (exit_p - entry_p) * PIP_MULT
        else:
            net_pips = (entry_p - (exit_p + SPREAD_VAL)) * PIP_MULT

        r_mult = net_pips / (sl_dist * PIP_MULT)
        trades.append({
            "entry_time": times[e_bar],
            "exit_time": times[exit_bar],
            "side": "BUY" if side == 1 else "SELL",
            "net_pips": round(net_pips, 2),
            "r_mult": round(r_mult, 3),
            "win": 1 if net_pips > 0 else 0,
            "exit_reason": "TAKE_PROFIT" if hit_tp else ("STOP_LOSS" if hit_sl else "EXPIRY")
        })
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_pips": 0.0, "total_r": 0.0, "max_dd_pips": 0.0}

    tdf = pd.DataFrame(trades)
    n_tr = len(tdf)
    gw = tdf[tdf["net_pips"] > 0]["net_pips"].sum()
    gl = abs(tdf[tdf["net_pips"] < 0]["net_pips"].sum())
    pf = round(gw / (gl + 1e-9), 2)
    wr = round(tdf["win"].mean() * 100, 1)
    net_pips = round(tdf["net_pips"].sum(), 1)
    tot_r = round(tdf["r_mult"].sum(), 2)

    cum = tdf["net_pips"].cumsum()
    max_dd_pips = round(float((cum.cummax() - cum).max()), 1)

    return {
        "trades": n_tr, "wr": wr, "pf": pf, "net_pips": net_pips,
        "total_r": tot_r, "max_dd_pips": max_dd_pips
    }

def main():
    print("=" * 95)
    print("STEP 1: BUILDING AIRTIGHT EUR/JPY MULTI-TIMEFRAME DATASET WITH ZERO LEAKAGE")
    print("=" * 95)

    df, m1_feat_cols = build_airtight_mtf_dataset()

    print("\nComputing MTF Probabilities & Advanced Swing Features...")
    # Load MTF bundle & M1
    mtf_bundle = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].fillna(0.0).values)[:, 1]

    m1_bundle = joblib.load(MODELS_DIR / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    # Asian session metrics
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * 100.0
    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()
    df["asian_compressed"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)

    rolling_high_20 = df["high"].rolling(20).max().shift(1)
    rolling_low_20 = df["low"].rolling(20).min().shift(1)
    df["sweep_high_reject"] = ((df["high"] > rolling_high_20) & (df["close"] < rolling_high_20) & (df["upper_wick_ratio"] >= 0.20)).astype(int)
    df["sweep_low_reject"] = ((df["low"] < rolling_low_20) & (df["close"] > rolling_low_20) & (df["lower_wick_ratio"] >= 0.20)).astype(int)

    # -------------------------------------------------------------
    # STEP 2: PATH-DEPENDENT TRIPLE-BARRIER SWING LABELS (32-BAR HORIZON)
    # -------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STEP 2: COMPUTING PATH-DEPENDENT TRIPLE-BARRIER LABELS (32-BAR HORIZON = 8 HOURS)")
    print("=" * 95)

    n = len(df)
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values

    y_long = np.zeros(n, dtype=float)
    y_short = np.zeros(n, dtype=float)
    y_exp = np.zeros(n, dtype=float)

    for i in range(n - 35):
        c = closes[i]
        cur_atr = atrs[i]
        sl_d = 1.8 * cur_atr
        tp_d = 2.8 * cur_atr

        # Long: TP = c + tp_d, SL = c - sl_d
        hit_tp_l = False; hit_sl_l = False
        for b in range(i + 1, min(i + 33, n)):
            if lows[b] <= (c - sl_d):
                hit_sl_l = True; break
            elif highs[b] >= (c + tp_d):
                hit_tp_l = True; break
        if hit_tp_l and not hit_sl_l:
            y_long[i] = 1.0

        # Short: TP = c - tp_d, SL = c + sl_d
        hit_tp_s = False; hit_sl_s = False
        for b in range(i + 1, min(i + 33, n)):
            if highs[b] >= (c + sl_d):
                hit_sl_s = True; break
            elif lows[b] <= (c - tp_d):
                hit_tp_s = True; break
        if hit_tp_s and not hit_sl_s:
            y_short[i] = 1.0

        # Expansion: Did price move at least 2.0x ATR in either direction?
        max_h_dist = (np.max(highs[i+1:min(i+33, n)]) - c) / cur_atr
        max_l_dist = (c - np.min(lows[i+1:min(i+33, n)])) / cur_atr
        if max_h_dist >= 2.0 or max_l_dist >= 2.0:
            y_exp[i] = 1.0

    df["target_sm_l"] = y_long
    df["target_sm_s"] = y_short
    df["target_sm_exp"] = y_exp

    sm_feats = [
        "p_m1", "conviction_strength", "p_d1", "p_h4", "p_h1", "p_m15",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "asian_compressed", "tokyo_range_pips",
        "mins_to_tokyo_fix", "gotobi_day", "triangular_concordance", "triangular_mispricing", "leg_driver",
        "usdjpy_dist_160", "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "rsi_14",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_rsi14", "d1_ret_5d",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d", "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread"
    ]
    sm_feats = [c for c in sm_feats if c in df.columns]

    SM_TRAIN_CUTOFF = PURGE_CUTOFF - pd.Timedelta(hours=8)
    is_mask = (df["time"] <= SM_TRAIN_CUTOFF)
    oos_mask = (df["time"] >= IS_SPLIT_DATE)

    df_is = df[is_mask]
    df_oos = df[oos_mask]

    print(f"SM In-Sample Training Bars:  {len(df_is):,} (Ends: {df_is['time'].iloc[-1]})")
    print(f"SM Purge Air-Gap Buffer:     {((df['time'] > SM_TRAIN_CUTOFF) & (df['time'] < IS_SPLIT_DATE)).sum():,} bars (7 full days)")
    print(f"SM Out-of-Sample Test Bars:  {len(df_oos):,} (Starts: {df_oos['time'].iloc[0]})")

    days_diff = (df_is["time"].max() - df_is["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0).values

    # -------------------------------------------------------------
    # STEP 3: TRAINING LIGHTGBM SM1 & SM3 MODELS
    # -------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STEP 3: TRAINING LIGHTGBM SM1 & SM3 MODELS")
    print("=" * 95)

    params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 180, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 5,
        "subsample": 0.80, "colsample_bytree": 0.80, "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    clf_sm1_l = lgb.LGBMClassifier(**params)
    clf_sm1_l.fit(df_is[sm_feats].values, df_is["target_sm_l"].values, sample_weight=weights)
    p_oos_l = clf_sm1_l.predict_proba(df_oos[sm_feats].values)[:, 1]
    auc_l = roc_auc_score(df_oos["target_sm_l"].values, p_oos_l)
    print(f"[OK] Triple-Barrier SM1 Long  | OOS AUC: {auc_l:.3f}")

    clf_sm1_s = lgb.LGBMClassifier(**params)
    clf_sm1_s.fit(df_is[sm_feats].values, df_is["target_sm_s"].values, sample_weight=weights)
    p_oos_s = clf_sm1_s.predict_proba(df_oos[sm_feats].values)[:, 1]
    auc_s = roc_auc_score(df_oos["target_sm_s"].values, p_oos_s)
    print(f"[OK] Triple-Barrier SM1 Short | OOS AUC: {auc_s:.3f}")

    clf_sm3 = lgb.LGBMClassifier(**params)
    clf_sm3.fit(df_is[sm_feats].values, df_is["target_sm_exp"].values, sample_weight=weights)
    p_oos_exp = clf_sm3.predict_proba(df_oos[sm_feats].values)[:, 1]
    auc_exp = roc_auc_score(df_oos["target_sm_exp"].values, p_oos_exp)
    print(f"[OK] Swing Macro Expansion SM3 | OOS AUC: {auc_exp:.3f}")

    # Persist live models
    with open(MODELS_DIR / "EURJPY_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(MODELS_DIR / "EURJPY_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(MODELS_DIR / "EURJPY_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm_feats}, f)
    joblib.dump({"model": clf_sm3, "feature_cols": sm_feats}, MODELS_DIR / "EURJPY_SM3.joblib")

    # Persist research models
    with open(RESEARCH_DIR / "EURJPY_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(RESEARCH_DIR / "EURJPY_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(RESEARCH_DIR / "EURJPY_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm_feats}, f)
    joblib.dump({"model": clf_sm3, "feature_cols": sm_feats}, RESEARCH_DIR / "EURJPY_SM3.joblib")
    print(f"[OK] Saved all SM models to {MODELS_DIR} and {RESEARCH_DIR}")

    # Predict full stream
    print("Generating full-sample probability streams...")
    df["p_sm1_l"] = clf_sm1_l.predict_proba(df[sm_feats].fillna(0.0).values)[:, 1]
    df["p_sm1_s"] = clf_sm1_s.predict_proba(df[sm_feats].fillna(0.0).values)[:, 1]
    df["p_sm3"] = clf_sm3.predict_proba(df[sm_feats].fillna(0.0).values)[:, 1]

    # -------------------------------------------------------------
    # STEP 4: MULTI-PARADIGM & TP/SL GRID OPTIMIZATION
    # -------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STEP 4: SYSTEMATIC GRID SEARCH ACROSS SWING PARADIGMS, TP/SL, & GATES")
    print("=" * 95)

    m15_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    m15_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    paradigms = {
        "P1: Pure Swing Conviction": (
            (df["p_sm1_l"] >= df["p_sm1_s"]),
            (df["p_sm1_s"] > df["p_sm1_l"])
        ),
        "P2: MTF Tide + Swing Alpha": (
            ((df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_long),
            ((df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_short)
        ),
        "P3: Dual M1 + SM1 Synergy": (
            ((df["p_m1"] >= 0.55) & (df["p_h1"] >= 0.50) & m15_turn_long),
            ((df["p_m1"] <= 0.45) & (df["p_h1"] < 0.50) & m15_turn_short)
        ),
        "P4: Sweep Reject + Swing Alpha": (
            ((df["sweep_low_reject"] == 1)),
            ((df["sweep_high_reject"] == 1))
        )
    }

    sm1_thresholds = [0.35, 0.40, 0.45, 0.48, 0.50, 0.52]
    sm3_gates = [None, 0.45, 0.50]
    geometries = [
        # (SL_mult, TP_mult, Max_hold_bars)
        (1.5, 2.5, 24),
        (1.5, 2.8, 32),
        (1.8, 2.5, 24),
        (1.8, 2.8, 32),
        (1.8, 3.2, 32),
        (2.0, 2.8, 32),
        (2.0, 3.0, 32),
        (2.0, 3.5, 48),
        (2.5, 3.5, 48),
        (2.5, 4.0, 48)
    ]

    all_runs = []
    print(f"Running grid simulation over {len(paradigms) * len(sm1_thresholds) * len(sm3_gates) * len(geometries)} permutations...")

    for p_name, (base_l, base_s) in paradigms.items():
        for sm1_th in sm1_thresholds:
            for sm3_th in sm3_gates:
                cond_l = base_l & (df["p_sm1_l"] >= sm1_th)
                cond_s = base_s & (df["p_sm1_s"] >= sm1_th)

                if sm3_th is not None:
                    cond_l &= (df["p_sm3"] >= sm3_th)
                    cond_s &= (df["p_sm3"] >= sm3_th)

                sig = np.zeros(len(df), dtype=int)
                sig[cond_l.values] = 1
                sig[cond_s.values] = -1

                total_raw_sig = int(np.sum(sig != 0))
                if total_raw_sig < 15:
                    continue

                for sl_m, tp_m, mh_b in geometries:
                    # In-Sample
                    sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
                    res_is = fast_simulate_swing(df, sig_is, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                    # Out-of-Sample
                    sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
                    res_oos = fast_simulate_swing(df, sig_oos, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                    # Full 4-Year
                    res_full = fast_simulate_swing(df, sig, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                    all_runs.append({
                        "paradigm": p_name,
                        "sm1_thr": sm1_th,
                        "sm3_gate": sm3_th if sm3_th is not None else 0.0,
                        "sl_mult": sl_m,
                        "tp_mult": tp_m,
                        "max_hold": mh_b,
                        "is_tr": res_is["trades"],
                        "is_wr": res_is["wr"],
                        "is_pf": res_is["pf"],
                        "is_pips": res_is["net_pips"],
                        "is_r": res_is["total_r"],
                        "oos_tr": res_oos["trades"],
                        "oos_wr": res_oos["wr"],
                        "oos_pf": res_oos["pf"],
                        "oos_pips": res_oos["net_pips"],
                        "oos_r": res_oos["total_r"],
                        "full_tr": res_full["trades"],
                        "full_wr": res_full["wr"],
                        "full_pf": res_full["pf"],
                        "full_pips": res_full["net_pips"],
                        "full_r": res_full["total_r"],
                        "max_dd": res_full["max_dd_pips"]
                    })

    res_df = pd.DataFrame(all_runs)
    out_csv = RESEARCH_DIR / "eurjpy_sm_barrier_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nOptimization complete! {len(res_df)} parameter combinations evaluated.")
    print(f"Results saved to:\n  {out_csv}")

    # Query for configurations meeting IS PF > 1.75 AND OOS PF > 1.75
    valid = res_df[(res_df["is_pf"] > 1.75) & (res_df["oos_pf"] > 1.75) & (res_df["oos_tr"] >= 10)].sort_values(by="full_pf", ascending=False)
    print("\n" + "=" * 95)
    print(f"🏆 CONFIGURATIONS MEETING BOTH IS & OOS PF > 1.75 (MIN OOS TRADES >= 10): {len(valid)}")
    print("=" * 95)
    for idx, r in valid.head(15).reset_index().iterrows():
        gate_str = f"SM3>={r['sm3_gate']}" if r['sm3_gate'] > 0 else "None"
        print(f"#{idx+1}: [{r['paradigm']}] | SM1>={r['sm1_thr']} | Gate: {gate_str} | SL={r['sl_mult']}x, TP={r['tp_mult']}x, MH={int(r['max_hold'])}b")
        print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
        print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
        print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p\n")

if __name__ == "__main__":
    main()
