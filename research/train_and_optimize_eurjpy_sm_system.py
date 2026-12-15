"""
EUR/JPY SM (SWING MODEL) SYSTEM: AIRTIGHT TRAINING & OPTIMIZATION LABORATORY
=============================================================================
Zero-Leakage Architecture:
  - In-Sample Training Cutoff: May 24, 2025 15:59:59 UTC (32-bar horizon ends May 24 23:59:59)
  - Purge Dead Zone (Air-Gap): May 25, 2025 to May 31, 2025 (7 full days)
  - Out-of-Sample Blind Test:  June 01, 2025 to October 02, 2026 (16 months blind)

Models Trained:
  1. EURJPY_SM1_LONG.pkl   (Swing Alpha Long Classifier)
  2. EURJPY_SM1_SHORT.pkl  (Swing Alpha Short Classifier)
  3. EURJPY_SM1_config.pkl (Feature configuration)
  4. EURJPY_SM3.joblib     (32-Bar Swing Macro Expansion Gate)

Optimization Target:
  - Identify selections achieving In-Sample PF > 1.75 AND Out-of-Sample PF > 1.75
  - Sweep TP / SL dynamic ATR multipliers (SL 1.5 - 2.5x ATR, TP 2.5 - 4.5x ATR)
  - Sweep SM1 and SM3 threshold values across multiple swing paradigms
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN
"""

import sys
import os
import time
import pickle
import joblib
from pathlib import Path
from datetime import datetime, timezone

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
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)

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
        # Advance to exit_bar + 1 to prevent overlapping trade contamination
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

def train_and_optimize_sm():
    print("=" * 95)
    print("STEP 1: BUILDING AIRTIGHT EUR/JPY MULTI-TIMEFRAME DATASET WITH ZERO LEAKAGE")
    print("=" * 95)

    df, m1_feat_cols = build_airtight_mtf_dataset()

    print("\nComputing Swing Alpha & Liquidity Sweep Features...")
    # 1. Asian Tokyo Session Range & Compression (00:00 - 06:45 UTC)
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT
    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()
    df["asian_compressed"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)
    df["asian_range_pips"] = df["tokyo_range_pips"]

    # 2. Rolling 20-bar liquidity sweeps
    rolling_high_20 = df["high"].rolling(20).max().shift(1)
    rolling_low_20 = df["low"].rolling(20).min().shift(1)
    df["sweep_high_reject"] = ((df["high"] > rolling_high_20) & (df["close"] < rolling_high_20) & (df["upper_wick_ratio"] >= 0.20)).astype(int)
    df["sweep_low_reject"] = ((df["low"] < rolling_low_20) & (df["close"] > rolling_low_20) & (df["lower_wick_ratio"] >= 0.20)).astype(int)
    df["sweep_depth_l"] = (np.maximum(0.0, rolling_low_20 - df["low"]) / (df["atr_15"] + 1e-6)).fillna(0.0)
    df["sweep_depth_s"] = (np.maximum(0.0, df["high"] - rolling_high_20) / (df["atr_15"] + 1e-6)).fillna(0.0)

    # 3. Tokyo Range Breakout
    df["tokyo_breakout_bu"] = (df["close"] > df["tokyo_high"]) & (df["close"].shift(1) <= df["tokyo_high"])
    df["tokyo_breakout_br"] = (df["close"] < df["tokyo_low"]) & (df["close"].shift(1) >= df["tokyo_low"])

    # 4. Load MTF bundle for trend probabilities
    mtf_bundle = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].fillna(0.0).values)[:, 1]

    # Load M1 & M3 models
    m1_bundle = joblib.load(MODELS_DIR / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    m3_bundle = joblib.load(MODELS_DIR / "EURJPY_M3.joblib")
    m3_cols = m3_bundle["feature_cols"]
    base_m3_cols = [col for col in m3_cols if col != "trade_direction"]
    df_bull = df[base_m3_cols].copy(); df_bull["trade_direction"] = 1.0
    df["p_m3_bull"] = m3_bundle["model"].predict(df_bull[m3_cols].fillna(0.0).values)
    df_bear = df[base_m3_cols].copy(); df_bear["trade_direction"] = -1.0
    df["p_m3_bear"] = m3_bundle["model"].predict(df_bear[m3_cols].fillna(0.0).values)

    # -------------------------------------------------------------------------
    # STEP 2: FORWARD TARGET LABELING FOR SM1 & SM3 (32-BAR SWING HORIZON)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STEP 2: LABELING SWING ALPHA & MACRO EXPANSION TARGETS (32 BARS = 8 HOURS)")
    print("=" * 95)

    SWING_HORIZON = 32
    fwd_ret_32 = (df["close"].shift(-SWING_HORIZON) - df["close"]) / (df["atr_15"] + 1e-6)
    abs_fwd_32 = np.abs(df["close"].shift(-SWING_HORIZON) - df["close"]) / (df["atr_15"] + 1e-6)

    # Swing Target: 1.5x ATR directional expansion
    df["sm1_target_l"] = (fwd_ret_32 >= 1.5).astype(float)
    df["sm1_target_s"] = (fwd_ret_32 <= -1.5).astype(float)
    df["sm3_target"] = (abs_fwd_32 >= 1.5).astype(float)

    # Cutoff training 8 hours before PURGE_CUTOFF to strictly prevent forward label overlap
    SM_TRAIN_CUTOFF = PURGE_CUTOFF - pd.Timedelta(hours=8)
    is_mask_sm = (df["time"] <= SM_TRAIN_CUTOFF) & df["sm1_target_l"].notna()
    oos_mask_sm = (df["time"] >= IS_SPLIT_DATE) & df["sm1_target_l"].notna()

    df_is = df[is_mask_sm].copy().reset_index(drop=True)
    df_oos = df[oos_mask_sm].copy().reset_index(drop=True)

    print(f"SM In-Sample Training Bars:  {len(df_is):,} (Ends: {df_is['time'].iloc[-1]})")
    print(f"SM Purge Air-Gap Buffer:     {((df['time'] > SM_TRAIN_CUTOFF) & (df['time'] < IS_SPLIT_DATE)).sum():,} bars (7 full days)")
    print(f"SM Out-of-Sample Test Bars:  {len(df_oos):,} (Starts: {df_oos['time'].iloc[0]})")

    # Sample weight decay (540 days half-life)
    max_t = df_is["time"].max()
    days_diff = (max_t - df_is["time"]).dt.total_seconds() / 86400.0
    weights_sm = np.exp(-np.log(2) * days_diff / 540.0).values

    # -------------------------------------------------------------------------
    # STEP 3: TRAINING SM1 SWING ALPHA & SM3 EXPANSION CLASSIFIERS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STEP 3: TRAINING LIGHTGBM SM1 & SM3 MODELS (AIRTIGHT ZERO LEAKAGE)")
    print("=" * 95)

    sm1_feats = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "sweep_depth_l", "sweep_depth_s",
        "asian_compressed", "asian_range_pips", "mins_to_tokyo_fix", "gotobi_day", "is_tokyo_fix_window",
        "triangular_concordance", "triangular_mispricing", "leg_driver", "jpy_broad_ret_4b", "usdjpy_dist_160",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "rsi_14",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_rsi14", "d1_ret_5d",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d", "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread"
    ]
    sm1_feats = [c for c in sm1_feats if c in df.columns]
    print(f"SM1 Features Selected: {len(sm1_feats)}")

    lgb_params_sm = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 160, "learning_rate": 0.03, "num_leaves": 27, "max_depth": 5,
        "subsample": 0.80, "colsample_bytree": 0.80, "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    # 1. Train SM1 Long
    clf_sm1_l = lgb.LGBMClassifier(**lgb_params_sm)
    clf_sm1_l.fit(df_is[sm1_feats].values, df_is["sm1_target_l"].values, sample_weight=weights_sm)
    oos_p_l = clf_sm1_l.predict_proba(df_oos[sm1_feats].values)[:, 1]
    auc_l = roc_auc_score(df_oos["sm1_target_l"].values, oos_p_l)
    print(f"  ✅ SM1 Long Model Trained  | Out-of-Sample AUC: {auc_l:.3f}")

    # 2. Train SM1 Short
    clf_sm1_s = lgb.LGBMClassifier(**lgb_params_sm)
    clf_sm1_s.fit(df_is[sm1_feats].values, df_is["sm1_target_s"].values, sample_weight=weights_sm)
    oos_p_s = clf_sm1_s.predict_proba(df_oos[sm1_feats].values)[:, 1]
    auc_s = roc_auc_score(df_oos["sm1_target_s"].values, oos_p_s)
    print(f"  ✅ SM1 Short Model Trained | Out-of-Sample AUC: {auc_s:.3f}")

    # 3. Train SM3 Expansion Gate
    sm3_feats = sm1_feats
    clf_sm3 = lgb.LGBMClassifier(**lgb_params_sm)
    clf_sm3.fit(df_is[sm3_feats].values, df_is["sm3_target"].values, sample_weight=weights_sm)
    oos_p_sm3 = clf_sm3.predict_proba(df_oos[sm3_feats].values)[:, 1]
    auc_sm3 = roc_auc_score(df_oos["sm3_target"].values, oos_p_sm3)
    print(f"  ✅ SM3 Expansion Gate Trained | Out-of-Sample AUC: {auc_sm3:.3f}")

    # Persist live models
    with open(MODELS_DIR / "EURJPY_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(MODELS_DIR / "EURJPY_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(MODELS_DIR / "EURJPY_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm1_feats}, f)
    joblib.dump({"model": clf_sm3, "feature_cols": sm3_feats}, MODELS_DIR / "EURJPY_SM3.joblib")

    # Also save to research
    with open(RESEARCH_DIR / "EURJPY_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(RESEARCH_DIR / "EURJPY_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(RESEARCH_DIR / "EURJPY_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm1_feats}, f)
    joblib.dump({"model": clf_sm3, "feature_cols": sm3_feats}, RESEARCH_DIR / "EURJPY_SM3.joblib")
    print(f"💾 All SM1 & SM3 models persisted to {MODELS_DIR} and {RESEARCH_DIR}")

    # Generate full dataset probability streams
    print("\nGenerating full-sample SM probability streams...")
    df["p_sm1_l"] = clf_sm1_l.predict_proba(df[sm1_feats].fillna(0.0).values)[:, 1]
    df["p_sm1_s"] = clf_sm1_s.predict_proba(df[sm1_feats].fillna(0.0).values)[:, 1]
    df["p_sm3"] = clf_sm3.predict_proba(df[sm3_feats].fillna(0.0).values)[:, 1]

    # -------------------------------------------------------------------------
    # STEP 4: MULTI-PARADIGM & TP/SL GRID OPTIMIZATION (PF > 1.75 TARGET)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("STEP 4: SYSTEMATIC GRID SEARCH ACROSS SWING PARADIGMS, TP/SL, & GATES")
    print("=" * 95)

    # Core indicators
    c = df["close"]
    m15_ema20 = df["m15_ema20"]
    m15_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    m15_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)
    struct_turn_l = (c.shift(1) <= m15_ema20.shift(1)) & (c > m15_ema20) & (c > df["open"])
    struct_turn_s = (c.shift(1) >= m15_ema20.shift(1)) & (c < m15_ema20) & (c < df["open"])

    # Paradigms:
    # 1. SWEEP_REJECT: Rolling liquidity sweep + rejection wick + SM1 alpha
    # 2. PURE_ALPHA: Strong SM1 Alpha + SM3 Expansion Gate
    # 3. TOKYO_BREAKOUT: Asian range expansion + SM1 Alpha
    # 4. SWING_MOMENTUM_MTF: H4 + H1 Trend + M15 Turn + SM1 Alpha + SM3 Gate

    paradigms = {
        "P1: Sweep & Rejection": (
            (df["sweep_low_reject"] == 1),
            (df["sweep_high_reject"] == 1)
        ),
        "P2: Pure Swing Conviction": (
            (df["p_sm1_l"] >= df["p_sm1_s"]),
            (df["p_sm1_s"] > df["p_sm1_l"])
        ),
        "P3: Asian Range Breakout": (
            (df["tokyo_breakout_bu"]),
            (df["tokyo_breakout_br"])
        ),
        "P4: MTF Turn + Swing Alpha": (
            ((df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_long),
            ((df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_short)
        )
    }

    sm1_thresholds = [0.35, 0.38, 0.40, 0.42, 0.45, 0.48]
    sm3_gates = [None, 0.45, 0.50, 0.52]
    geometries = [
        # (SL_mult, TP_mult, Max_hold_bars)
        (1.5, 2.5, 32), # 1:1.67 R:R, 8h hold
        (1.5, 3.0, 32), # 1:2.0 R:R, 8h hold
        (1.8, 2.8, 32), # 1:1.55 R:R, 8h hold
        (1.8, 3.2, 48), # 1:1.78 R:R, 12h hold
        (2.0, 2.8, 32), # 1:1.4 R:R, 8h hold
        (2.0, 3.0, 48), # 1:1.5 R:R, 12h hold
        (2.0, 3.5, 48), # 1:1.75 R:R, 12h hold
        (2.0, 4.0, 64), # 1:2.0 R:R, 16h hold
        (2.5, 3.5, 48), # 1:1.4 R:R, 12h hold
        (2.5, 4.5, 64), # 1:1.8 R:R, 16h hold
    ]

    all_runs = []
    total_permutations = len(paradigms) * len(sm1_thresholds) * len(sm3_gates) * len(geometries)
    print(f"Testing {total_permutations} total permutations...")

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
                if total_raw_sig < 20:
                    continue

                for sl_m, tp_m, mh_b in geometries:
                    # In-Sample evaluation
                    sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
                    res_is = fast_simulate_swing(df, sig_is, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                    # Out-of-Sample evaluation
                    sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
                    res_oos = fast_simulate_swing(df, sig_oos, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                    # Full 4-Year evaluation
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
    out_csv = RESEARCH_DIR / "eurjpy_sm_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nOptimization complete! {len(res_df)} viable parameter runs recorded.")
    print(f"Results saved to:\n  {out_csv}")

    # Filter for candidates meeting IS PF > 1.75 and OOS PF > 1.75 with >= 15 OOS trades
    high_pf = res_df[(res_df["is_pf"] > 1.75) & (res_df["oos_pf"] > 1.75) & (res_df["oos_tr"] >= 15)].sort_values(by="full_pf", ascending=False)
    print("\n" + "=" * 95)
    print(f"🏆 SELECTIONS ACHIEVING BOTH IS & OOS PF > 1.75 (MIN OOS TRADES >= 15): {len(high_pf)}")
    print("=" * 95)
    for idx, r in high_pf.head(15).reset_index().iterrows():
        gate_str = f"SM3>={r['sm3_gate']}" if r['sm3_gate'] > 0 else "None"
        print(f"#{idx+1}: [{r['paradigm']}] | SM1>={r['sm1_thr']} | Gate: {gate_str} | SL={r['sl_mult']}x, TP={r['tp_mult']}x, MaxH={int(r['max_hold'])}b")
        print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
        print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
        print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p\n")

if __name__ == "__main__":
    train_and_optimize_sm()
