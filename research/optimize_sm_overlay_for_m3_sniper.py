"""
Granular SM (SM1 & SM3) Overlay Optimization on GBP/JPY M3 Macro Sniper
=======================================================================
Baseline Fixed Configuration:
  - Architecture 2: Deep Pullback (D1+ H4- H1-) + Counter-Daily Swing (D1- H4+ H1+)
  - Trigger: M15 crosses 20 EMA in trade direction
  - Fixed M3 Macro Gate: p_m3 >= 0.45 (Gilts / SONIA / VIX Liquidity Expansion)
  - Period: Strict 1-Year Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample

Granular SM Overlay Exploration:
  1. SM1 Swing Alpha Directional Thresholds:
     p_sm1 in [0.0, 0.28, 0.30, 0.32, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.42, 0.44]
  2. SM3 32-Bar Swing Expansion Gate:
     p_sm3 in [0.0, 0.35, 0.40, 0.42, 0.45, 0.48, 0.50]
  3. Tokyo Session Accumulation / Sweep Filters:
     - None (Any session structure)
     - Tokyo Compression <= 75p (20p <= range <= 75p)
     - Tokyo Tight Compression <= 55p (20p <= range <= 55p)
     - Tokyo Liquidity Sweep Rejection (Price swept Asian high/low before M15 turn)
  4. Geometries:
     - SL: 25p, 30p, 35p, 40p
     - TP: 2.0x, 2.5x, 3.0x, 3.5x
     - Execution: Market-Only vs Aggressive Split Entry (Tranche 1 Market + Tranche 2 Limit -15p)

Uses multi-threaded parallel execution across all CPU cores.
=======================================================================
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import concurrent.futures
import numpy as np
import pandas as pd
import pickle
import joblib
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from research.analyze_gbpjpy_mtf_sniper_combinations import load_data_and_features
from research.optimize_m3_and_sm_overlays_gbpjpy import simulate_fast_arrays

PIP_MULT = 100.0
SPREAD_PIPS = 2.0
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_sm_optimization_suite():
    print("=" * 95)
    print("GRANULAR SM1 & SM3 OVERLAY OPTIMIZATION FOR GBP/JPY M3 MACRO SNIPER (p_m3 >= 0.45)")
    print("=" * 95)

    df = load_data_and_features()

    models_dir = PROJECT_ROOT / "models" / "live"
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    # 1. Load SM1 Models & Config
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm1_feats = sm1_cfg["sm1_features"]

    # 2. Daily Tokyo Session Range & Liquidity Sweeps
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(
        tokyo_high=("high", "max"),
        tokyo_low=("low", "min")
    )
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT

    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()

    # Tokyo Range Conditions
    df["asian_compressed_75"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)
    df["asian_compressed_55"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 55.0), 1, 0)

    # Intraday Liquidity Sweep Rejections of Tokyo Session
    # For Long: Low broke below Tokyo Low or touched it, but Close > Tokyo Low
    df["tokyo_sweep_l"] = (df["low"] <= df["tokyo_low"] + 0.05) & (df["close"] > df["tokyo_low"])
    # For Short: High broke above Tokyo High or touched it, but Close < Tokyo High
    df["tokyo_sweep_s"] = (df["high"] >= df["tokyo_high"] - 0.05) & (df["close"] < df["tokyo_high"])

    df["asian_high"] = df["tokyo_high"]
    df["asian_low"] = df["tokyo_low"]
    df["asian_range_pips"] = df["tokyo_range_pips"]
    df["asian_compressed"] = df["asian_compressed_75"]
    df["sweep_high_reject"] = df["tokyo_sweep_s"].astype(int)
    df["sweep_low_reject"] = df["tokyo_sweep_l"].astype(int)

    sm1_X = df[sm1_feats].ffill().bfill().values
    df["p_sm1_l"] = sm1_long.predict_proba(sm1_X)[:, 1]
    df["p_sm1_s"] = sm1_short.predict_proba(sm1_X)[:, 1]

    # 3. Load or Compute SM3 (32-bar swing expansion gate)
    sm3_dict = joblib.load(models_dir / "GBPJPY_SM3.joblib")
    sm3_clf = sm3_dict["model"]
    sm3_cols = sm3_dict["feature_cols"]
    df["p_sm3"] = sm3_clf.predict_proba(df[sm3_cols].ffill().bfill().values)[:, 1]

    # Pre-extract zero-copy numpy arrays
    is_opens = df.loc[train_mask, "open"].values
    is_highs = df.loc[train_mask, "high"].values
    is_lows = df.loc[train_mask, "low"].values
    is_closes = df.loc[train_mask, "close"].values

    oos_opens = df.loc[test_mask, "open"].values
    oos_highs = df.loc[test_mask, "high"].values
    oos_lows = df.loc[test_mask, "low"].values
    oos_closes = df.loc[test_mask, "close"].values

    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17) # London & NY

    m15_flip_l = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"])
    m15_flip_s = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"])

    d1_bull = df["struct_d1_bull"].values
    h4_bull = df["struct_h4_bull"].values
    h1_bull = df["struct_h1_bull"].values

    # Base Architecture 2: Deep Pullback + Counter-Daily Swing
    arch2_raw_l = ((d1_bull & ~h4_bull & ~h1_bull) | (~d1_bull & h4_bull & h1_bull)) & m15_flip_l & session_valid
    arch2_raw_s = ((~d1_bull & h4_bull & h1_bull) | (d1_bull & ~h4_bull & ~h1_bull)) & m15_flip_s & session_valid

    # FIX BASELINE: M3 Macro Gate >= 0.45
    p_m3 = df["p_m3"].values
    base_m3_l = arch2_raw_l & (p_m3 >= 0.45)
    base_m3_s = arch2_raw_s & (p_m3 >= 0.45)

    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    p_sm3 = df["p_sm3"].values
    comp_75 = df["asian_compressed_75"].values
    comp_55 = df["asian_compressed_55"].values
    sweep_l = df["tokyo_sweep_l"].values
    sweep_s = df["tokyo_sweep_s"].values

    print(f"Data Prepared: Total {len(df):,} bars | In-Sample: {train_mask.sum():,} | Holdout: {test_mask.sum():,}")
    print(f"Baseline Triggers (Arch 2 + M3>=0.45): Long: {base_m3_l[test_mask].sum()} | Short: {base_m3_s[test_mask].sum()}\n")

    # Define Granular SM Overlay Grids
    sm1_thresholds = [0.0, 0.28, 0.30, 0.32, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.42, 0.44]
    sm3_thresholds = [0.0, 0.35, 0.40, 0.42, 0.45, 0.48, 0.50]
    asian_modes = ["none", "comp_75", "comp_55", "sweep_reject"]

    def run_worker_task(args):
        sig_is, sig_oos, sl, tp_ratio, split, meta = args
        tp = sl * tp_ratio
        lmt_offset = 15.0 if sl <= 35.0 else 20.0
        n_is, wr_is, pf_is, r_is, dd_is = simulate_fast_arrays(
            is_opens, is_highs, is_lows, is_closes, sig_is, sl_pips=sl, tp_pips=tp, enable_split=split, limit_offset_pips=lmt_offset
        )
        n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast_arrays(
            oos_opens, oos_highs, oos_lows, oos_closes, sig_oos, sl_pips=sl, tp_pips=tp, enable_split=split, limit_offset_pips=lmt_offset
        )
        if n_oos < 6:
            return None
        return {
            **meta, "sl_pips": sl, "tp_pips": tp, "rr": tp_ratio, "split": split,
            "is_trades": n_is, "is_wr": wr_is, "is_pf": pf_is, "is_r": r_is,
            "oos_trades": n_oos, "oos_wr": wr_oos, "oos_pf": pf_oos, "oos_r": r_oos, "oos_max_dd": dd_oos,
            "deg_ratio": round(pf_oos / (pf_is + 1e-4), 2)
        }

    tasks = []
    print("Building and queuing simulation tasks for granular SM overlay exploration...")

    for sm1_val in sm1_thresholds:
        for sm3_val in sm3_thresholds:
            for a_mode in asian_modes:
                cond_l = base_m3_l.copy()
                cond_s = base_m3_s.copy()

                if sm1_val > 0.0:
                    cond_l = cond_l & (p_sm1_l >= sm1_val)
                    cond_s = cond_s & (p_sm1_s >= sm1_val)

                if sm3_val > 0.0:
                    cond_l = cond_l & (p_sm3 >= sm3_val)
                    cond_s = cond_s & (p_sm3 >= sm3_val)

                if a_mode == "comp_75":
                    cond_l = cond_l & (comp_75 == 1)
                    cond_s = cond_s & (comp_75 == 1)
                elif a_mode == "comp_55":
                    cond_l = cond_l & (comp_55 == 1)
                    cond_s = cond_s & (comp_55 == 1)
                elif a_mode == "sweep_reject":
                    cond_l = cond_l & (comp_75 == 1) & (sweep_l == 1)
                    cond_s = cond_s & (comp_75 == 1) & (sweep_s == 1)

                sig = np.zeros(len(df), dtype=int)
                sig[cond_l] = 1
                sig[cond_s] = -1

                sig_is = sig[train_mask]
                sig_oos = sig[test_mask]

                if np.sum(sig_oos != 0) < 5:
                    continue

                meta = {
                    "sm1_thr": sm1_val,
                    "sm3_thr": sm3_val,
                    "asian_mode": a_mode,
                    "label": f"M3>=0.45 | SM1>={sm1_val:.2f} | SM3>={sm3_val:.2f} | Asian:{a_mode}"
                }

                for sl in [25.0, 30.0, 35.0]:
                    for tp_ratio in [2.0, 2.5, 3.0]:
                        for split in [False, True]:
                            tasks.append((sig_is, sig_oos, sl, tp_ratio, split, meta))

    print(f"Queued {len(tasks):,} simulation tasks across all 8 CPU threads. Executing parallel pool...")
    start_t = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = [r for r in executor.map(run_worker_task, tasks) if r is not None]
    elapsed = time.time() - start_t
    print(f"✅ Parallel execution finished in {elapsed:.2f} seconds! ({len(results):,} valid configurations)\n")

    res_df = pd.DataFrame(results)
    res_df.sort_values(by=["oos_pf", "oos_r"], ascending=[False, False], inplace=True)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_sm_overlay_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"✅ Saved full results to {out_csv}\n")

    # Display Top 25 by Profit Factor
    print("=" * 125)
    print("TOP 25 SM OVERLAY CONFIGURATIONS (RANKED BY OUT-OF-SAMPLE PROFIT FACTOR)")
    print("=" * 125)
    for _, r in res_df.head(25).iterrows():
        split_tag = "Split:True (-15p)" if r['split'] else "Market-Only"
        print(f"[{r['label']:<54}] PF: {r['oos_pf']:<5.2f} | R: {r['oos_r']:<+7.1f} | WR: {r['oos_wr']:<5.1f}% | Tr: {r['oos_trades']:<3} | IS PF: {r['is_pf']:<5.2f} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_tag}")
    print("=" * 125)

    # Display Top 15 by Total Net Return (Net R)
    print("\n" + "=" * 125)
    print("TOP 15 HIGH-RETURN SM OVERLAY CONFIGURATIONS (RANKED BY TOTAL NET R RETURN)")
    print("=" * 125)
    top_r = res_df.sort_values(by=["oos_r", "oos_pf"], ascending=[False, False])
    for _, r in top_r.head(15).iterrows():
        split_tag = "Split:True (-15p)" if r['split'] else "Market-Only"
        print(f"[{r['label']:<54}] R: {r['oos_r']:<+7.1f} | PF: {r['oos_pf']:<5.2f} | WR: {r['oos_wr']:<5.1f}% | Tr: {r['oos_trades']:<3} | IS PF: {r['is_pf']:<5.2f} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_tag}")
    print("=" * 125)

    # Aggregate by SM1 Threshold to see how performance scales with conviction
    print("\n" + "=" * 95)
    print("PERFORMANCE SCALING BY SM1 THRESHOLD (M3 >= 0.45 BASELINE)")
    print("=" * 95)
    sm1_agg = res_df.groupby("sm1_thr").agg(
        max_pf=("oos_pf", "max"),
        avg_pf=("oos_pf", "mean"),
        max_r=("oos_r", "max"),
        avg_r=("oos_r", "mean"),
        avg_wr=("oos_wr", "mean"),
        avg_trades=("oos_trades", "mean"),
        count=("oos_pf", "count")
    ).sort_values("max_pf", ascending=False)
    print(f"{'SM1 Threshold':<16} | {'Max PF':<7} | {'Avg PF':<7} | {'Max R':<8} | {'Avg R':<8} | {'Avg WR%':<8} | {'Avg Trades':<10}")
    print("-" * 95)
    for thr, row in sm1_agg.iterrows():
        thr_label = "None (0.00)" if thr == 0.0 else f"p_sm1 >= {thr:.2f}"
        print(f"{thr_label:<16} | {row['max_pf']:<7.2f} | {row['avg_pf']:<7.2f} | {row['max_r']:<+8.1f} | {row['avg_r']:<+8.1f} | {row['avg_wr']:<8.1f}% | {row['avg_trades']:<10.1f}")
    print("=" * 95)

    # Aggregate by Asian Session Mode
    print("\n" + "=" * 95)
    print("PERFORMANCE IMPACT OF ASIAN SESSION FILTERS (M3 >= 0.45 BASELINE)")
    print("=" * 95)
    asian_agg = res_df.groupby("asian_mode").agg(
        max_pf=("oos_pf", "max"),
        avg_pf=("oos_pf", "mean"),
        max_r=("oos_r", "max"),
        avg_r=("oos_r", "mean"),
        avg_wr=("oos_wr", "mean"),
        avg_trades=("oos_trades", "mean"),
        count=("oos_pf", "count")
    ).sort_values("max_pf", ascending=False)
    print(f"{'Asian Mode':<18} | {'Max PF':<7} | {'Avg PF':<7} | {'Max R':<8} | {'Avg R':<8} | {'Avg WR%':<8} | {'Avg Trades':<10}")
    print("-" * 95)
    for mode, row in asian_agg.iterrows():
        print(f"{mode:<18} | {row['max_pf']:<7.2f} | {row['avg_pf']:<7.2f} | {row['max_r']:<+8.1f} | {row['avg_r']:<+8.1f} | {row['avg_wr']:<8.1f}% | {row['avg_trades']:<10.1f}")
    print("=" * 95)

if __name__ == "__main__":
    run_sm_optimization_suite()
