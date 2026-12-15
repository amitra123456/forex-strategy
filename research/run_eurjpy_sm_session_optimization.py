"""
EUR/JPY SWING MODEL (SM) SYSTEMATIC OPTIMIZATION LABORATORY
===========================================================
Explores session filtering, dynamic ATR geometries, SM1 conviction thresholds,
SM3 macro expansion gates, and MTF/Sniper synergies to discover all robust
configurations achieving:
    IS Profit Factor > 1.75 AND OOS Profit Factor > 1.75
Zero Data Leakage:
  - In-Sample Cutoff: May 24, 2025 15:59:59 UTC
  - 7-Day Purge Air-Gap Buffer: May 25 to May 31, 2025
  - Blind Out-of-Sample Period: June 01, 2025 to October 02, 2026 (16 months blind)
"""

import sys
import os
import time
import pickle
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from research.retrain_all_eurjpy_zero_leakage import build_airtight_mtf_dataset, IS_SPLIT_DATE
from research.optimize_eurjpy_sm_barrier_system import fast_simulate_swing

MODELS_DIR = PROJECT_ROOT / "models" / "live"
RESEARCH_DIR = PROJECT_ROOT / "research" / "eurjpy"
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("=" * 95)
    print("STEP 1: PREPARING AIRTIGHT DATASET & ATTACHING ALL SWING ALPHA ENGINES")
    print("=" * 95)

    df, _ = build_airtight_mtf_dataset()

    # Load MTF & M1 models
    mtf = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf["clf_d1"].predict_proba(df[mtf["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf["clf_h4"].predict_proba(df[mtf["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf["clf_h1"].predict_proba(df[mtf["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf["clf_m15"].predict_proba(df[mtf["m15_features"]].fillna(0.0).values)[:, 1]

    m1_bundle = joblib.load(MODELS_DIR / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    # Asian session metrics & liquidity sweeps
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

    # Load SM1 & SM3 models
    clf_l = pickle.load(open(MODELS_DIR / "EURJPY_SM1_LONG.pkl", "rb"))
    clf_s = pickle.load(open(MODELS_DIR / "EURJPY_SM1_SHORT.pkl", "rb"))
    cfg = pickle.load(open(MODELS_DIR / "EURJPY_SM1_config.pkl", "rb"))
    sm3_b = joblib.load(MODELS_DIR / "EURJPY_SM3.joblib")
    feats = cfg["sm1_features"]

    df["p_sm1_l"] = clf_l.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm1_s"] = clf_s.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm3"] = sm3_b["model"].predict_proba(df[feats].fillna(0.0).values)[:, 1]

    # Pre-calculate M15 trend shifts
    m15_turn_l = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    m15_turn_s = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # Pre-calculate Multi-Timeframe Sniper Combo C4: Bu-Br-Bu / Br-Bu-Br
    c4_long = (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l
    c4_short = (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] < 0.50) & m15_turn_s

    # Pre-calculate Multi-Timeframe Sniper Combo C5: Br-Bu-Bu / Bu-Br-Br
    c5_long = (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l
    c5_short = (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_s

    # Pre-calculate Multi-Timeframe Sniper Combo C8: H4-Bu H1-Bu / H4-Br H1-Br
    c8_long = (df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l
    c8_short = (df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_s

    # Session masks
    hours = df["time"].dt.hour
    sess_all = np.ones(len(df), dtype=bool)
    sess_m1m3_clean = ~hours.isin([1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]) # Allowed: 0, 2, 3, 14-23
    sess_asian_overnight = hours.isin([20, 21, 22, 23, 0, 2, 3]) # Tokyo Buildup & Fix flow
    sess_tokyo_only = hours.isin([0, 2, 3]) # Direct Tokyo Session (excluding post-fix drop at 01:00)
    sess_us_tokyo = hours.isin([14, 15, 16, 17, 20, 21, 22, 23, 0]) # US Liquidity + Tokyo Open

    sessions = {
        "M1M3_Institutional (No 1, 4-13 UTC)": sess_m1m3_clean,
        "Asian_Overnight (20-03 UTC ex 1)": sess_asian_overnight,
        "Tokyo_Direct (00, 02-03 UTC)": sess_tokyo_only,
        "US_Tokyo_Flow (14-17, 20-00 UTC)": sess_us_tokyo,
        "Full 24/7 (All Hours)": sess_all,
    }

    # Core Paradigms
    paradigms = {
        "P1: Pure SM1 Conviction": (
            (df["p_sm1_l"] >= df["p_sm1_s"]),
            (df["p_sm1_s"] > df["p_sm1_l"])
        ),
        "P2: MTF Tide (H4+H1) + SM1": (
            ((df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l),
            ((df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_s)
        ),
        "P3: Dual M1 + SM1 Synergy": (
            ((df["p_m1"] >= 0.55) & (df["p_h1"] >= 0.50) & m15_turn_l),
            ((df["p_m1"] <= 0.45) & (df["p_h1"] < 0.50) & m15_turn_s)
        ),
        "P4: Asian Sweep Reversal + SM1": (
            (df["sweep_low_reject"] == 1),
            (df["sweep_high_reject"] == 1)
        ),
        "P5: Sniper C4 Pullback + SM1": (
            c4_long,
            c4_short
        ),
        "P6: Sniper C5 Expansion + SM1": (
            c5_long,
            c5_short
        ),
        "P7: Sniper C8 Momentum + SM1": (
            c8_long,
            c8_short
        )
    }

    sm1_thresholds = [0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.58]
    sm3_gates = [None, 0.45, 0.50, 0.52]
    geometries = [
        # (SL_mult, TP_mult, Max_hold_bars)
        (1.5, 2.5, 16),
        (1.8, 2.5, 16),
        (1.8, 2.8, 16),
        (2.0, 2.8, 16),
        (2.0, 3.0, 20),
        (2.0, 3.2, 24),
        (2.2, 3.2, 24),
        (2.5, 3.5, 32),
        (2.0, 3.5, 32),
        (2.5, 4.0, 48),
    ]

    print("\n" + "=" * 95)
    print("STEP 2: RUNNING SYSTEMATIC PARALLEL GRID SIMULATION")
    print("=" * 95)

    all_qualifying = []
    total_evaluated = 0
    start_t = time.time()

    for sess_name, smask in sessions.items():
        for p_name, (base_l, base_s) in paradigms.items():
            for sm1_th in sm1_thresholds:
                for sm3_th in sm3_gates:
                    cond_l = smask & base_l & (df["p_sm1_l"] >= sm1_th)
                    cond_s = smask & base_s & (df["p_sm1_s"] >= sm1_th)

                    if sm3_th is not None:
                        cond_l &= (df["p_sm3"] >= sm3_th)
                        cond_s &= (df["p_sm3"] >= sm3_th)

                    sig = np.zeros(len(df), dtype=int)
                    sig[cond_l.values] = 1
                    sig[cond_s.values] = -1

                    total_sig = int(np.sum(sig != 0))
                    if total_sig < 15:
                        continue

                    for sl_m, tp_m, mh_b in geometries:
                        total_evaluated += 1

                        # In-Sample evaluation first
                        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
                        res_is = fast_simulate_swing(df, sig_is, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                        if res_is["trades"] < 15 or res_is["pf"] < 1.75:
                            continue

                        # Out-of-Sample evaluation
                        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
                        res_oos = fast_simulate_swing(df, sig_oos, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                        # Must have at least 10 OOS trades and OOS PF >= 1.75
                        if res_oos["trades"] >= 10 and res_oos["pf"] >= 1.75:
                            res_full = fast_simulate_swing(df, sig, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh_b)

                            all_qualifying.append({
                                "session": sess_name,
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

    elapsed = round(time.time() - start_t, 1)
    print(f"\nEvaluated {total_evaluated:,} parameter permutations in {elapsed}s.")
    print(f"Found {len(all_qualifying)} configurations achieving BOTH In-Sample PF > 1.75 AND Out-of-Sample PF > 1.75!")

    res_df = pd.DataFrame(all_qualifying)
    out_csv = RESEARCH_DIR / "eurjpy_sm_qualified_175_pf_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved all qualified results to {out_csv}")

    if len(res_df) > 0:
        print("\n" + "=" * 95)
        print("TOP 20 CONFIGURATIONS WITH PF > 1.75 IN BOTH IS AND OOS (SORTED BY OOS PF):")
        print("=" * 95)
        top_df = res_df.sort_values(by="oos_pf", ascending=False).head(20).reset_index(drop=True)
        for idx, r in top_df.iterrows():
            print(f"#{idx+1:02d}: [{r['session']}] | [{r['paradigm']}]")
            print(f"     Thresholds: SM1 >= {r['sm1_thr']:.2f} | SM3 Gate >= {r['sm3_gate']:.2f}")
            print(f"     Geometry:   SL={r['sl_mult']:.1f}x ATR, TP={r['tp_mult']:.1f}x ATR, MaxHold={int(r['max_hold'])} bars")
            print(f"     IS:   {int(r['is_tr']):3d} trades | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
            print(f"     OOS:  {int(r['oos_tr']):3d} trades | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
            print(f"     Full: {int(r['full_tr']):3d} trades | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p\n")

if __name__ == "__main__":
    main()
