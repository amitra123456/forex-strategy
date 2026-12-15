"""
EUR/JPY SM CHAMPION ENGINES INDIVIDUAL AND PORTFOLIO VERIFICATION
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pickle
import joblib

from research.retrain_all_eurjpy_zero_leakage import build_airtight_mtf_dataset, IS_SPLIT_DATE
from research.optimize_eurjpy_sm_barrier_system import fast_simulate_swing

MODELS_DIR = PROJECT_ROOT / "models" / "live"

def main():
    print("Loading airtight dataset and models...")
    df, _ = build_airtight_mtf_dataset()

    mtf = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf["clf_d1"].predict_proba(df[mtf["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf["clf_h4"].predict_proba(df[mtf["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf["clf_h1"].predict_proba(df[mtf["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf["clf_m15"].predict_proba(df[mtf["m15_features"]].fillna(0.0).values)[:, 1]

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

    clf_l = pickle.load(open(MODELS_DIR / "EURJPY_SM1_LONG.pkl", "rb"))
    clf_s = pickle.load(open(MODELS_DIR / "EURJPY_SM1_SHORT.pkl", "rb"))
    cfg = pickle.load(open(MODELS_DIR / "EURJPY_SM1_config.pkl", "rb"))
    sm3_b = joblib.load(MODELS_DIR / "EURJPY_SM3.joblib")
    feats = cfg["sm1_features"]

    df["p_sm1_l"] = clf_l.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm1_s"] = clf_s.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm3"] = sm3_b["model"].predict_proba(df[feats].fillna(0.0).values)[:, 1]

    hours = df["time"].dt.hour
    smask = hours.isin([0, 2, 3])
    m15_turn_l = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    m15_turn_s = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # 1. C4 Pullback Swing (8h Hold)
    c4_l = smask & (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.45) & (df["p_sm3"] >= 0.50)
    c4_s = smask & (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.45) & (df["p_sm3"] >= 0.50)

    # 2. C5 Expansion Swing (6h Hold)
    c5_l = smask & (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.52) & (df["p_sm3"] >= 0.45)
    c5_s = smask & (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.52) & (df["p_sm3"] >= 0.45)

    # 3. P3 Dual M1 + SM1 Core Swing (4h Hold)
    p3_l = smask & (df["p_m1"] >= 0.55) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.58) & (df["p_sm3"] >= 0.50)
    p3_s = smask & (df["p_m1"] <= 0.45) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.58) & (df["p_sm3"] >= 0.50)

    # 4. Asian Overnight C4 Swing (4h Hold)
    smask_asian = hours.isin([20, 21, 22, 23, 0, 2, 3])
    c4_asian_l = smask_asian & (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.55) & (df["p_sm3"] >= 0.50)
    c4_asian_s = smask_asian & (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.55) & (df["p_sm3"] >= 0.50)

    tests = [
        ("Setup A: C4 Tokyo Pullback Swing (SL 2.0x, TP 3.5x, MH 32b = 8h)", c4_l, c4_s, 2.0, 3.5, 32),
        ("Setup B: C5 Tokyo Expansion Swing (SL 2.2x, TP 3.2x, MH 24b = 6h)", c5_l, c5_s, 2.2, 3.2, 24),
        ("Setup C: Dual M1+SM1 Tokyo Core Swing (SL 1.8x, TP 2.8x, MH 16b = 4h)", p3_l, p3_s, 1.8, 2.8, 16),
        ("Setup D: C4 Asian Overnight Swing (SL 2.0x, TP 2.8x, MH 16b = 4h)", c4_asian_l, c4_asian_s, 2.0, 2.8, 16)
    ]

    print("\n" + "=" * 95)
    print("DETAILED PERFORMANCE OF INDIVIDUAL EUR/JPY SM CANDIDATES")
    print("=" * 95)

    for name, l_mask, s_mask, sl, tp, mh in tests:
        sig = np.zeros(len(df), dtype=int)
        sig[l_mask.values] = 1; sig[s_mask.values] = -1
        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)

        r_is = fast_simulate_swing(df, sig_is, sl, tp, mh)
        r_oos = fast_simulate_swing(df, sig_oos, sl, tp, mh)
        r_full = fast_simulate_swing(df, sig, sl, tp, mh)

        print(name)
        print(f"  In-Sample:     {r_is['trades']:3d} trades | {r_is['wr']:.1f}% WR | PF {r_is['pf']:.2f} | Net: {r_is['net_pips']:+8.1f}p | R: {r_is['total_r']:+6.1f}R")
        print(f"  Out-of-Sample: {r_oos['trades']:3d} trades | {r_oos['wr']:.1f}% WR | PF {r_oos['pf']:.2f} | Net: {r_oos['net_pips']:+8.1f}p | R: {r_oos['total_r']:+6.1f}R")
        print(f"  Full 4-Year:   {r_full['trades']:3d} trades | {r_full['wr']:.1f}% WR | PF {r_full['pf']:.2f} | Net: {r_full['net_pips']:+8.1f}p | R: {r_full['total_r']:+6.1f}R | MaxDD: {r_full['max_dd_pips']:.1f}p\n")

if __name__ == "__main__":
    main()
