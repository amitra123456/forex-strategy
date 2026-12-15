"""
EUR/JPY SM (SWING MODEL) SYSTEM: SESSION-GATED & HORIZON SWEEP
==============================================================
Tests whether adding session filters (06:00 - 17:00 UTC) and calibrating
holding horizons (12, 16, 20, 24 bars) elevates SM Out-of-Sample PF > 1.75.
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

def run_session_sweep():
    print("Loading dataset & pre-trained SM models...")
    df, _ = build_airtight_mtf_dataset()

    # Load MTF & M1
    mtf = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf["clf_d1"].predict_proba(df[mtf["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf["clf_h4"].predict_proba(df[mtf["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf["clf_h1"].predict_proba(df[mtf["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf["clf_m15"].predict_proba(df[mtf["m15_features"]].fillna(0.0).values)[:, 1]

    m1_bundle = joblib.load(MODELS_DIR / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    # Load SM models
    clf_l = pickle.load(open(MODELS_DIR / "EURJPY_SM1_LONG.pkl", "rb"))
    clf_s = pickle.load(open(MODELS_DIR / "EURJPY_SM1_SHORT.pkl", "rb"))
    cfg = pickle.load(open(MODELS_DIR / "EURJPY_SM1_config.pkl", "rb"))
    sm3_b = joblib.load(MODELS_DIR / "EURJPY_SM3.joblib")

    feats = cfg["sm1_features"]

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

    df["p_sm1_l"] = clf_l.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm1_s"] = clf_s.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm3"] = sm3_b["model"].predict_proba(df[feats].fillna(0.0).values)[:, 1]

    # Session filters
    hours = df["time"].dt.hour
    sess_all = np.ones(len(df), dtype=bool)
    sess_london_ny = (hours >= 6) & (hours <= 17)
    sess_london_prime = (hours >= 7) & (hours <= 14)
    sess_tokyo_fix = (hours >= 0) & (hours <= 6)

    sessions = {
        "24/7 (All Hours)": sess_all,
        "London_NY (06-17 UTC)": sess_london_ny,
        "London_Prime (07-14 UTC)": sess_london_prime,
        "Tokyo_Session (00-06 UTC)": sess_tokyo_fix,
    }

    m15_turn_l = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    m15_turn_s = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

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
        "P4: Asian Sweep + SM1": (
            (df["sweep_low_reject"] == 1),
            (df["sweep_high_reject"] == 1)
        )
    }

    sm1_thrs = [0.45, 0.48, 0.50, 0.52, 0.55, 0.58, 0.60]
    sm3_gates = [None, 0.45, 0.50]
    geometries = [
        # SL, TP, MaxHold
        (1.8, 2.5, 16),
        (1.8, 2.8, 16),
        (2.0, 2.8, 16),
        (2.0, 3.0, 20),
        (2.0, 3.5, 24),
        (2.2, 3.2, 24),
        (2.5, 3.5, 32),
    ]

    all_results = []
    print("Testing session-gated permutations...")

    for sess_name, sess_mask in sessions.items():
        for p_name, (base_l, base_s) in paradigms.items():
            for sm1_th in sm1_thrs:
                for sm3_th in sm3_gates:
                    cond_l = sess_mask & base_l & (df["p_sm1_l"] >= sm1_th)
                    cond_s = sess_mask & base_s & (df["p_sm1_s"] >= sm1_th)

                    if sm3_th is not None:
                        cond_l &= (df["p_sm3"] >= sm3_th)
                        cond_s &= (df["p_sm3"] >= sm3_th)

                    sig = np.zeros(len(df), dtype=int)
                    sig[cond_l.values] = 1
                    sig[cond_s.values] = -1

                    if int(np.sum(sig != 0)) < 15:
                        continue

                    for sl_m, tp_m, mh_b in geometries:
                        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
                        res_is = fast_simulate_swing(df, sig_is, sl_m, tp_m, mh_b)

                        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
                        res_oos = fast_simulate_swing(df, sig_oos, sl_m, tp_m, mh_b)

                        res_full = fast_simulate_swing(df, sig, sl_m, tp_m, mh_b)

                        all_results.append({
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

    res_df = pd.DataFrame(all_results)
    out_csv = PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_sm_session_sweep_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Done! {len(res_df)} runs recorded.")

    # Check candidates with IS PF > 1.75 and OOS PF > 1.75
    valid = res_df[(res_df["is_pf"] > 1.75) & (res_df["oos_pf"] > 1.75) & (res_df["oos_tr"] >= 10)].sort_values(by="full_pf", ascending=False)
    print(f"\nCandidates with IS > 1.75 and OOS > 1.75 (OOS tr >= 10): {len(valid)}")
    for idx, r in valid.head(15).reset_index().iterrows():
        print(f"#{idx+1}: [{r['session']}] | [{r['paradigm']}] | SM1>={r['sm1_thr']} | Gate: {r['sm3_gate']} | SL={r['sl_mult']}x, TP={r['tp_mult']}x, MH={r['max_hold']}b")
        print(f"    IS:   {int(r['is_tr']):3d} tr | {r['is_wr']:.1f}% WR | PF {r['is_pf']:.2f} | Net: {r['is_pips']:+8.1f}p | R: {r['is_r']:+6.1f}R")
        print(f"    OOS:  {int(r['oos_tr']):3d} tr | {r['oos_wr']:.1f}% WR | PF {r['oos_pf']:.2f} | Net: {r['oos_pips']:+8.1f}p | R: {r['oos_r']:+6.1f}R")
        print(f"    Full: {int(r['full_tr']):3d} tr | {r['full_wr']:.1f}% WR | PF {r['full_pf']:.2f} | Net: {r['full_pips']:+8.1f}p | R: {r['full_r']:+6.1f}R | MaxDD: {r['max_dd']:.1f}p\n")

if __name__ == "__main__":
    run_session_sweep()
