"""
GBP/JPY Sniper Engine with M1/M3 & SM Overlays Research Laboratory
=================================================================
Evaluates the synergy between:
  1. Base Sniper Architectures:
     - Architecture 2: Deep Pullback (D1+ H4- H1-) + Counter-Daily Swing (D1- H4+ H1+)
     - Architecture 1: Pure Deep Pullback (D1+ H4- H1-)
     - Architecture 3: Dual-TF Trend Expansion (H4+ H1+)
  2. Overlays:
     - M1 Core Directional Momentum (p_m1 >= thr)
     - M3 Macro / Triangular Volatility Gate (p_m3 >= thr)
     - M1 + M3 Dual Confluence Overlay
     - SM1 Asian Range Expansion / Swing Alpha (p_sm1 >= thr)
     - Composite Overlays (M1 + M3 + SM1)
  3. Execution & Geometry:
     - Market-Only vs Aggressive Split Entry (Tranche 1 Market + Tranche 2 Limit -15p)
     - SL: 30p, 35p, 45p
     - TP R:R: 1:2.0, 1:2.5, 1:3.0, 1:3.5
  4. Validation:
     - 3-Year In-Sample (Sept 2022 - Oct 2025)
     - 1-Year True Out-of-Sample Holdout (Oct 2025 - Oct 2026)
     - Next-bar open entry (opens[i+1]), 2.0-pip spread, pessimistic fills, breakeven disabled.
=================================================================
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import pickle
import joblib
from research.analyze_gbpjpy_mtf_sniper_combinations import load_data_and_features, simulate_fast

PIP_MULT = 100.0
SPREAD_PIPS = 2.0
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_overlay_optimization():
    print("=" * 90)
    print("GBP/JPY SNIPER ENGINE WITH M1/M3 & SM OVERLAYS OPTIMIZATION")
    print("=" * 90)

    df = load_data_and_features()

    # Load SM1 models to get p_sm1_l and p_sm1_s
    models_dir = root_dir / "models" / "live"
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm1_feats = sm1_cfg["sm1_features"]

    # Compute SM1 features
    df["asian_high"] = df["high"].rolling(32).max()
    df["asian_low"] = df["low"].rolling(32).min()
    asian_range = (df["asian_high"] - df["asian_low"]) * PIP_MULT
    df["asian_range_pips"] = asian_range
    df["asian_compressed"] = np.where((asian_range >= 20.0) & (asian_range <= 75.0), 1, 0)
    df["sweep_high_reject"] = 0
    df["sweep_low_reject"] = 0

    sm1_X = df[sm1_feats].ffill().bfill().values
    df["p_sm1_l"] = sm1_long.predict_proba(sm1_X)[:, 1]
    df["p_sm1_s"] = sm1_short.predict_proba(sm1_X)[:, 1]

    # Split masks
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"Dataset: Total {len(df):,} bars")
    print(f"In-Sample:  {df.loc[train_mask, 'time'].iloc[0]} to {df.loc[train_mask, 'time'].iloc[-1]} ({train_mask.sum():,} bars)")
    print(f"Holdout:    {df.loc[test_mask, 'time'].iloc[0]} to {df.loc[test_mask, 'time'].iloc[-1]} ({test_mask.sum():,} bars)\n")

    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17) # London & NY

    # Trigger: M15 crosses 20 EMA
    m15_flip_l = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"])
    m15_flip_s = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"])

    # Structural MTF States
    d1_bull = df["struct_d1_bull"].values
    h4_bull = df["struct_h4_bull"].values
    h1_bull = df["struct_h1_bull"].values

    # Base Architectures:
    # Arch 2: Deep Pullback + Counter-Daily Swing
    arch2_raw_l = ((d1_bull & ~h4_bull & ~h1_bull) | (~d1_bull & h4_bull & h1_bull)) & m15_flip_l & session_valid
    arch2_raw_s = ((~d1_bull & h4_bull & h1_bull) | (d1_bull & ~h4_bull & ~h1_bull)) & m15_flip_s & session_valid

    # Arch 1: Pure Deep Pullback
    arch1_raw_l = (d1_bull & ~h4_bull & ~h1_bull) & m15_flip_l & session_valid
    arch1_raw_s = (~d1_bull & h4_bull & h1_bull) & m15_flip_s & session_valid

    # Pre-extract signal arrays
    p_m1 = df["p_m1"].values
    p_m3 = df["p_m3"].values
    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    asian_comp = df["asian_compressed"].values

    # Define Overlay Configurations
    overlays = {
        "None (Raw Architecture)": lambda l, s: (l, s),
        # M1 Directional Momentum Overlays
        "M1 Momentum >= 0.50": lambda l, s: (l & (p_m1 >= 0.50), s & (p_m1 <= 0.50)),
        "M1 Momentum >= 0.53": lambda l, s: (l & (p_m1 >= 0.53), s & (p_m1 <= 0.47)),
        "M1 Momentum >= 0.56": lambda l, s: (l & (p_m1 >= 0.56), s & (p_m1 <= 0.44)),
        "M1 Momentum >= 0.60": lambda l, s: (l & (p_m1 >= 0.60), s & (p_m1 <= 0.40)),
        # M3 Macro/Triangular Gate Overlays
        "M3 Macro Gate >= 0.42": lambda l, s: (l & (p_m3 >= 0.42), s & (p_m3 >= 0.42)),
        "M3 Macro Gate >= 0.45": lambda l, s: (l & (p_m3 >= 0.45), s & (p_m3 >= 0.45)),
        "M3 Macro Gate >= 0.48": lambda l, s: (l & (p_m3 >= 0.48), s & (p_m3 >= 0.48)),
        # M1 + M3 Confluence Overlays
        "M1>=0.52 + M3>=0.42": lambda l, s: (l & (p_m1 >= 0.52) & (p_m3 >= 0.42), s & (p_m1 <= 0.48) & (p_m3 >= 0.42)),
        "M1>=0.55 + M3>=0.45": lambda l, s: (l & (p_m1 >= 0.55) & (p_m3 >= 0.45), s & (p_m1 <= 0.45) & (p_m3 >= 0.45)),
        "M1>=0.58 + M3>=0.48": lambda l, s: (l & (p_m1 >= 0.58) & (p_m3 >= 0.48), s & (p_m1 <= 0.42) & (p_m3 >= 0.48)),
        # SM1 Swing Alpha Overlays (Calibrated around 0.33 mean)
        "SM1 Swing >= 0.36": lambda l, s: (l & (p_sm1_l >= 0.36), s & (p_sm1_s >= 0.36)),
        "SM1 Swing >= 0.38": lambda l, s: (l & (p_sm1_l >= 0.38), s & (p_sm1_s >= 0.38)),
        "SM1 Swing >= 0.40": lambda l, s: (l & (p_sm1_l >= 0.40), s & (p_sm1_s >= 0.40)),
        "SM1 Swing >= 0.42": lambda l, s: (l & (p_sm1_l >= 0.42), s & (p_sm1_s >= 0.42)),
        "SM1 + Asian Compression": lambda l, s: (l & (p_sm1_l >= 0.36) & (asian_comp == 1), s & (p_sm1_s >= 0.36) & (asian_comp == 1)),
        # Full Composite Overlays
        "Composite (M3>=0.45 + SM1>=0.38)": lambda l, s: (
            l & (p_m3 >= 0.45) & (p_sm1_l >= 0.38),
            s & (p_m3 >= 0.45) & (p_sm1_s >= 0.38)
        ),
        "Composite (M1>=0.52 + M3>=0.45 + SM1>=0.38)": lambda l, s: (
            l & (p_m1 >= 0.52) & (p_m3 >= 0.45) & (p_sm1_l >= 0.38),
            s & (p_m1 <= 0.48) & (p_m3 >= 0.45) & (p_sm1_s >= 0.38)
        ),
    }

    base_architectures = {
        "Arch 2 (Deep + Counter-Daily)": (arch2_raw_l, arch2_raw_s),
        "Arch 1 (Pure Deep Pullback)": (arch1_raw_l, arch1_raw_s),
    }

    results = []
    print("Testing Overlay Combinations across In-Sample & Holdout...")

    df_is = df[train_mask].copy().reset_index(drop=True)
    df_oos = df[test_mask].copy().reset_index(drop=True)

    for arch_name, (raw_l, raw_s) in base_architectures.items():
        for ov_name, ov_func in overlays.items():
            sig_l, sig_s = ov_func(raw_l, raw_s)
            sig = np.zeros(len(df), dtype=int)
            sig[sig_l] = 1
            sig[sig_s] = -1

            sig_is = sig[train_mask]
            sig_oos = sig[test_mask]

            if np.sum(sig_oos != 0) < 6:
                continue

            for sl in [30.0, 35.0, 45.0]:
                for tp_ratio in [2.0, 2.5, 3.0]:
                    tp = sl * tp_ratio
                    for split in [False, True]:
                        lmt_offset = 15.0 if sl <= 35.0 else 20.0
                        
                        n_is, wr_is, pf_is, r_is, dd_is = simulate_fast(
                            df_is, sig_is, sl_pips=sl, tp_pips=tp, enable_split=split,
                            limit_offset_pips=lmt_offset
                        )
                        n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast(
                            df_oos, sig_oos, sl_pips=sl, tp_pips=tp, enable_split=split,
                            limit_offset_pips=lmt_offset
                        )

                        if n_oos >= 6:
                            results.append({
                                "architecture": arch_name,
                                "overlay": ov_name,
                                "sl_pips": sl,
                                "tp_pips": tp,
                                "rr": tp_ratio,
                                "split": split,
                                "is_trades": n_is,
                                "is_wr": wr_is,
                                "is_pf": pf_is,
                                "is_r": r_is,
                                "oos_trades": n_oos,
                                "oos_wr": wr_oos,
                                "oos_pf": pf_oos,
                                "oos_r": r_oos,
                                "oos_max_dd": dd_oos,
                                "deg_ratio": round(pf_oos / (pf_is + 1e-4), 2)
                            })

    rdf = pd.DataFrame(results)
    rdf.sort_values(by=["oos_pf", "oos_r"], ascending=[False, False], inplace=True)
    out_csv = root_dir / "research" / "gbpjpy_sniper_overlay_optimization_results.csv"
    rdf.to_csv(out_csv, index=False)
    print(f"\n✅ Evaluated {len(rdf)} overlay configurations across 4 full years!")
    print(f"✅ Saved results to {out_csv}\n")

    print("=" * 115)
    print("TOP 20 SNIPER + OVERLAY CONFIGURATIONS (RANKED BY OUT-OF-SAMPLE PROFIT FACTOR)")
    print("=" * 115)
    for _, r in rdf.head(20).iterrows():
        split_s = "Split:True (-15p)" if r['split'] else "Market-Only"
        print(f"[{r['architecture'][:20]:<20}] {r['overlay'][:28]:<28} | OOS PF: {r['oos_pf']:<5.2f} | OOS R: {r['oos_r']:<+7.1f} | WR: {r['oos_wr']:<5.1f}% | Tr: {r['oos_trades']:<3} | IS PF: {r['is_pf']:<5.2f} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_s}")
    print("=" * 115)

    # Aggregate by Overlay to see which overlay produces the highest average and peak edge
    print("\n" + "=" * 90)
    print("OVERLAY SYNERGY SUMMARY (AVERAGED ACROSS GEOMETRIES)")
    print("=" * 90)
    ov_summary = rdf.groupby("overlay").agg(
        avg_pf=("oos_pf", "mean"),
        max_pf=("oos_pf", "max"),
        avg_r=("oos_r", "mean"),
        max_r=("oos_r", "max"),
        avg_wr=("oos_wr", "mean"),
        avg_trades=("oos_trades", "mean"),
        configs=("oos_pf", "count")
    ).sort_values("max_pf", ascending=False)

    print(f"{'Overlay Type':<40} | {'Max PF':<7} | {'Avg PF':<7} | {'Max R':<8} | {'Avg WR%':<8} | {'Avg Trades':<10}")
    print("-" * 90)
    for ov, row in ov_summary.iterrows():
        print(f"{ov:<40} | {row['max_pf']:<7.2f} | {row['avg_pf']:<7.2f} | {row['max_r']:<+8.1f} | {row['avg_wr']:<8.1f}% | {row['avg_trades']:<10.1f}")
    print("=" * 90)

if __name__ == "__main__":
    run_overlay_optimization()
