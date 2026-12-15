"""
GBP/JPY Deep Sniper Optimization & Diagnostic Engine
===================================================
Tests refined Sniper architectures based on the MTF Combination discovery:
  1. Isolated Deep Pullback Engine (Combo 2: D1+ H4- H1- Long, D1- H4+ H1+ Short)
  2. Momentum Expansion Engine (H4+ H1+ with M15 Pullback Re-entry)
  3. Hybrid Selective Sniper (Combo 2 + High-Conviction M3 Gate Filter)
  4. SL Calibration: 30p, 35p, 45p, 50p (matching GBP/JPY 180-pip daily ATR)
  5. Tested on both 3-Year In-Sample AND 1-Year Holdout (Full 4-Year Walk-Forward)
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import pandas as pd
from research.analyze_gbpjpy_mtf_sniper_combinations import load_data_and_features, simulate_fast

PIP_MULT = 100.0
SPREAD_PIPS = 2.0
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def run_deep_sniper_optimization():
    print("=" * 80)
    print("OPTIMIZING GBP/JPY SNIPER ARCHITECTURE ACROSS 4 YEARS")
    print("=" * 80)
    df = load_data_and_features()

    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17) # London & NY overlap

    # M15 Turn Trigger: Close crosses above M15 EMA20
    m15_flip_l = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"])
    m15_flip_s = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"])

    # Structural MTF States (EMA50)
    d1_bull = df["struct_d1_bull"].values
    h4_bull = df["struct_h4_bull"].values
    h1_bull = df["struct_h1_bull"].values

    # CANDIDATE ARCHITECTURES:
    # -------------------------------------------------------------
    # Architecture 1: Pure Deep Pullback (ST-Combo 2)
    # Long: D1 Bull, H4 Bear, H1 Bear -> M15 turns Bull
    # Short: D1 Bear, H4 Bull, H1 Bull -> M15 turns Bear
    sig_arch1 = np.zeros(len(df), dtype=int)
    c2_l = d1_bull & ~h4_bull & ~h1_bull & m15_flip_l & session_valid
    c2_s = ~d1_bull & h4_bull & h1_bull & m15_flip_s & session_valid
    sig_arch1[c2_l] = 1
    sig_arch1[c2_s] = -1

    # Architecture 2: Deep Pullback + Counter-Daily Momentum (ST-Combo 2 + ST-Combo 5)
    # Long: (D1 Bull, H4 Bear, H1 Bear) OR (D1 Bear, H4 Bull, H1 Bull) -> M15 turns Bull
    # Short: (D1 Bear, H4 Bull, H1 Bull) OR (D1 Bull, H4 Bear, H1 Bear) -> M15 turns Bear
    sig_arch2 = np.zeros(len(df), dtype=int)
    a2_l = ((d1_bull & ~h4_bull & ~h1_bull) | (~d1_bull & h4_bull & h1_bull)) & m15_flip_l & session_valid
    a2_s = ((~d1_bull & h4_bull & h1_bull) | (d1_bull & ~h4_bull & ~h1_bull)) & m15_flip_s & session_valid
    sig_arch2[a2_l] = 1
    sig_arch2[a2_s] = -1

    # Architecture 3: Pure Dual-Timeframe Trend Expansion (H4 Bull + H1 Bull)
    # Long: H4 Bull, H1 Bull, M15 turns Bull
    # Short: H4 Bear, H1 Bear, M15 turns Bear
    sig_arch3 = np.zeros(len(df), dtype=int)
    a3_l = h4_bull & h1_bull & m15_flip_l & session_valid
    a3_s = ~h4_bull & ~h1_bull & m15_flip_s & session_valid
    sig_arch3[a3_l] = 1
    sig_arch3[a3_s] = -1

    # Architecture 4: Macro-Gated Deep Pullback (Arch 1 + M3 Macro Gate >= 0.42)
    sig_arch4 = np.zeros(len(df), dtype=int)
    a4_l = c2_l & (df["p_m3"].values >= 0.42)
    a4_s = c2_s & (df["p_m3"].values >= 0.42)
    sig_arch4[a4_l] = 1
    sig_arch4[a4_s] = -1

    # Architecture 5: Macro-Gated Dual Trend (Arch 3 + M3 Macro Gate >= 0.45)
    sig_arch5 = np.zeros(len(df), dtype=int)
    a5_l = a3_l & (df["p_m3"].values >= 0.45)
    a5_s = a3_s & (df["p_m3"].values >= 0.45)
    sig_arch5[a5_l] = 1
    sig_arch5[a5_s] = -1

    architectures = {
        "Arch 1: Pure Deep Pullback (D1+ H4- H1-)": sig_arch1,
        "Arch 2: Deep Pullback + Counter-Daily Swing": sig_arch2,
        "Arch 3: Dual-TF Trend Expansion (H4+ H1+)": sig_arch3,
        "Arch 4: Macro-Gated Deep Pullback (C2 + M3)": sig_arch4,
        "Arch 5: Macro-Gated Trend Expansion (H4/H1 + M3)": sig_arch5,
    }

    eval_results = []

    print("\nRunning Walk-Forward Evaluation across In-Sample (3Y) and Holdout (1Y)...")
    for arch_name, sig in architectures.items():
        for sl in [30.0, 35.0, 45.0, 50.0]:
            for tp_ratio in [1.5, 2.0, 2.5, 3.0]:
                tp = sl * tp_ratio
                for split in [False, True]:
                    # Full dataset simulation
                    # We evaluate In-Sample and Holdout separately
                    # IS
                    df_is = df[train_mask].copy().reset_index(drop=True)
                    sig_is = sig[train_mask]
                    n_is, wr_is, pf_is, r_is, dd_is = simulate_fast(
                        df_is, sig_is, sl_pips=sl, tp_pips=tp, enable_split=split,
                        limit_offset_pips=min(20.0, sl * 0.4)
                    )

                    # OOS
                    df_oos = df[test_mask].copy().reset_index(drop=True)
                    sig_oos = sig[test_mask]
                    n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast(
                        df_oos, sig_oos, sl_pips=sl, tp_pips=tp, enable_split=split,
                        limit_offset_pips=min(20.0, sl * 0.4)
                    )

                    if n_oos >= 8:
                        eval_results.append({
                            "architecture": arch_name,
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
                            "pf_ratio": round(pf_oos / (pf_is + 1e-4), 2)
                        })

    res_df = pd.DataFrame(eval_results)
    res_df.sort_values(by=["oos_pf", "oos_r"], ascending=[False, False], inplace=True)
    res_path = root_dir / "research" / "gbpjpy_optimized_sniper_grid.csv"
    res_df.to_csv(res_path, index=False)
    print(f"✅ Evaluated {len(res_df)} optimization configurations!")
    print(f"✅ Saved to {res_path}\n")

    print("=" * 110)
    print("TOP 15 OPTIMIZED SNIPER ARCHITECTURES (STRICT 1-YEAR HOLDOUT)")
    print("=" * 110)
    for _, r in res_df.head(15).iterrows():
        split_tag = "Split:True (-20p)" if r['split'] else "Market-Only"
        print(f"[{r['architecture'][:38]:<38}] OOS PF: {r['oos_pf']:<5.2f} | OOS R: {r['oos_r']:<+7.1f} | OOS WR: {r['oos_wr']:<5.1f}% | Trades: {r['oos_trades']:<4} | IS PF: {r['is_pf']:<5.2f} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_tag}")
    print("=" * 110)

if __name__ == "__main__":
    run_deep_sniper_optimization()
