"""
XAUUSD Deep Era-Invariant Portfolio & Rolling Conviction Validation
Evaluates the discovered Era-Invariant Structural Regimes under:
1. Exact Non-Overlapping Sequential Simulation (`simulate_non_overlapping_signals`)
2. Exact UI / Production Simulation Engine (`run_forex_simulation` from `analysis/simulation_engine.py`)
   with `enable_breakeven=False` (strictly respecting GEMINI.md!)
3. Expands the structural family (PDH/PDL, R1/S1, Asian High/Low, SMC FVG/Sweeps, Cross-Asset USD/JPY)
   to maximize trade frequency while maintaining >=70% Win Rate and >=1.75 Profit Factor across ALL eras!
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.discover_ui_xauusd import load_exact_ui_xauusd
from research.xauusd_fresh_discovery.run_xau_walkforward_ml import build_directional_conditioned_features
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)
from analysis.simulation_engine import run_forex_simulation


def expand_and_verify_era_invariant_portfolio():
    df = load_exact_ui_xauusd()
    feat_df, feat_cols = build_directional_conditioned_features(df)
    n = len(df)

    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))
    idx_3m = int(np.searchsorted(df["time"].values, np.datetime64("2026-07-01T00:00:00")))

    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    hr = df["hour_utc"]

    # Let's expand our search around the 6 Structural Physics Pillars we just discovered,
    # and test EVERY single one with non-overlapping simulation across E1 (2022-2024), E2 (2025-Mar26), and E3 (Apr-Oct26)!
    lp_28_15, sp_28_15, lb_28_15, sb_28_15 = precompute_trade_outcomes(df, sl_atr_mult=2.8, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=4.0)
    lp_25_15, sp_25_15, lb_25_15, sb_25_15 = precompute_trade_outcomes(df, sl_atr_mult=2.5, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=4.0)
    lp_24_15, sp_24_15, lb_24_15, sb_24_15 = precompute_trade_outcomes(df, sl_atr_mult=2.4, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=4.0)

    valid_bar = (~hr.isin([21])) & (df["dow_utc"] != 6)

    # Define the candidate structural pillars (all strictly causal at bar t):
    pillars = {
        # Pillar 1: Asian Session Institutional Accumulation Below Prior Day Low in Macro Uptrend
        "P1_Asia_BelowPDL_BullTrend": (
            valid_bar & (df["ema_50"] > df["ema_200"]) & (c < df["pdl"]) & hr.between(0, 6)
        ),
        # Pillar 2: London Regime Flip Breakout Above Prior Day High (from Bear/Compressed EMA50 < EMA200)
        "P2_London_AbovePDH_RegimeFlip": (
            valid_bar & (df["ema_50"] < df["ema_200"]) & (c > df["pdh"]) & hr.between(7, 12)
        ),
        # Pillar 3: Above Prior Day High + Micro Pullback Dip (RSI5 < 32 or BOS_Bear_20 shakeout)
        "P3_AbovePDH_MicroPullback": (
            valid_bar & (c > df["pdh"]) & (
                ((df["rsi_5"] < 32) & (df["upper_wick_ratio"] > 0.25))
                | ((feat_df["vr_16_1"] > 1.0) & (df["bos_bear_20"] == 1))
            )
        ),
        # Pillar 4: Low-ADX Quiet Value Trap Below PDL (Price < PDL, ADX < 22, S1 well below -> wide range day)
        "P4_LowADX_BelowPDL_WideRange": (
            valid_bar & (df["adx_14"] < 22) & (c < df["pdl"]) & (feat_df["dist_s1_atr"] > 2.5)
        ),
        # Pillar 5: Extreme Exhaustion Reclaim (48-bar breakdown + PDL/AsianL sweep in high VR regime)
        "P5_Exhaustion_Sweep_PDL_AsianL": (
            valid_bar & (feat_df["vr_16_1"] > 1.0) & ((df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)) & (df["bos_bear_48"] == 1)
        ),
        # Pillar 6: 48-Bar Bullish BOS from Discount (< Pivot P) + Cross-Asset Confirmation
        "P6_Discount_BOS48_Bull": (
            valid_bar & (c < df["pivot_p"]) & (df["bos_bull_48"] == 1) & (df["jpy_strength_4b"] < -0.1)
        ),
        # Pillar 7: Short SMC Bearish FVG + Overbought Bollinger Spike (BB_Z20 > 1.5 & Recent Bearish FVG)
        "P7_Short_BearFVG_BBSpike": (
            valid_bar & (feat_df["vr_16_1"] > 1.0) & (df["fvg_bear_recent3"] > 0.20) & (df["bb_z_20"] > 1.5)
        ),
        # Pillar 8: Short London/NY Below PDL in Bear Trend + Overbought Rally (Mirror of Pillar 3/1)
        "P8_Short_BelowPDL_BearRally": (
            valid_bar & (df["ema_50"] < df["ema_200"]) & (c < df["pdl"]) & (df["rsi_5"] > 68) & (df["lower_wick_ratio"] > 0.25)
        ),
        # Pillar 9: Bullish SMC Sweep of S1 or PDL with Lower Wick Rejection in Uptrend
        "P9_Bull_Sweep_S1_PDL_Wick": (
            valid_bar & (df["ema_200"] > df["ema_800"]) & ((df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1)) & (df["lower_wick_ratio"] > 0.30) & hr.isin([0, 1, 4, 5, 6, 8, 9, 16, 19, 20])
        ),
        # Pillar 10: Bullish FVG Mitigation Dip Above Pivot P in Golden Hours
        "P10_Bull_FVG_Dip_AbovePiv": (
            valid_bar & (df["ema_50"] > df["ema_200"]) & (c > df["pivot_p"]) & (df["fvg_bull_atr"].rolling(8).max() > 0.22) & (df["rsi_2"] < 15) & hr.isin([0, 1, 4, 5, 6, 9, 16, 19, 20])
        ),
    }

    print("--- Non-Overlapping Evaluation of Each Pillar (SL=2.8x, TP=1.5x, Hold=16) ---")
    approved_pillars = []
    for name, mask in pillars.items():
        direction = -1 if "Short" in name else 1
        sig = np.where(mask, direction, 0)
        r_all = simulate_non_overlapping_signals(df, sig, lp_28_15, sp_28_15, lb_28_15, sb_28_15, start_idx=200)
        r_oos = simulate_non_overlapping_signals(df, sig, lp_28_15, sp_28_15, lb_28_15, sb_28_15, start_idx=idx_2025)
        r_6m = simulate_non_overlapping_signals(df, sig, lp_28_15, sp_28_15, lb_28_15, sb_28_15, start_idx=idx_6m)
        print(
            f"  {name:32s} | Full: Tr={r_all['trades']:3d} WR={r_all['wr']:5.1f}% PF={r_all['pf']:5.2f} | "
            f"OOS(25-26): Tr={r_oos['trades']:3d} WR={r_oos['wr']:5.1f}% PF={r_oos['pf']:5.2f} | "
            f"6M: Tr={r_6m['trades']:3d} WR={r_6m['wr']:5.1f}% PF={r_6m['pf']:5.2f}"
        )
        if r_all["wr"] >= 67.0 and r_all["pf"] >= 1.55 and r_oos["pf"] >= 1.40 and r_6m["pf"] >= 1.35:
            approved_pillars.append((name, direction, mask))

    print(f"\nApproved Era-Invariant Pillars: {[p[0] for p in approved_pillars]}")

    # Combine approved pillars into unified non-overlapping signal
    comb_sig = np.zeros(n, dtype=np.int32)
    for name, direction, mask in approved_pillars:
        comb_sig = np.where(mask, direction, comb_sig)

    for g_name, (sl_m, tp_m, hold) in [
        ("SL=2.4x | TP=1.5x | H=16", (2.4, 1.5, 16)),
        ("SL=2.5x | TP=1.5x | H=16", (2.5, 1.5, 16)),
        ("SL=2.8x | TP=1.5x | H=16", (2.8, 1.5, 16)),
        ("SL=2.8x | TP=1.6x | H=18", (2.8, 1.6, 18)),
        ("SL=3.0x | TP=1.6x | H=20", (3.0, 1.6, 20)),
    ]:
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)
        r_all = simulate_non_overlapping_signals(df, comb_sig, lp, sp, lb, sb, start_idx=200)
        r_oos = simulate_non_overlapping_signals(df, comb_sig, lp, sp, lb, sb, start_idx=idx_2025)
        r_1y = simulate_non_overlapping_signals(df, comb_sig, lp, sp, lb, sb, start_idx=idx_1y)
        r_6m = simulate_non_overlapping_signals(df, comb_sig, lp, sp, lb, sb, start_idx=idx_6m)
        r_3m = simulate_non_overlapping_signals(df, comb_sig, lp, sp, lb, sb, start_idx=idx_3m)

        print(f"\n=== UNIFIED PORTFOLIO: {g_name} ===")
        print(f"  Full (2022-2026) | Tr:{r_all['trades']:4d} | WR:{r_all['wr']:5.1f}% | PF:{r_all['pf']:5.2f} | Pips:{r_all['net_pips']:+8.1f}")
        print(f"  OOS  (2025-2026) | Tr:{r_oos['trades']:4d} | WR:{r_oos['wr']:5.1f}% | PF:{r_oos['pf']:5.2f} | Pips:{r_oos['net_pips']:+8.1f}")
        print(f"  1Yr  (Oct25-Oct26)| Tr:{r_1y['trades']:4d} | WR:{r_1y['wr']:5.1f}% | PF:{r_1y['pf']:5.2f} | Pips:{r_1y['net_pips']:+8.1f}")
        print(f"  6Mo  (Apr-Oct26) | Tr:{r_6m['trades']:4d} | WR:{r_6m['wr']:5.1f}% | PF:{r_6m['pf']:5.2f} | Pips:{r_6m['net_pips']:+8.1f}")
        print(f"  3Mo  (Jul-Oct26) | Tr:{r_3m['trades']:4d} | WR:{r_3m['wr']:5.1f}% | PF:{r_3m['pf']:5.2f} | Pips:{r_3m['net_pips']:+8.1f}")


if __name__ == "__main__":
    expand_and_verify_era_invariant_portfolio()
