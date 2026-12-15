"""
XAUUSD Deep Regime, Session, Structural & Asymmetry Subspace Miner
Finds exact conditional combinations of:
- Session / Hour of Day (Tokyo, London Open, London-NY Overlap, NY Afternoon)
- Macro Regime (Gold Structural Bull Trend vs Correction vs Range)
- SMC / Liquidity Sweeps / FVG / Pivots / Microstructure Absorption
- Cross-Asset Dollar & JPY Real-Yield Tailwinds
- Barrier Geometry & Rolling Conviction Exits
that achieve >= 70% Win Rate and >= 1.75 Profit Factor Out-Of-Sample.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from xauusd_feature_miner import build_comprehensive_xau_dataset, engineer_all_features
from mine_archetypes import precompute_trade_outcomes, simulate_non_overlapping_signals


def mine_high_precision_subspaces():
    df = build_comprehensive_xau_dataset(start_year=2022)
    df = engineer_all_features(df)
    n = len(df)

    # First, let's understand the directional drift & barrier physics of Gold across 2022-2026
    # Test asymmetric & symmetric barrier geometries with NO breakeven, 4.0p spread
    geometries = [
        # (sl_atr, tp_atr, max_hold)
        (1.8, 1.2, 12),
        (2.0, 1.3, 12),
        (2.2, 1.4, 12),
        (2.5, 1.5, 16),
        (2.5, 1.6, 16),
        (2.8, 1.6, 16),
        (3.0, 1.7, 20),
        (2.0, 1.5, 16),
        (2.2, 1.6, 16),
    ]

    # Precompute candidate atomic conditions (at signal bar t)
    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    hr = df["hour_utc"]

    # Sessions
    s_tokyo = hr.between(1, 6)
    s_london = hr.between(7, 11)
    s_ny_overlap = hr.between(12, 16)
    s_london_ny = hr.between(7, 16)
    s_all_active = hr.between(1, 18)

    # Trend / Structural Filters
    bull_macro = (df["ema_200"] > df["ema_800"]) & (df["slope_ema800_atr"] > 0)
    bull_med = (df["ema_50"] > df["ema_200"]) & (df["slope_ema200_atr"] > 0)
    bull_full = (df["ema_stack_bull"] == 3) & (df["slope_ema200_atr"] > 0.02)

    bear_macro = (df["ema_200"] < df["ema_800"]) & (df["slope_ema800_atr"] < 0)
    bear_med = (df["ema_50"] < df["ema_200"]) & (df["slope_ema200_atr"] < 0)
    bear_full = (df["ema_stack_bear"] == 3) & (df["slope_ema200_atr"] < -0.02)

    # Pivot & Day Open Structure
    above_piv = c > df["pivot_p"]
    below_piv = c < df["pivot_p"]
    above_dopen = c > df["d_open"]
    below_dopen = c < df["d_open"]

    # Cross-Asset USD & Real-Yield Tailwind
    usd_bull_gold = (df["usd_weakness_4b"] > 0.0) & (df["jpy_strength_4b"] > -0.2)
    usd_bear_gold = (df["usd_weakness_4b"] < 0.0) & (df["jpy_strength_4b"] < 0.2)

    # Microstructure & SMC Triggers (Long)
    trig_long = {
        "L1_RSI2_Dip15_BullStack": bull_full & (df["rsi_2"] < 15) & (df["dist_ema200_atr"] > 0.5),
        "L2_RSI2_Dip25_Wick_BullStack": bull_full & (df["rsi_2"] < 25) & (df["lower_wick_ratio"] > 0.30),
        "L3_RSI5_Dip30_Reclaim_Piv": bull_med & above_piv & (df["rsi_5"].shift(1) < 30) & (c > o) & (df["close_loc"] > 0.60),
        "L4_SMC_Sweep20_or_S1_Bull": bull_macro & ((df["sweep_low_20"] == 1) | (df["sweep_low_12"] == 1) | (df["sweep_s1"] == 1)) & (df["close_loc"] > 0.55),
        "L5_SMC_FVG_Pullback_Bull": bull_full & (df["fvg_bull_atr"].rolling(8).max() > 0.20) & (df["rsi_2"] < 20) & (c > df["ema_50"]),
        "L6_BB_Lower_Touch_BullMacro": bull_macro & (df["bb_z_20"] < -1.8) & (df["lower_wick_ratio"] > 0.25) & (df["rsi_14"] > 35),
        "L7_Asian_High_Break_Retest": s_london_ny & bull_med & (c > df["asian_h"]) & (df["dist_asian_h_atr"].between(0.0, 1.2)) & (df["rsi_2"] < 30),
        "L8_Absorption_Wick_USD_Tailwind": bull_med & (df["bull_absorption"] > 0.6) & (df["close_loc"] > 0.60) & usd_bull_gold,
    }

    trig_short = {
        "S1_RSI2_Spike85_BearStack": bear_full & (df["rsi_2"] > 85) & (df["dist_ema200_atr"] < -0.5),
        "S2_RSI2_Spike75_Wick_BearStack": bear_full & (df["rsi_2"] > 75) & (df["upper_wick_ratio"] > 0.30),
        "S3_RSI5_Spike70_Reject_Piv": bear_med & below_piv & (df["rsi_5"].shift(1) > 70) & (c < o) & (df["close_loc"] < 0.40),
        "S4_SMC_Sweep20_or_R1_Bear": bear_macro & ((df["sweep_high_20"] == 1) | (df["sweep_high_12"] == 1) | (df["sweep_r1"] == 1)) & (df["close_loc"] < 0.45),
        "S5_SMC_FVG_Pullback_Bear": bear_full & (df["fvg_bear_atr"].rolling(8).max() > 0.20) & (df["rsi_2"] > 80) & (c < df["ema_50"]),
        "S6_BB_Upper_Touch_BearMacro": bear_macro & (df["bb_z_20"] > 1.8) & (df["upper_wick_ratio"] > 0.25) & (df["rsi_14"] < 65),
        "S7_Asian_Low_Break_Retest": s_london_ny & bear_med & (c < df["asian_l"]) & (df["dist_asian_l_atr"].between(-1.2, 0.0)) & (df["rsi_2"] > 70),
        "S8_Absorption_Wick_USD_Tailwind": bear_med & (df["bear_absorption"] > 0.6) & (df["close_loc"] < 0.40) & usd_bear_gold,
    }

    for sl_m, tp_m, hold in geometries:
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)
        print(f"\n=====================================================================")
        print(f"SUBSPACE SCAN | SL={sl_m:.1f}x ATR | TP={tp_m:.1f}x ATR | Hold={hold} bars")
        print(f"=====================================================================")

        for k_l, k_s in zip(trig_long.keys(), trig_short.keys()):
            cond_l = trig_long[k_l] & s_all_active
            cond_s = trig_short[k_s] & s_all_active
            sig_both = np.where(cond_l, 1, np.where(cond_s, -1, 0))
            sig_l_only = np.where(cond_l, 1, 0)

            res_b = simulate_non_overlapping_signals(df, sig_both, lp, sp, lb, sb)
            res_l = simulate_non_overlapping_signals(df, sig_l_only, lp, sp, lb, sb)

            print(f"  [BOTH] {k_l[:26]:26s} | Tr:{res_b['trades']:4d} | WR:{res_b['wr']:5.1f}% | PF:{res_b['pf']:5.2f} | Pips:{res_b['net_pips']:+8.1f}")
            print(f"  [LONG] {k_l[:26]:26s} | Tr:{res_l['trades']:4d} | WR:{res_l['wr']:5.1f}% | PF:{res_l['pf']:5.2f} | Pips:{res_l['net_pips']:+8.1f}")


if __name__ == "__main__":
    mine_high_precision_subspaces()
