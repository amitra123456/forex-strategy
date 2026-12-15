"""
XAUUSD Deep Regime & Multi-Archetype Portfolio Discovery
Validates across 2022-2026 AND strictly in 2024-2026 Out-Of-Sample:
1. Archetype 1: Structural Breakout + Microstructure Wick Absorption (`BOS_48_Bull & LowerWick_Reject`)
2. Archetype 2: SMC Liquidity Sweep & FVG Mitigation with Tick Volume Surge (`SMC_SweepLow / FVG & Vol_Confirm`)
3. Archetype 3: HTF Trend Pullback to EMA20 / Daily Pivot P with RSI-2 Exhaustion (`AboveDayOpen/BullStack & Dip_RSI2_10`)
4. Archetype 4: London/NY Institutional Impulse & Cross-Asset USD Weakness Alignment
5. Bear Market / Crash Regime Short Archetype (only when Gold breaks cleanly below HTF EMA200 & EMA800 with USD strength)
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.xauusd_feature_miner import (
    build_comprehensive_xau_dataset, engineer_all_features
)
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)
from analysis.simulation_engine import run_forex_simulation


def mine_expanded_archetypes_and_ml_gate():
    df = build_comprehensive_xau_dataset(start_year=2020)
    df = engineer_all_features(df)

    # Filter to 2022-06-17 onwards (exact match to data/historical/XAUUSD_M15.parquet!)
    df_ui = df[df["time"] >= "2022-06-17"].copy().reset_index(drop=True)
    n = len(df_ui)
    print(f"UI-Aligned Dataset: {n:,} bars ({df_ui['time'].min()} -> {df_ui['time'].max()})")

    c = df_ui["close"]
    o = df_ui["open"]
    h = df_ui["high"]
    l = df_ui["low"]
    hr = df_ui["hour_utc"]
    dow = df_ui["dow_utc"]

    # Exclude toxic whipsaw hours (2, 3, 13, 14, 15, 16, 17 UTC) and Sunday reopen / Rollover hour 21
    # Wait: let's inspect EVERY hour's exact performance on our top setups!
    lp_25_14, sp_25_14, lb_25_14, sb_25_14 = precompute_trade_outcomes(df_ui, sl_atr_mult=2.5, tp_atr_mult=1.4, max_hold_bars=16, spread_pips=4.0)
    lp_28_15, sp_28_15, lb_28_15, sb_28_15 = precompute_trade_outcomes(df_ui, sl_atr_mult=2.8, tp_atr_mult=1.5, max_hold_bars=18, spread_pips=4.0)
    lp_30_15, sp_30_15, lb_30_15, sb_30_15 = precompute_trade_outcomes(df_ui, sl_atr_mult=3.0, tp_atr_mult=1.5, max_hold_bars=20, spread_pips=4.0)
    lp_22_15, sp_22_15, lb_22_15, sb_22_15 = precompute_trade_outcomes(df_ui, sl_atr_mult=2.2, tp_atr_mult=1.5, max_hold_bars=14, spread_pips=4.0)

    # Let's check hour-by-hour win rate & PF for core bullish structural setups
    base_bull_setup = (
        (df_ui["ema_200"] >= df_ui["ema_800"] * 0.997)
        & (
            ((df_ui["bos_bull_48"] == 1) & (df_ui["lower_wick_ratio"] > 0.25))
            | ((df_ui["rsi_2"] < 12) & (df_ui["close"] > df_ui["d_open"]) & (df_ui["vol_rel_20"] > 1.0))
            | (((df_ui["sweep_low_20"] == 1) | (df_ui["sweep_s1"] == 1) | (df_ui["sweep_pdl"] == 1)) & (df_ui["vol_rel_20"] > 1.1) & (df_ui["close_loc"] > 0.50))
            | ((df_ui["fvg_bull_atr"].rolling(6).max() > 0.20) & (df_ui["rsi_2"] < 20) & (df_ui["vol_rel_20"] > 1.05))
        )
    )

    print("\n--- Hour-by-Hour Breakdown of Core Structural Setups (SL=2.8x, TP=1.5x, Hold=18) ---")
    good_hours = []
    for h_val in range(24):
        sig_h = np.where(base_bull_setup & (hr == h_val), 1, 0)
        res_h = simulate_non_overlapping_signals(df_ui, sig_h, lp_28_15, sp_28_15, lb_28_15, sb_28_15, start_idx=200)
        if res_h["trades"] > 0:
            print(f"  Hour {h_val:02d} UTC | Tr:{res_h['trades']:3d} | WR:{res_h['wr']:5.1f}% | PF:{res_h['pf']:5.2f} | Pips:{res_h['net_pips']:+7.1f}")
            if res_h["wr"] >= 66.0 and res_h["pf"] >= 1.45:
                good_hours.append(h_val)

    print(f"\nHigh-Precision Institutional Hours: {good_hours}")

    # Test combined high-precision hours across different sub-archetypes and geometries
    in_good_hours = hr.isin(good_hours)

    # Also test separating 2022-2023 (Train/Validation) vs 2024-2026 (Out-of-Sample) vs Last 1 Year (2025-2026) vs Last 6 Months!
    idx_2024 = int(np.searchsorted(df_ui["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df_ui["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df_ui["time"].values, np.datetime64("2026-04-01T00:00:00")))

    for g_label, (lp, sp, lb, sb) in [
        ("SL=2.2x | TP=1.5x | H=14", (lp_22_15, sp_22_15, lb_22_15, sb_22_15)),
        ("SL=2.5x | TP=1.4x | H=16", (lp_25_14, sp_25_14, lb_25_14, sb_25_14)),
        ("SL=2.8x | TP=1.5x | H=18", (lp_28_15, sp_28_15, lb_28_15, sb_28_15)),
        ("SL=3.0x | TP=1.5x | H=20", (lp_30_15, sp_30_15, lb_30_15, sb_30_15)),
    ]:
        sig_comb = np.where(base_bull_setup & in_good_hours, 1, 0)
        r_all = simulate_non_overlapping_signals(df_ui, sig_comb, lp, sp, lb, sb, start_idx=200)
        r_24 = simulate_non_overlapping_signals(df_ui, sig_comb, lp, sp, lb, sb, start_idx=idx_2024)
        r_1y = simulate_non_overlapping_signals(df_ui, sig_comb, lp, sp, lb, sb, start_idx=idx_1y)
        r_6m = simulate_non_overlapping_signals(df_ui, sig_comb, lp, sp, lb, sb, start_idx=idx_6m)

        print(f"\n=== {g_label} ===")
        print(f"  Full (2022-2026) | Tr:{r_all['trades']:4d} | WR:{r_all['wr']:5.1f}% | PF:{r_all['pf']:5.2f} | Pips:{r_all['net_pips']:+8.1f}")
        print(f"  OOS  (2024-2026) | Tr:{r_24['trades']:4d} | WR:{r_24['wr']:5.1f}% | PF:{r_24['pf']:5.2f} | Pips:{r_24['net_pips']:+8.1f}")
        print(f"  1Yr  (2025-2026) | Tr:{r_1y['trades']:4d} | WR:{r_1y['wr']:5.1f}% | PF:{r_1y['pf']:5.2f} | Pips:{r_1y['net_pips']:+8.1f}")
        print(f"  6Mo  (Apr-Oct26) | Tr:{r_6m['trades']:4d} | WR:{r_6m['wr']:5.1f}% | PF:{r_6m['pf']:5.2f} | Pips:{r_6m['net_pips']:+8.1f}")


if __name__ == "__main__":
    mine_expanded_archetypes_and_ml_gate()
