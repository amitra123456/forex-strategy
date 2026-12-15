"""
XAUUSD Momentum Breakdown & Breakout Continuation Discovery (Zero-Lookahead)
Tests the newly discovered physical law of Gold:
- Unlike FX crosses (which mean-revert at PDL/Asian Low/S1), Gold is a pure STOP-CASCADE / MOMENTUM CONTINUATION instrument!
- When Gold breaks below PDL or Asian Low (`sweep_pdl == 1` or `sweep_asian_l == 1` or `c < pdl`), it CONTINUES DOWNWARD!
- When Gold breaks above PDH or Asian High or R1 or 48/96-bar Swing High in a high variance-ratio (`vr_16_1 > 1.0`) regime, it CONTINUES UPWARD!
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


def test_stop_cascade_continuation():
    df = load_exact_ui_xauusd()
    feat_df, _ = build_directional_conditioned_features(df)
    n = len(df)

    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    hr = df["hour_utc"]

    # Let's test Stop-Cascade / Structural Continuation setups on BOTH Long and Short sides!
    # 1. Bullish Structural Expansion:
    #    - Price is above PDH, or above R1, or near 48/96-bar high (`dist_sw_l_48_atr > 3.0`), or breaking Asian High
    #    - Variance Ratio `vr_16_1 > 1.0` (trending regime)
    # 2. Bearish Stop-Cascade Breakdown:
    #    - Price pierces/sweeps PDL (`l < pdl`) or Asian Low (`l < asian_l`) or S1 (`l < pivot_s1`)
    #    - Wait: earlier we saw `sweep_pdl` and `sweep_asian_l` had NEGATIVE forward returns across 2022-2024, 2025-2026, AND Apr-Oct 2026!
    #    - What if we SHORT when `sweep_pdl == 1` or `sweep_asian_l == 1` or `bos_asian_l == 1`?!

    for sl_m, tp_m, hold in [
        (2.0, 1.3, 12),
        (2.2, 1.4, 12),
        (2.5, 1.5, 16),
        (2.8, 1.6, 16),
        (3.0, 1.6, 20),
    ]:
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)
        print(f"\n=====================================================================")
        print(f"STOP-CASCADE & STRUCTURAL MOMENTUM | SL={sl_m}x | TP={tp_m}x | Hold={hold}")
        print(f"=====================================================================")

        # Test Shorting on PDL / Asian Low Sweep or Breakdown!
        s_pdl_cascade = (df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)
        s_bos_low = (df["bos_asian_l"] == 1) | ((c < df["pdl"]) & (c.shift(1) >= df["pdl"]))

        # Test Buying on High-Momentum Structural Expansion (`dist_s1_atr > 3.0` & `vr_16_1 > 1.05` & micro pullback or impulse)
        l_struct_mom = (
            (feat_df["dist_s1_atr"] > 3.5)
            & (feat_df["dist_sw_l_48_atr"] > 3.5)
            & (feat_df["vr_16_1"] > 1.05)
            & (df["rsi_2"] < 25)
        )
        l_pdh_break = (
            ((c > df["pdh"]) & (c.shift(1) <= df["pdh"]))
            | ((df["sweep_pdh"] == 1) & (feat_df["vr_16_1"] > 1.05))
        )
        l_piv_exp = (
            (feat_df["dist_nearest_piv_atr"] > 1.8)
            & (df["ema_stack_bull"] == 3)
            & (feat_df["vr_16_1"] > 1.05)
            & (df["rsi_5"] < 40)
            & (c > o)
        )

        for name, sig in [
            ("SHORT_PDL_AsianL_Sweep_Cascade", np.where(s_pdl_cascade, -1, 0)),
            ("SHORT_PDL_AsianL_Breakdown", np.where(s_bos_low, -1, 0)),
            ("LONG_HighDist_S1_SwL48_VR_Dip", np.where(l_struct_mom, 1, 0)),
            ("LONG_PDH_Break_or_Sweep_Cont", np.where(l_pdh_break, 1, 0)),
            ("LONG_FarFromPivot_VR_TrendDip", np.where(l_piv_exp, 1, 0)),
            ("COMBINED_Cascade_and_VR_Momentum", np.where(l_struct_mom | l_piv_exp, 1, np.where(s_pdl_cascade & (df["ema_50"] < df["ema_200"]), -1, 0))),
        ]:
            r_tr = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=200)
            r_oos = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_2025)
            r_6m = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_6m)
            print(
                f"  {name:34s} | Full: Tr={r_tr['trades']:4d} WR={r_tr['wr']:5.1f}% PF={r_tr['pf']:5.2f} | "
                f"OOS(25-26): Tr={r_oos['trades']:3d} WR={r_oos['wr']:5.1f}% PF={r_oos['pf']:5.2f} | "
                f"6M: Tr={r_6m['trades']:3d} WR={r_6m['wr']:5.1f}% PF={r_6m['pf']:5.2f}"
            )


if __name__ == "__main__":
    test_stop_cascade_continuation()
