"""
XAUUSD Deep Exit & Microstructure Physics:
Why do 65% WR setups drop to PF 1.10 under blind fixed hold, and how do:
1. Rolling Alpha Conviction Exit (permitted by GEMINI.md!)
2. Shorter Tactical Hold Horizon (e.g. MaxHold = 4, 6, 8 bars vs 16 bars)
3. Midpoint / Early Exhaustion De-Risking
4. Multi-Timeframe (M5 + M15 + H1) Order Flow & SMC/Pivot Alignment
transform the Win Rate and Profit Factor?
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
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)
from analysis.simulation_engine import run_forex_simulation


def analyze_horizon_and_exit_physics():
    df = load_exact_ui_xauusd()
    n = len(df)
    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    # Wait: what happens when a trade is held for 1, 2, 3, 4, 6, 8, 12, 16 bars on XAUUSD?
    # Let's test different (SL_ATR, TP_ATR, Max_Hold_Bars) combinations across our structural setups!
    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    hr = df["hour_utc"]

    # Look at `L7_BB_Oversold_Reclaim` (which had 73.1% WR in 22-24 and 78.8% WR, 2.40 PF in 25-26 @ Hr 02!)
    # and `L8_Asian_Sweep_or_Break` (78.6% WR in 22-24 and 90.0% WR, 13.86 PF in 25-26!)
    # Why did those two setups generalize so phenomenally in 2025-2026 while `L1_BOS_Wick` degraded?
    # Because `L1_BOS_Wick` buys AFTER a 20-bar breakout (buying high into resistance!), which in 2025-2026's $100/day wide whipsaw regime gets faded!
    # Whereas `L7_BB_Oversold_Reclaim` and `L8_Asian_Sweep_or_Break` buy AFTER a liquidity sweep / oversold flush once the reversal candle closes strong (`close_loc > 0.60`)!

    print("=====================================================================")
    print("HYPOTHESIS TEST: BUYING BREAKOUTS vs BUYING LIQUIDITY SWEEP RECLAIMS")
    print("=====================================================================")

    # Let's test this exact insight across ALL hours (or active liquidity sessions):
    # What if we NEVER chase breakouts on XAUUSD, and ONLY trade:
    # 1. Liquidity Sweep Reclaims (price sweeps prior N-bar low / Pivot S1 / PDL / Asian Low or stretches below BB lower band, AND closes strong in the upper half of the bar, aligned with HTF trend or USD weakness)
    # 2. Mirror Short Liquidity Sweep Rejections (price sweeps prior N-bar high / Pivot R1 / PDH / Asian High or stretches above BB upper band, AND closes weak in the lower half of the bar, aligned with HTF bear trend or USD strength)

    # Let's test a grid of (SL_ATR, TP_ATR, Max_Hold) on Pure Reclaim Setups!
    # Define Pure Reclaim / Exhaustion Reversal Setups:
    bull_regime = (df["ema_50"] > df["ema_200"]) | ((df["ema_200"] > df["ema_800"]) & (c > df["pivot_p"]))
    bear_regime = (df["ema_50"] < df["ema_200"]) & (df["ema_200"] < df["ema_800"]) & (c < df["pivot_p"])

    # Let's test across different TP / SL / MaxHold geometries!
    for sl_m, tp_m, hold in [
        (1.5, 1.0, 6),
        (1.8, 1.1, 8),
        (2.0, 1.2, 8),
        (2.0, 1.2, 10),
        (2.2, 1.2, 10),
        (2.5, 1.2, 12),
        (2.5, 1.4, 12),
        (2.0, 1.5, 12),
    ]:
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)

        # Test several Reclaim / Exhaustion variations
        reclaim_setups = {
            "R1_BB_Oversold_Reclaim_Bull": (
                bull_regime & (df["bb_z_20"].shift(1) < -1.8) & (c > o) & (df["close_loc"] > 0.60)
            ),
            "R2_SMC_SweepLow_StrongClose": (
                bull_regime & ((df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1))
                & (c > o) & (df["close_loc"] > 0.65)
            ),
            "R3_RSI2_Extreme_TurnUp": (
                bull_regime & (df["rsi_2"].shift(1) < 10) & (c > df["high"].shift(1)) & (df["close_loc"] > 0.60)
            ),
            "R4_FVG_Support_Bounce": (
                bull_regime & (df["fvg_bull_atr"].rolling(10).max() > 0.25) & (df["rsi_2"].shift(1) < 20) & (c > o) & (df["close_loc"] > 0.65)
            ),
            "R5_Pivot_Support_Reclaim": (
                bull_regime & ((df["dist_pivot_p_atr"].abs() < 0.8) | (df["dist_s1_atr"].abs() < 0.8)) & (df["rsi_5"].shift(1) < 30) & (c > df["high"].shift(1)) & (df["close_loc"] > 0.65)
            ),
        }

        print(f"\n--- Geometry: SL={sl_m:.1f}x | TP={tp_m:.1f}x | Hold={hold:2d} ---")
        for rname, rmask in reclaim_setups.items():
            sig = np.where(rmask & (~hr.isin([21, 22])), 1, 0)
            r_tr = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=200)
            r_oos = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_2025)
            r_6m = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_6m)
            print(
                f"  {rname:28s} | Full: Tr={r_tr['trades']:4d} WR={r_tr['wr']:5.1f}% PF={r_tr['pf']:5.2f} | "
                f"OOS(25-26): Tr={r_oos['trades']:3d} WR={r_oos['wr']:5.1f}% PF={r_oos['pf']:5.2f} | "
                f"6M: Tr={r_6m['trades']:3d} WR={r_6m['wr']:5.1f}% PF={r_6m['pf']:5.2f}"
            )


if __name__ == "__main__":
    analyze_horizon_and_exit_physics()
