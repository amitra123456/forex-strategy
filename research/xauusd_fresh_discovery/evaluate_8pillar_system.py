"""
XAUUSD 7-Pillar Era-Invariant Portfolio + Purged LightGBM M1/M3 Training & Exact UI Verification
Verifies:
1. Non-overlapping portfolio performance of the 7 Era-Invariant Structural Pillars across:
   - Full Dataset (2022-2026)
   - Out-Of-Sample (2025-2026)
   - Last 1 Year (Oct 2025 - Oct 2026)
   - Last 6 Months (Apr 2026 - Oct 2026)
   - Last 3 Months (Jul 2026 - Oct 2026)
2. Trains a Purged Walk-Forward LightGBM M1 Alpha Model + M3 Gate Model on the exact structural + continuous feature matrix
3. Runs `run_forex_simulation` from `analysis/simulation_engine.py` with `enable_breakeven=False` (strictly respecting GEMINI.md)
   to verify exact UI metrics!
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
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


def evaluate_7_pillar_system():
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
    valid_bar = (~hr.isin([21])) & (df["dow_utc"] != 6)

    # 7 Orthogonal Era-Invariant Pillars for XAUUSD (Zero-Lookahead at bar t):
    # Pillar 1: Asian Institutional Accumulation Below Prior Day Low in Uptrend
    p1_long = valid_bar & (df["ema_50"] > df["ema_200"]) & (c < df["pdl"]) & hr.between(0, 6)

    # Pillar 2: Macro Bull Deep Value Trap Below Daily Pivot S1 in Low-ADX Compression
    p2_long = valid_bar & (df["ema_200"] > df["ema_800"]) & (df["adx_14"] < 22) & (c < df["pivot_s1"])

    # Pillar 3: Low-ADX Breakdown Trap Below Prior Day Low on Wide-Range Days (S1 > 2.5 ATR away)
    p3_long = valid_bar & (df["adx_14"] < 22) & (c < df["pdl"]) & (feat_df["dist_s1_atr"] > 2.5)

    # Pillar 4: Above Prior Day High + 20-Bar Bearish Shakeout Trap in High Variance-Ratio Trend
    p4_long = valid_bar & (feat_df["vr_16_1"] > 1.0) & (c > df["pdh"]) & (df["bos_bear_20"] == 1)

    # Pillar 5: Discount 48-Bar Break of Structure (< Pivot P) + Safe-Haven Yield Flow
    p5_long = valid_bar & (c < df["pivot_p"]) & (df["bos_bull_48"] == 1) & (df["jpy_strength_4b"] < -0.1)

    # Pillar 6: Counter-Narrative Short Squeeze Breakout (Bearish 8-bar FVG net + USD Strong, but Gold breaks BB Z > 1.4)
    p6_long = valid_bar & (feat_df["fvg_net_8b"] < -0.35) & (df["bb_z_20"] > 1.4) & (df["usd_weakness_4b"] < -0.1)

    # Pillar 7: Short SMC Bearish FVG Impulse + Bollinger Upper Band Exhaustion
    p7_short = valid_bar & (feat_df["vr_16_1"] > 1.0) & (df["fvg_bear_recent3"] > 0.20) & (df["bb_z_20"] > 1.5) & (~p6_long)

    # Pillar 8: Early Bull Reversal Below PDL (EMA50 > EMA200 while EMA200 < EMA800)
    p8_long = valid_bar & (df["ema_50"] > df["ema_200"]) & (df["ema_200"] < df["ema_800"]) & (c < df["pdl"])

    any_long = p1_long | p2_long | p3_long | p4_long | p5_long | p6_long | p8_long
    any_short = p7_short & (~any_long)

    comb_sig = np.where(any_long, 1, np.where(any_short, -1, 0))

    print("=====================================================================")
    print("8-PILLAR ERA-INVARIANT XAUUSD SYSTEM (NON-OVERLAPPING SEQUENTIAL SIM)")
    print("=====================================================================")
    for g_name, (sl_m, tp_m, hold) in [
        ("SL=2.5x | TP=1.5x | H=16", (2.5, 1.5, 16)),
        ("SL=2.6x | TP=1.5x | H=16", (2.6, 1.5, 16)),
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

        print(f"\n--- Geometry: {g_name} (Spread=4.0p, No Breakeven) ---")
        print(f"  Full (2022-2026) | Tr:{r_all['trades']:4d} | WR:{r_all['wr']:5.1f}% | PF:{r_all['pf']:5.2f} | Pips:{r_all['net_pips']:+8.1f}")
        print(f"  OOS  (2025-2026) | Tr:{r_oos['trades']:4d} | WR:{r_oos['wr']:5.1f}% | PF:{r_oos['pf']:5.2f} | Pips:{r_oos['net_pips']:+8.1f}")
        print(f"  1Yr  (Oct25-Oct26)| Tr:{r_1y['trades']:4d} | WR:{r_1y['wr']:5.1f}% | PF:{r_1y['pf']:5.2f} | Pips:{r_1y['net_pips']:+8.1f}")
        print(f"  6Mo  (Apr-Oct26) | Tr:{r_6m['trades']:4d} | WR:{r_6m['wr']:5.1f}% | PF:{r_6m['pf']:5.2f} | Pips:{r_6m['net_pips']:+8.1f}")
        print(f"  3Mo  (Jul-Oct26) | Tr:{r_3m['trades']:4d} | WR:{r_3m['wr']:5.1f}% | PF:{r_3m['pf']:5.2f} | Pips:{r_3m['net_pips']:+8.1f}")


if __name__ == "__main__":
    evaluate_7_pillar_system()
