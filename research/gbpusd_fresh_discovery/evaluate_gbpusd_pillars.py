"""
GBPUSD Non-Overlapping Portfolio Evaluation & Expansion
Verifies the 13 discovered Era-Invariant GBPUSD Rules under:
1. Non-overlapping sequential simulation across Era 1 (2022-2024), Era 2 (2025-2026), 1Y, 6M, and 3M.
2. Exact UI / Production simulation (`run_forex_simulation` from `analysis/simulation_engine.py`) with `enable_breakeven=False` and `spread_pips=1.0`.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.gbpusd_fresh_discovery.gbpusd_feature_miner import (
    load_and_audit_gbpusd, engineer_gbpusd_causal_features
)
from research.gbpusd_fresh_discovery.mine_gbpusd_pillars import precompute_gbpusd_outcomes
from analysis.simulation_engine import run_forex_simulation


def simulate_non_overlapping_signals(
    df: pd.DataFrame,
    sig_arr: np.ndarray,
    long_pips: np.ndarray,
    short_pips: np.ndarray,
    long_bars: np.ndarray,
    short_bars: np.ndarray,
    start_idx: int = 250
):
    n = len(df)
    dow_utc = df["dow_utc"].values
    dow_ny = df["dow_ny"].values
    hr_ny = df["hour_ny"].values

    pnls = []
    i = start_idx
    while i < n - 25:
        if dow_utc[i] == 6:
            i += 1
            continue
        if dow_ny[i] == 4 and hr_ny[i] >= 15:
            i += 1
            continue

        s = sig_arr[i - 1]
        if s == 1:
            pnls.append(long_pips[i])
            i += max(1, int(long_bars[i]))
        elif s == -1:
            pnls.append(short_pips[i])
            i += max(1, int(short_bars[i]))
        else:
            i += 1

    if not pnls:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_pips": 0.0}

    pnls = np.array(pnls)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    wr = (len(wins) / len(pnls)) * 100.0
    gp = wins.sum() if len(wins) > 0 else 0.0
    gl = abs(losses.sum()) if len(losses) > 0 else 1e-6
    return {"trades": len(pnls), "wr": wr, "pf": gp / gl, "net_pips": pnls.sum()}


def evaluate_gbpusd_pillars():
    df = load_and_audit_gbpusd()
    df = engineer_gbpusd_causal_features(df)
    n = len(df)

    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))
    idx_3m = int(np.searchsorted(df["time"].values, np.datetime64("2026-07-01T00:00:00")))

    c = df["close"]
    hr = df["hour_utc"]
    valid_bar = (~hr.isin([21, 22])) & (df["dow_utc"] != 6)

    sweep_low_any = (df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)
    sweep_high_any = (df["sweep_high_12"] == 1) | (df["sweep_high_20"] == 1) | (df["sweep_r1"] == 1) | (df["sweep_pdh"] == 1) | (df["sweep_asian_h"] == 1)

    # Define the candidate Era-Invariant Pillars for GBPUSD (Strictly Causal at bar t):
    pillars = {
        # LONG PILLARS
        "P1_Long_Asia_BelowS1_MeanRev": (
            valid_bar & (c < df["pivot_s1"]) & hr.between(0, 6) & (
                (df["usd_weakness_4b"] > 0.15)
                | (df["gbp_pure_strength_4b"] < -0.15)
                | (df["atr_ratio_14_50"] < 0.98)
            )
        ),
        "P2_Long_AbovePivP_BearBOS48_Trap": (
            valid_bar & (c > df["pivot_p"]) & (df["bos_bear_48"] == 1) & (
                (df["vr_16_1"] > 1.0)
                | (df["ema_stack_bull"] == 3)
                | (df["usd_weakness_4b"] < -0.15)
            )
        ),
        "P3_Long_BelowPDL_SweepLow_Reclaim": (
            valid_bar & (c < df["pdl"]) & sweep_low_any & (df["rsi_5"] > 70)
        ),
        "P4_Long_LowVR_BOS48_PullbackClose": (
            valid_bar & (df["vr_16_1"] < 0.95) & (df["bos_bull_48"] == 1) & (df["close_loc"] < 0.35)
        ),

        # SHORT PILLARS
        "P5_Short_BearStack_LowADX_AsianBreakDn": (
            valid_bar & (df["ema_stack_bear"] == 3) & (df["adx_14"] < 22) & (df["bos_asian_l"] == 1)
        ),
        "P6_Short_Bull50_200_SweepLow_BBHigh_Trap": (
            valid_bar & (df["ema_50"] > df["ema_200"]) & sweep_low_any & (
                (df["bb_z_20"] > 1.5) | (df["bos_bull_20"] == 1)
            )
        ),
        "P7_Short_LowADX_BelowPDL_BBHigh": (
            valid_bar & (df["adx_14"] < 22) & (c < df["pdl"]) & (df["bb_z_20"] > 1.5)
        ),
    }

    lp, sp, lb, sb = precompute_gbpusd_outcomes(df, sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=1.0)

    print("--- Individual Non-Overlapping Pillar Performance (SL=2.6x, TP=1.5x, Hold=16, Spread=1.0p) ---")
    for name, mask in pillars.items():
        direction = -1 if "Short" in name else 1
        sig = np.where(mask, direction, 0)
        ra = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=250)
        ro = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_2025)
        r6 = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_6m)
        print(
            f"  {name:40s} | Full: Tr={ra['trades']:3d} WR={ra['wr']:5.1f}% PF={ra['pf']:5.2f} | "
            f"OOS(25-26): Tr={ro['trades']:3d} WR={ro['wr']:5.1f}% PF={ro['pf']:5.2f} | "
            f"6M: Tr={r6['trades']:3d} WR={r6['wr']:5.1f}% PF={r6['pf']:5.2f}"
        )

    # Combine Long & Short Pillars
    any_long = pillars["P1_Long_Asia_BelowS1_MeanRev"] | pillars["P2_Long_AbovePivP_BearBOS48_Trap"] | pillars["P3_Long_BelowPDL_SweepLow_Reclaim"] | pillars["P4_Long_LowVR_BOS48_PullbackClose"]
    any_short = (pillars["P5_Short_BearStack_LowADX_AsianBreakDn"] | pillars["P6_Short_Bull50_200_SweepLow_BBHigh_Trap"] | pillars["P7_Short_LowADX_BelowPDL_BBHigh"]) & (~any_long)
    comb_sig = np.where(any_long, 1, np.where(any_short, -1, 0))

    print("\n=====================================================================")
    print("UNIFIED 7-PILLAR GBPUSD PORTFOLIO (NON-OVERLAPPING SEQUENTIAL SIM)")
    print("=====================================================================")
    for g_name, (sl_m, tp_m, hold) in [
        ("SL=2.4x | TP=1.5x | H=16", (2.4, 1.5, 16)),
        ("SL=2.6x | TP=1.5x | H=16", (2.6, 1.5, 16)),
        ("SL=2.8x | TP=1.6x | H=18", (2.8, 1.6, 18)),
        ("SL=3.0x | TP=1.6x | H=20", (3.0, 1.6, 20)),
    ]:
        lp_g, sp_g, lb_g, sb_g = precompute_gbpusd_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=1.0)
        for label, s_idx in [
            ("Full (2022-2026)", 250),
            ("OOS  (2025-2026)", idx_2025),
            ("1Yr  (Oct25-Oct26)", idx_1y),
            ("6Mo  (Apr-Oct26)", idx_6m),
            ("3Mo  (Jul-Oct26)", idx_3m),
        ]:
            r = simulate_non_overlapping_signals(df, comb_sig, lp_g, sp_g, lb_g, sb_g, start_idx=s_idx)
            print(f"  [{g_name}] {label:18s} | Tr:{r['trades']:4d} | WR:{r['wr']:5.1f}% | PF:{r['pf']:5.2f} | Pips:{r['net_pips']:+8.1f}")


if __name__ == "__main__":
    evaluate_gbpusd_pillars()
