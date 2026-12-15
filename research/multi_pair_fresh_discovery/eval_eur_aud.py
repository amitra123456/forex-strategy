"""
Evaluates EURUSD and AUDUSD Era-Invariant Pillars in `run_forex_simulation`
across Full (2022-2026), 1Y, 6M, and 3M horizons.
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

from research.multi_pair_fresh_discovery.mine_4pairs import (
    load_and_engineer_pair, precompute_outcomes, PAIR_CONFIGS
)
from analysis.simulation_engine import run_forex_simulation


def evaluate_eurusd():
    symbol = "EURUSD"
    df = load_and_engineer_pair(symbol)
    n = len(df)
    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))
    idx_3m = int(np.searchsorted(df["time"].values, np.datetime64("2026-07-01T00:00:00")))

    c = df["close"]
    hr = df["hour_utc"]
    dow = df["dow_utc"]
    next_dow = dow.shift(-1).fillna(0).astype(int)
    valid_bar = (~hr.isin([21, 22])) & (dow != 6) & (next_dow != 6)

    sweep_high_any = (
        (df["sweep_high_12"] == 1) | (df["sweep_high_20"] == 1)
        | (df["sweep_r1"] == 1) | (df["sweep_pdh"] == 1) | (df["sweep_asian_h"] == 1)
    )
    sweep_low_any = (
        (df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1)
        | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)
    )

    # Candidate Pillars for EURUSD
    pillars = {
        "P1_Long_BullStack_LowVR_BearTrap": (1, valid_bar & (df["ema_stack_bull"] == 3) & (df["vr_16_1"] < 0.95) & (df["bos_bear_48"] == 1)),
        "P2_Long_Bull50_200_BelowS1_USDWeak": (1, valid_bar & (df["ema_50"] > df["ema_200"]) & (c < df["pivot_s1"]) & (df["basket_bull_4b"] > 0.15)),
        "P3_Long_HighVR_FVGBull_BBLow": (1, valid_bar & (df["vr_16_1"] > 1.0) & (df["fvg_net_8b"] > 0.35) & (df["bb_z_20"] < -1.5)),
        "P4_Short_BelowPivP_SweepHigh_AsianBreakDn": (-1, valid_bar & ((df["ema_50"] < df["ema_200"]) | (c < df["pivot_p"])) & sweep_high_any & (df["bos_asian_l"] == 1)),
        "P5_Short_BelowS1_RSI5gt70_VolOrGold": (-1, valid_bar & (c < df["pivot_s1"]) & (df["rsi_5"] > 70) & ((df["vol_hour_rel"] > 1.10) | (df["pure_base_4b"] > 0.15))),
    }

    lp, sp = precompute_outcomes(df, symbol)
    out_l = np.roll(lp, -1)
    out_s = np.roll(sp, -1)

    print("=====================================================================")
    print("EURUSD INDIVIDUAL PILLARS")
    print("=====================================================================")
    for name, (d, m) in pillars.items():
        mask = m.values.copy()
        mask[:250] = False
        mask[n - 25:] = False
        arr = out_l if d == 1 else out_s
        p_all = arr[mask]
        p_6m = arr[idx_6m:n - 25][mask[idx_6m:n - 25]]
        pf_all = p_all[p_all > 0].sum() / (abs(p_all[p_all <= 0].sum()) + 1e-5)
        pf_6m = p_6m[p_6m > 0].sum() / (abs(p_6m[p_6m <= 0].sum()) + 1e-5)
        print(f"{name:42s} | Full: {len(p_all):3d} ({(p_all>0).mean()*100:4.1f}%, {pf_all:4.2f}PF) | 6M: {len(p_6m):2d} ({(p_6m>0).mean()*100:4.1f}%, {pf_6m:4.2f}PF)")


def evaluate_audusd():
    symbol = "AUDUSD"
    df = load_and_engineer_pair(symbol)
    n = len(df)
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    c = df["close"]
    hr = df["hour_utc"]
    dow = df["dow_utc"]
    next_dow = dow.shift(-1).fillna(0).astype(int)
    valid_bar = (~hr.isin([21, 22])) & (dow != 6) & (next_dow != 6)

    pillars = {
        "P1_Long_Bull50_200_BelowS1_CNHStrong": (1, valid_bar & (df["ema_50"] > df["ema_200"]) & (c < df["pivot_s1"]) & (df["pure_base_4b"] > 0.15)),
        "P2_Long_FVGBull_Oversold_CNHStrong": (1, valid_bar & (df["fvg_bull_atr"].rolling(6).max() > 0.18) & ((df["rsi_5"] < 30) | (df["bb_z_20"] < -1.5)) & (df["pure_base_4b"] > 0.15)),
        "P3_Long_BelowPivP_FVGBearExhaust_AsianBrkUp": (1, valid_bar & (c < df["pivot_p"]) & (df["fvg_net_8b"] < -0.35) & (df["bos_asian_h"] == 1)),
        "P4_Long_RSI2lt15_StrongClose_CNHStrong": (1, valid_bar & (df["rsi_2"] < 15) & (df["close_loc"] > 0.65) & (df["pure_base_4b"] > 0.15)),
        "P5_Short_BelowPDL_BullTrap_AUDNZDWeak": (-1, valid_bar & (c < df["pdl"]) & (df["bos_bull_20"] == 1) & (df["leg1_4b"] < -0.15)),
        "P6_Short_AbovePivP_FVGBullTrap_AsianBrkDn": (-1, valid_bar & (c > df["pivot_p"]) & (df["fvg_bull_atr"].rolling(6).max() > 0.18) & (df["bos_asian_l"] == 1)),
    }

    lp, sp = precompute_outcomes(df, symbol)
    out_l = np.roll(lp, -1)
    out_s = np.roll(sp, -1)

    print("\n=====================================================================")
    print("AUDUSD INDIVIDUAL PILLARS")
    print("=====================================================================")
    for name, (d, m) in pillars.items():
        mask = m.values.copy()
        mask[:250] = False
        mask[n - 25:] = False
        arr = out_l if d == 1 else out_s
        p_all = arr[mask]
        p_6m = arr[idx_6m:n - 25][mask[idx_6m:n - 25]]
        pf_all = p_all[p_all > 0].sum() / (abs(p_all[p_all <= 0].sum()) + 1e-5)
        pf_6m = p_6m[p_6m > 0].sum() / (abs(p_6m[p_6m <= 0].sum()) + 1e-5)
        print(f"{name:44s} | Full: {len(p_all):3d} ({(p_all>0).mean()*100:4.1f}%, {pf_all:4.2f}PF) | 6M: {len(p_6m):2d} ({(p_6m>0).mean()*100:4.1f}%, {pf_6m:4.2f}PF)")


if __name__ == "__main__":
    evaluate_eurusd()
    evaluate_audusd()
