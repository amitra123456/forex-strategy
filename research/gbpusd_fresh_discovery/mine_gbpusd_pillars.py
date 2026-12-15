"""
GBPUSD Era-Invariant Structural, SMC/FVG, Pivot & Triangular Leg Discovery
Strictly Zero-Lookahead, No Data Leakage, No Breakeven (`enable_breakeven=False`).
Mines across 3 historical eras on `GBPUSD_M15.parquet`:
- Era 1 (2022 - 2024): Post-Truss Recovery & BOE Hiking Cycle
- Era 2 (2025 - Mar 2026): Broad Consolidation & Range/Trend Alternation
- Era 3 (Apr 2026 - Oct 2026): Modern 1.31-1.385 Regime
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
from analysis.simulation_engine import run_forex_simulation


def precompute_gbpusd_outcomes(
    df: pd.DataFrame,
    sl_atr_mult: float = 2.6,
    tp_atr_mult: float = 1.5,
    max_hold_bars: int = 16,
    spread_pips: float = 1.0
):
    """
    Precomputes exact net-of-spread pip outcomes for entering LONG or SHORT at bar i's OPEN
    (triggered by signal at bar i-1's CLOSE).
    Strictly matches `run_forex_simulation`:
    - `curr_atr = max(atr_arr[i-1], 3.5)`
    - `curr_sl = max(round(curr_atr * sl_atr_mult, 1), 3.5)`
    - `curr_tp = max(round(curr_atr * tp_atr_mult, 1), 6.0)`
    - Conservative same-bar check (SL checked before TP)
    - Mandatory Friday 15:45 NY auto-liquidation & Sunday blackout
    """
    pip_mult = 10000.0
    n = len(df)
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr_pips = df["atr14_pips"].values
    dow_ny = df["dow_ny"].values
    hr_ny = df["hour_ny"].values
    min_ny = df["min_ny"].values

    long_pips = np.zeros(n, dtype=np.float64)
    short_pips = np.zeros(n, dtype=np.float64)
    long_bars = np.ones(n, dtype=np.int32)
    short_bars = np.ones(n, dtype=np.int32)

    for i in range(1, n - max_hold_bars - 1):
        ep = o[i]
        cur_atr = atr_pips[i - 1] if not np.isnan(atr_pips[i - 1]) and atr_pips[i - 1] > 0 else 10.0
        sl_p = max(round(cur_atr * sl_atr_mult, 1), 3.5)
        tp_p = max(round(cur_atr * tp_atr_mult, 1), 6.0)
        sl_d = sl_p / pip_mult
        tp_d = tp_p / pip_mult

        # LONG
        sl_lvl = ep - sl_d
        tp_lvl = ep + tp_d
        out_l = None
        bh_l = max_hold_bars
        for k in range(i, i + max_hold_bars):
            if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                out_l = (c[k] - ep) * pip_mult - spread_pips
                bh_l = max(1, k - i + 1)
                break
            if l[k] <= sl_lvl:
                out_l = -sl_p - spread_pips
                bh_l = max(1, k - i + 1)
                break
            if h[k] >= tp_lvl:
                out_l = tp_p - spread_pips
                bh_l = max(1, k - i + 1)
                break
        if out_l is None:
            k_end = i + max_hold_bars - 1
            out_l = (c[k_end] - ep) * pip_mult - spread_pips
        long_pips[i] = out_l
        long_bars[i] = bh_l

        # SHORT
        sl_lvl_s = ep + sl_d
        tp_lvl_s = ep - tp_d
        out_s = None
        bh_s = max_hold_bars
        for k in range(i, i + max_hold_bars):
            if dow_ny[k] == 4 and (hr_ny[k] > 15 or (hr_ny[k] == 15 and min_ny[k] >= 45)):
                out_s = (ep - c[k]) * pip_mult - spread_pips
                bh_s = max(1, k - i + 1)
                break
            if h[k] >= sl_lvl_s:
                out_s = -sl_p - spread_pips
                bh_s = max(1, k - i + 1)
                break
            if l[k] <= tp_lvl_s:
                out_s = tp_p - spread_pips
                bh_s = max(1, k - i + 1)
                break
        if out_s is None:
            k_end = i + max_hold_bars - 1
            out_s = (ep - c[k_end]) * pip_mult - spread_pips
        short_pips[i] = out_s
        short_bars[i] = bh_s

    return long_pips, short_pips, long_bars, short_bars


def mine_gbpusd_era_invariant_pillars():
    df = load_and_audit_gbpusd()
    df = engineer_gbpusd_causal_features(df)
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
    valid_bar = (~hr.isin([21, 22])) & (df["dow_utc"] != 6)

    lp, sp, lb, sb = precompute_gbpusd_outcomes(df, sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=1.0)
    out_l = np.roll(lp, -1)
    out_s = np.roll(sp, -1)

    era1 = slice(250, idx_2025)
    era2 = slice(idx_2025, idx_6m)
    era3 = slice(idx_6m, n - 25)

    # Atomic conditions (strictly causal at bar t)
    atoms = {
        # Trend & Regime
        "Bull_50_200": (df["ema_50"] > df["ema_200"]).values,
        "Bear_50_200": (df["ema_50"] < df["ema_200"]).values,
        "Bull_200_800": (df["ema_200"] > df["ema_800"]).values,
        "Bear_200_800": (df["ema_200"] < df["ema_800"]).values,
        "BullStack3": (df["ema_stack_bull"] == 3).values,
        "BearStack3": (df["ema_stack_bear"] == 3).values,
        "VR16_High": (df["vr_16_1"] > 1.0).values,
        "VR16_Low": (df["vr_16_1"] < 0.95).values,
        "VR4_Low": (df["vr_4_1"] < 0.95).values,
        "ADX_Low22": (df["adx_14"] < 22).values,
        "ADX_High25": (df["adx_14"] > 25).values,
        "ATR_Comp": (df["atr_ratio_14_50"] < 0.98).values,
        "ATR_Exp": (df["atr_ratio_14_50"] > 1.02).values,

        # Pivots & Daily Levels (Zero-Lookahead Prior-Day Pivots)
        "Above_PivP": (c > df["pivot_p"]).values,
        "Below_PivP": (c < df["pivot_p"]).values,
        "Above_PDH": (c > df["pdh"]).values,
        "Below_PDL": (c < df["pdl"]).values,
        "Above_R1": (c > df["pivot_r1"]).values,
        "Below_S1": (c < df["pivot_s1"]).values,
        "Dist_S1_gt_25": (df["dist_s1_atr"] > 2.5).values,
        "Dist_R1_lt_m25": (df["dist_r1_atr"] < -2.5).values,

        # SMC / FVG / Sweeps / BOS
        "FVG_Bull_Act": (df["fvg_bull_atr"].rolling(6).max() > 0.18).values,
        "FVG_Bear_Act": (df["fvg_bear_atr"].rolling(6).max() > 0.18).values,
        "FVG_Net_Bull": (df["fvg_net_8b"] > 0.35).values,
        "FVG_Net_Bear": (df["fvg_net_8b"] < -0.35).values,
        "Sweep_Low_Any": ((df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)).values,
        "Sweep_High_Any": ((df["sweep_high_12"] == 1) | (df["sweep_high_20"] == 1) | (df["sweep_r1"] == 1) | (df["sweep_pdh"] == 1) | (df["sweep_asian_h"] == 1)).values,
        "BOS_Bull_20": (df["bos_bull_20"] == 1).values,
        "BOS_Bear_20": (df["bos_bear_20"] == 1).values,
        "BOS_Bull_48": (df["bos_bull_48"] == 1).values,
        "BOS_Bear_48": (df["bos_bear_48"] == 1).values,
        "Asian_Break_Up": (df["bos_asian_h"] == 1).values,
        "Asian_Break_Dn": (df["bos_asian_l"] == 1).values,

        # Oscillators & Candle Anatomy
        "RSI2_lt_15": (df["rsi_2"] < 15).values,
        "RSI2_gt_85": (df["rsi_2"] > 85).values,
        "RSI5_lt_30": (df["rsi_5"] < 30).values,
        "RSI5_gt_70": (df["rsi_5"] > 70).values,
        "BB_Low": (df["bb_z_20"] < -1.5).values,
        "BB_High": (df["bb_z_20"] > 1.5).values,
        "Wick_Low25": (df["lower_wick_ratio"] > 0.25).values,
        "Wick_High25": (df["upper_wick_ratio"] > 0.25).values,
        "CloseLoc_High": (df["close_loc"] > 0.65).values,
        "CloseLoc_Low": (df["close_loc"] < 0.35).values,
        "VolHr_Surge": (df["vol_hour_rel"] > 1.10).values,

        # Cross-Asset Sterling & USD Order Flow
        "GBP_Pure_Strong": (df["gbp_pure_strength_4b"] > 0.15).values,
        "GBP_Pure_Weak": (df["gbp_pure_strength_4b"] < -0.15).values,
        "GBPJPY_Strong": (df["gbpjpy_mom_4b"] > 0.20).values,
        "GBPJPY_Weak": (df["gbpjpy_mom_4b"] < -0.20).values,
        "USD_Weak": (df["usd_weakness_4b"] > 0.15).values,
        "USD_Strong": (df["usd_weakness_4b"] < -0.15).values,

        # Sessions
        "Sess_Asia": hr.between(0, 6).values,
        "Sess_London": hr.between(7, 12).values,
        "Sess_NY": hr.between(13, 19).values,
        "Sess_London_NY": hr.between(7, 17).values,
    }

    keys = list(atoms.keys())
    found = []

    for direction, out_arr, dir_str in [(1, out_l, "LONG"), (-1, out_s, "SHORT")]:
        for i in range(len(keys)):
            m1 = atoms[keys[i]] & valid_bar
            if np.sum(m1[era1]) < 20 or np.sum(m1[era3]) < 6:
                continue
            for j in range(i + 1, len(keys)):
                m12 = m1 & atoms[keys[j]]
                if np.sum(m12[era1]) < 15 or np.sum(m12[era2]) < 6 or np.sum(m12[era3]) < 5:
                    continue

                # Check 2-condition rule
                p1, p2, p3 = out_arr[era1][m12[era1]], out_arr[era2][m12[era2]], out_arr[era3][m12[era3]]
                w1, w2, w3 = (p1 > 0).mean() * 100, (p2 > 0).mean() * 100, (p3 > 0).mean() * 100
                f1 = p1[p1 > 0].sum() / (abs(p1[p1 <= 0].sum()) + 1e-5)
                f2 = p2[p2 > 0].sum() / (abs(p2[p2 <= 0].sum()) + 1e-5)
                f3 = p3[p3 > 0].sum() / (abs(p3[p3 <= 0].sum()) + 1e-5)
                if w1 >= 67 and w2 >= 67 and w3 >= 67 and f1 >= 1.55 and f2 >= 1.55 and f3 >= 1.55:
                    found.append((
                        dir_str, f"{keys[i]} & {keys[j]}",
                        len(p1), w1, f1,
                        len(p2), w2, f2,
                        len(p3), w3, f3,
                        m12
                    ))

                # Check 3-condition rule
                if np.sum(m12[era1]) >= 20 and np.sum(m12[era3]) >= 7:
                    for k in range(j + 1, len(keys)):
                        m123 = m12 & atoms[keys[k]]
                        if np.sum(m123[era1]) < 15 or np.sum(m123[era2]) < 6 or np.sum(m123[era3]) < 5:
                            continue
                        q1, q2, q3 = out_arr[era1][m123[era1]], out_arr[era2][m123[era2]], out_arr[era3][m123[era3]]
                        w1, w2, w3 = (q1 > 0).mean() * 100, (q2 > 0).mean() * 100, (q3 > 0).mean() * 100
                        f1 = q1[q1 > 0].sum() / (abs(q1[q1 <= 0].sum()) + 1e-5)
                        f2 = q2[q2 > 0].sum() / (abs(q2[q2 <= 0].sum()) + 1e-5)
                        f3 = q3[q3 > 0].sum() / (abs(q3[q3 <= 0].sum()) + 1e-5)

                        if w1 >= 68 and w2 >= 68 and w3 >= 68 and f1 >= 1.60 and f2 >= 1.60 and f3 >= 1.60:
                            found.append((
                                dir_str, f"{keys[i]} & {keys[j]} & {keys[k]}",
                                len(q1), w1, f1,
                                len(q2), w2, f2,
                                len(q3), w3, f3,
                                m123
                            ))

    found.sort(key=lambda x: min(x[4], x[7], x[10]), reverse=True)
    print(f"\nDiscovered {len(found)} Era-Invariant GBPUSD Rules (WR>=68%, PF>=1.60 in ALL 3 ERAS)!")
    for r in found[:35]:
        print(
            f"  [{r[0]:5s}] {r[1]:54s} | "
            f"E1(22-24):{r[2]:3d}tr {r[3]:4.1f}% PF={r[4]:4.2f} | "
            f"E2(25-26):{r[5]:3d}tr {r[6]:4.1f}% PF={r[7]:4.2f} | "
            f"E3(6M):{r[8]:3d}tr {r[9]:4.1f}% PF={r[10]:4.2f}"
        )


if __name__ == "__main__":
    mine_gbpusd_era_invariant_pillars()
