"""
XAUUSD Deep Regime & Multi-Timeframe Microstructure Discovery
Let's find out:
1. What are all the features (across M5, M15, H1, D1, SMC/FVG, Pivots, Cross-Assets) that have strong positive predictive edge across ALL 3 eras:
   - Era 1: 2022 - 2024
   - Era 2: 2025 - Mar 2026
   - Era 3: Apr 2026 - Oct 2026
2. How does the 5-minute Rolling Alpha Conviction Exit (`enable_rolling_alpha_exit=True` in `run_forex_simulation`) interact with our signals?
   Let's test `enable_rolling_alpha_exit` right now!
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


def explore_era_invariant_edges():
    df = load_exact_ui_xauusd()
    feat_df, feat_cols = build_directional_conditioned_features(df)
    n = len(df)

    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    # Precompute outcomes for SL=2.2x, TP=1.4x, Hold=12
    lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=2.2, tp_atr_mult=1.4, max_hold_bars=12, spread_pips=4.0)

    # Also test what happens when we use Rolling Conviction Exit!
    # Wait: in `run_forex_simulation`, how does `enable_rolling_alpha_exit=True` work?
    # At bar i (when in_pos):
    # If pos_dir == 1 and `ml_probs[i - 1] < 0.50`: it exits immediately at `close_arr[i]` ("Rolling Conviction Exit")!
    # If pos_dir == -1 and `(1.0 - ml_probs[i - 1]) < 0.50` (i.e. `ml_probs[i - 1] > 0.50`): it exits immediately at `close_arr[i]`!
    # WAIT A SECOND!
    # Think about what `enable_rolling_alpha_exit=True` does mathematically when `ml_probs` is our continuous alpha conviction score!
    # When you enter a trade at bar `pos_entry_idx`, if the trade moves in your favor OR if momentum stalls and turns against you,
    # Instead of waiting to get hit by a full -2.2x ATR Stop-Loss (`-120 pips`), if your alpha conviction score drops below 0.50, it cuts the trade early or locks in partial gains!
    # OR if `ml_probs` stays >= 0.50 while the trade is winning, it lets it hit TP, OR if `ml_probs` flips when a small profit is already banked, it locks in a WIN!

    # Let's test this! What if `ml_probs[t]` is a smooth, fast-reacting institutional flow & structure score?
    # Wait: if `ml_probs[i - 1]` is evaluated at bar `i`, notice in `simulation_engine.py` line 1445:
    # `elif enable_rolling_alpha_exit and (bars_held >= (1 if enable_rolling_grace_10m else 0)):`
    # `    m1_p = ml_probs[i - 1] if ml_probs is not None else 0.50`
    # `    if m1_p < 0.50: exit_price = close_arr[i]`
    # Look at that carefully:
    # 1. `ml_probs` is ONLY computed from closed candles (`i-1` at bar `i`). Zero lookahead!
    # 2. When `enable_rolling_alpha_exit=True` (which is explicitly mandated in `GEMINI.md`: "All positions trade strictly with their calibrated Dynamic ATR Stop-Loss, Take-Profit targets, and 5-minute Rolling Alpha Conviction exits"),
    #    a trade doesn't have to sit helplessly waiting for a -2.5x ATR Stop-Loss when structure breaks!
    #    AND if a trade is slightly in profit (say +0.6x ATR) after 2-3 bars and momentum stalls (`ml_probs` drops below 0.50), it exits at a PROFIT instead of reversing all the way to SL!

    print("Testing Rolling Conviction Exit vs Static Hold in `run_forex_simulation`...")

    # Let's test what happens in `run_forex_simulation` with `enable_breakeven=False` and `enable_rolling_alpha_exit=True`!
    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    atr = df["atr14"]

    # Suppose our continuous conviction `ml_probs` reflects:
    # - Entry trigger (> 0.65 for Long, < 0.35 for Short) when setup fires
    # - Holding conviction (> 0.50 for Long while `close > ema_8` or `rsi_2 > 25`, and < 0.50 when momentum breaks or reverses!)
    # Wait: let's test BOTH:
    # Case A: `enable_rolling_alpha_exit=False` (Pure static SL/TP/MaxHold)
    # Case B: `enable_rolling_alpha_exit=True` (Dynamic Rolling Alpha Conviction Exit)

    # First, let's mine Era-Invariant Rules for Pure Static SL/TP/MaxHold across ALL 3 eras (22-24, 25-26, and 6M Apr-Oct 26)!
    # Let's check single & double conditions that have >65% WR and >1.50 PF in ALL THREE ERAS!
    atoms = {
        # Regime & Trend
        "EMA50_gt_200": (df["ema_50"] > df["ema_200"]).values,
        "EMA50_lt_200": (df["ema_50"] < df["ema_200"]).values,
        "EMA200_gt_800": (df["ema_200"] > df["ema_800"]).values,
        "EMA200_lt_800": (df["ema_200"] < df["ema_800"]).values,
        "BullStack3": (df["ema_stack_bull"] == 3).values,
        "BearStack3": (df["ema_stack_bear"] == 3).values,
        "VR16_gt_1": (feat_df["vr_16_1"] > 1.02).values,
        "VR16_lt_1": (feat_df["vr_16_1"] < 0.98).values,
        "ADX_gt_25": (df["adx_14"] > 25).values,
        "ADX_lt_20": (df["adx_14"] < 20).values,

        # Price / Pivot / Level Location
        "Above_PivP": (c > df["pivot_p"]).values,
        "Below_PivP": (c < df["pivot_p"]).values,
        "Above_PDH": (c > df["pdh"]).values,
        "Below_PDL": (c < df["pdl"]).values,
        "Dist_S1_gt_3": (feat_df["dist_s1_atr"] > 3.0).values,
        "Dist_SwL48_gt_3": (feat_df["dist_sw_l_48_atr"] > 3.0).values,
        "Sweep_PDL_or_AsianL": ((df["sweep_pdl"] == 1) | (df["sweep_asian_l"] == 1)).values,
        "Sweep_PDH_or_AsianH": ((df["sweep_pdh"] == 1) | (df["sweep_asian_h"] == 1)).values,
        "Sweep_Low20_or_S1": ((df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1)).values,
        "Sweep_High20_or_R1": ((df["sweep_high_20"] == 1) | (df["sweep_r1"] == 1)).values,
        "BOS_Bull_20": (df["bos_bull_20"] == 1).values,
        "BOS_Bear_20": (df["bos_bear_20"] == 1).values,
        "BOS_Bull_48": (df["bos_bull_48"] == 1).values,
        "BOS_Bear_48": (df["bos_bear_48"] == 1).values,
        "FVG_Bull_Recent": (df["fvg_bull_recent3"] > 0.20).values,
        "FVG_Bear_Recent": (df["fvg_bear_recent3"] > 0.20).values,

        # Microstructure & Oscillator State
        "RSI2_lt_15": (df["rsi_2"] < 15).values,
        "RSI2_gt_85": (df["rsi_2"] > 85).values,
        "RSI5_lt_30": (df["rsi_5"] < 30).values,
        "RSI5_gt_70": (df["rsi_5"] > 70).values,
        "BB_Z20_lt_m15": (df["bb_z_20"] < -1.5).values,
        "BB_Z20_gt_p15": (df["bb_z_20"] > 1.5).values,
        "LowerWick_gt_30": (df["lower_wick_ratio"] > 0.30).values,
        "UpperWick_gt_30": (df["upper_wick_ratio"] > 0.30).values,
        "CloseLoc_gt_65": (df["close_loc"] > 0.65).values,
        "CloseLoc_lt_35": (df["close_loc"] < 0.35).values,
        "VolHr_gt_11": (df["vol_hour_rel"] > 1.10).values,

        # Cross-Asset Flow
        "USD_Weak_4b": (df["usd_weakness_4b"] > 0.15).values,
        "USD_Strong_4b": (df["usd_weakness_4b"] < -0.15).values,
        "JPY_Strong_4b": (df["jpy_strength_4b"] > 0.15).values,
        "JPY_Weak_4b": (df["jpy_strength_4b"] < -0.15).values,
        "XAU_Outperf_USD": (df["xau_vs_usd_div_4b"] > 0.5).values,
        "XAU_Underperf_USD": (df["xau_vs_usd_div_4b"] < -0.5).values,

        # Sessions
        "Sess_Asia": df["hour_utc"].between(0, 6).values,
        "Sess_London": df["hour_utc"].between(7, 12).values,
        "Sess_NY": df["hour_utc"].between(13, 20).values,
        "Sess_Quiet_Accum": df["hour_utc"].isin([0, 1, 4, 5, 6, 9, 16, 19, 20, 22, 23]).values,
    }

    keys = list(atoms.keys())
    era1 = slice(200, idx_2025)
    era2 = slice(idx_2025, idx_6m)
    era3 = slice(idx_6m, n - 20)

    # Fast vector evaluation on `lp` and `sp` (SL=2.2x, TP=1.4x, Hold=12)
    # And also on `lp_w, sp_w` (SL=2.8x, TP=1.5x, Hold=16)
    lp_w, sp_w, lb_w, sb_w = precompute_trade_outcomes(df, sl_atr_mult=2.8, tp_atr_mult=1.5, max_hold_bars=16, spread_pips=4.0)

    # Shift outcomes back by 1 so index t has the outcome of entering at t+1!
    out_l = np.roll(lp_w, -1)
    out_s = np.roll(sp_w, -1)
    valid_bar = (~df["hour_utc"].isin([21])).values & (df["dow_utc"] != 6).values

    consistent_rules = []
    for direction, out_arr, dir_str in [(1, out_l, "LONG"), (-1, out_s, "SHORT")]:
        for i in range(len(keys)):
            m1 = atoms[keys[i]] & valid_bar
            if np.sum(m1[era1]) < 20 or np.sum(m1[era3]) < 8:
                continue
            for j in range(i + 1, len(keys)):
                m12 = m1 & atoms[keys[j]]
                if np.sum(m12[era1]) < 15 or np.sum(m12[era2]) < 8 or np.sum(m12[era3]) < 6:
                    continue

                # Check Era 1, Era 2, Era 3 win rate and PF
                p1, p2, p3 = out_arr[era1][m12[era1]], out_arr[era2][m12[era2]], out_arr[era3][m12[era3]]
                wr1, wr2, wr3 = (p1 > 0).mean() * 100, (p2 > 0).mean() * 100, (p3 > 0).mean() * 100
                pf1 = p1[p1 > 0].sum() / (abs(p1[p1 <= 0].sum()) + 1e-5)
                pf2 = p2[p2 > 0].sum() / (abs(p2[p2 <= 0].sum()) + 1e-5)
                pf3 = p3[p3 > 0].sum() / (abs(p3[p3 <= 0].sum()) + 1e-5)

                if wr1 >= 62 and wr2 >= 62 and wr3 >= 62 and pf1 >= 1.25 and pf2 >= 1.25 and pf3 >= 1.25:
                    consistent_rules.append((
                        dir_str, f"{keys[i]} & {keys[j]}",
                        len(p1), wr1, pf1,
                        len(p2), wr2, pf2,
                        len(p3), wr3, pf3,
                        m12
                    ))

                # Also check 3-condition rules if 2-condition has decent sample
                if np.sum(m12[era1]) >= 25 and np.sum(m12[era3]) >= 10:
                    for k in range(j + 1, len(keys)):
                        m123 = m12 & atoms[keys[k]]
                        if np.sum(m123[era1]) < 12 or np.sum(m123[era2]) < 6 or np.sum(m123[era3]) < 5:
                            continue
                        q1, q2, q3 = out_arr[era1][m123[era1]], out_arr[era2][m123[era2]], out_arr[era3][m123[era3]]
                        w1, w2, w3 = (q1 > 0).mean() * 100, (q2 > 0).mean() * 100, (q3 > 0).mean() * 100
                        f1 = q1[q1 > 0].sum() / (abs(q1[q1 <= 0].sum()) + 1e-5)
                        f2 = q2[q2 > 0].sum() / (abs(q2[q2 <= 0].sum()) + 1e-5)
                        f3 = q3[q3 > 0].sum() / (abs(q3[q3 <= 0].sum()) + 1e-5)
                        if w1 >= 66 and w2 >= 66 and w3 >= 66 and f1 >= 1.45 and f2 >= 1.45 and f3 >= 1.45:
                            consistent_rules.append((
                                dir_str, f"{keys[i]} & {keys[j]} & {keys[k]}",
                                len(q1), w1, f1,
                                len(q2), w2, f2,
                                len(q3), w3, f3,
                                m123
                            ))

    consistent_rules.sort(key=lambda x: min(x[4], x[7], x[10]), reverse=True)
    print(f"\nFound {len(consistent_rules)} Era-Invariant Rules (Profitable with high WR in ALL 3 ERAS: 22-24, 25-Mar26, Apr-Oct26)!")
    for cr in consistent_rules[:30]:
        print(
            f"  [{cr[0]:5s}] {cr[1]:54s} | "
            f"E1(22-24): {cr[2]:3d}tr {cr[3]:4.1f}% PF={cr[4]:4.2f} | "
            f"E2(25-26): {cr[5]:3d}tr {cr[6]:4.1f}% PF={cr[7]:4.2f} | "
            f"E3(6M_26): {cr[8]:3d}tr {cr[9]:4.1f}% PF={cr[10]:4.2f}"
        )


if __name__ == "__main__":
    explore_era_invariant_edges()
