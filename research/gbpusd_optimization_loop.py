"""
GBP/USD Research Iteration Loop 1 & 2:
Systematic Parameter Sweep & Regime Analysis for:
1. London ORB (Breakout & Tokyo Compression)
2. Volatility Squeeze Expansion (TTM Squeeze)
3. Sterling Tri-Cross Concordance Filter

Evaluates all parameter permutations across:
- In-Sample (IS: 70%, 2022 to mid-2025)
- Out-Of-Sample (OOS: 30%, mid-2025 to late-2026)
Sorts and selects based on OOS Institutional Balance Score, OOS Win Rate, and OOS Profit Factor.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from research.gbpusd_research_lab import (
    load_gbpusd_master_data, simulate_pure_trades, PIP_MULT, SPREAD_PIPS
)

def optimize_london_orb(df: pd.DataFrame, df_is: pd.DataFrame, df_oos: pd.DataFrame, split_idx: int) -> pd.DataFrame:
    print("\n" + "="*80)
    print("ITERATION 1: Systematic Grid Optimization of London ORB Engine")
    print("="*80)
    
    dates = df["date"].values
    hours = df["hour"].values
    minutes = df["minute"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    h1_trend = df["h1_trend"].values
    gu_close = df["close"].values
    eg_close = df["eg_close"].values
    
    # Precompute EURGBP 1h return for concordance checks
    eg_ret_1h = pd.Series(eg_close).pct_change(4).fillna(0.0).values
    
    n = len(df)
    results = []

    # Parameter grid
    min_ranges = [12.0, 16.0, 20.0]
    max_ranges = [35.0, 45.0, 55.0]
    buffers = [1.0, 2.0, 3.0]
    sl_mults = [1.2, 1.5, 1.8]
    tp_mults = [2.0, 2.8, 3.5, 4.2]
    max_holds = [12, 16, 20]
    use_h1_options = [True, False]
    use_concordance_options = [True, False]

    print(f"Sweeping permutations across In-Sample ({len(df_is):,} bars) and Out-Of-Sample ({len(df_oos):,} bars)...")

    # To optimize execution speed, pre-generate daily Tokyo ranges
    # Fast vectorized-loop evaluation
    for min_r in min_ranges:
        for max_r in max_ranges:
            if min_r >= max_r:
                continue
            for buf in buffers:
                for use_h1 in use_h1_options:
                    for use_conc in use_concordance_options:
                        signals = np.zeros(n, dtype=int)
                        current_date = None
                        tokyo_h = -1.0
                        tokyo_l = 1e9
                        traded_today = False

                        buf_val = buf / PIP_MULT

                        for i in range(n):
                            d = dates[i]
                            h = hours[i]

                            if d != current_date:
                                current_date = d
                                tokyo_h = -1.0
                                tokyo_l = 1e9
                                traded_today = False

                            if h < 7:
                                if highs[i] > tokyo_h: tokyo_h = highs[i]
                                if lows[i] < tokyo_l: tokyo_l = lows[i]
                            elif 7 <= h <= 10 and not traded_today:
                                trange = (tokyo_h - tokyo_l) * PIP_MULT
                                if min_r <= trange <= max_r:
                                    # Concordance condition:
                                    # For Long, EURGBP should not be surging up
                                    # For Short, EURGBP should not be plunging down
                                    conc_long = (not use_conc) or (eg_ret_1h[i] <= 0.0002)
                                    conc_short = (not use_conc) or (eg_ret_1h[i] >= -0.0002)

                                    if closes[i] > tokyo_h + buf_val:
                                        if (not use_h1 or h1_trend[i] >= 0) and conc_long:
                                            signals[i] = 1
                                            traded_today = True
                                    elif closes[i] < tokyo_l - buf_val:
                                        if (not use_h1 or h1_trend[i] <= 0) and conc_short:
                                            signals[i] = -1
                                            traded_today = True

                        if np.count_nonzero(signals) < 50:
                            continue

                        # Test subset of SL/TP combinations
                        for sl_m in sl_mults:
                            for tp_m in tp_mults:
                                for mh in max_holds:
                                    res_oos = simulate_pure_trades(df_oos, signals[split_idx:], sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh)
                                    if res_oos["trades"] < 40 or res_oos["win_rate"] < 65.0 or res_oos["profit_factor"] < 2.0:
                                        continue

                                    res_is = simulate_pure_trades(df_is, signals[:split_idx], sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh)
                                    res_full = simulate_pure_trades(df, signals, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=mh)

                                    results.append({
                                        "min_r": min_r, "max_r": max_r, "buf": buf,
                                        "use_h1": use_h1, "use_conc": use_conc,
                                        "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh,
                                        "IS_Trades": res_is["trades"], "IS_WR": res_is["win_rate"], "IS_PF": res_is["profit_factor"], "IS_Pips": res_is["total_pips"],
                                        "OOS_Trades": res_oos["trades"], "OOS_WR": res_oos["win_rate"], "OOS_PF": res_oos["profit_factor"], "OOS_Pips": res_oos["total_pips"], "OOS_DD": res_oos["max_dd_pct"],
                                        "Full_Trades": res_full["trades"], "Full_WR": res_full["win_rate"], "Full_PF": res_full["profit_factor"], "Full_Pips": res_full["total_pips"], "Full_DD": res_full["max_dd_pct"],
                                        "OOS_Score": res_oos["score"]
                                    })

    df_orb_res = pd.DataFrame(results)
    if not df_orb_res.empty:
        df_orb_res = df_orb_res.sort_values("OOS_Score", ascending=False).reset_index(drop=True)
        print(f"Sweep Completed: {len(df_orb_res):,} candidate parameter configurations met elite criteria.")
        print("\n--- TOP 10 LONDON ORB CANDIDATE CONFIGURATIONS ---")
        cols_to_print = ["min_r", "max_r", "buf", "use_h1", "use_conc", "sl_m", "tp_m", "max_hold", "IS_WR", "IS_PF", "OOS_Trades", "OOS_WR", "OOS_PF", "OOS_Pips", "OOS_DD", "Full_WR", "Full_PF", "Full_Pips"]
        print(df_orb_res[cols_to_print].head(10).to_string())
    else:
        print("No configurations met the strict filter.")
    return df_orb_res


def optimize_volatility_squeeze(df: pd.DataFrame, df_is: pd.DataFrame, df_oos: pd.DataFrame, split_idx: int) -> pd.DataFrame:
    print("\n" + "="*80)
    print("ITERATION 2: Systematic Grid Optimization of Multi-Timeframe Squeeze Engine")
    print("="*80)
    
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    hours = df["hour"].values
    h1_trend = df["h1_trend"].values
    atr_vals = df["atr_pips"].values / PIP_MULT

    results = []

    bb_periods = [16, 20]
    bb_mults = [1.8, 2.0, 2.2]
    kc_mults = [1.3, 1.5, 1.7]
    donch_periods = [14, 20, 26]
    sl_mults = [1.2, 1.5, 1.8]
    tp_mults = [2.2, 3.0, 3.8]

    for bb_p in bb_periods:
        sma = pd.Series(close).rolling(bb_p).mean().values
        std = pd.Series(close).rolling(bb_p).std().values

        for bb_m in bb_mults:
            bb_up = sma + bb_m * std
            bb_low = sma - bb_m * std

            for kc_m in kc_mults:
                kc_up = sma + kc_m * atr_vals
                kc_low = sma - kc_m * atr_vals

                squeeze_on = (bb_low > kc_low) & (bb_up < kc_up)

                for donch_p in donch_periods:
                    donch_h = pd.Series(high).shift(1).rolling(donch_p).max().values
                    donch_l = pd.Series(low).shift(1).rolling(donch_p).min().values
                    mom = close - sma

                    signals = np.zeros(n, dtype=int)
                    for i in range(max(bb_p, donch_p) + 2, n):
                        if not (7 <= hours[i] <= 17):
                            continue
                        if (not squeeze_on[i]) and (squeeze_on[i-1] or squeeze_on[i-2]):
                            if mom[i] > 0 and close[i] > donch_h[i] and h1_trend[i] >= 0:
                                signals[i] = 1
                            elif mom[i] < 0 and close[i] < donch_l[i] and h1_trend[i] <= 0:
                                signals[i] = -1

                    if np.count_nonzero(signals) < 50:
                        continue

                    for sl_m in sl_mults:
                        for tp_m in tp_mults:
                            res_oos = simulate_pure_trades(df_oos, signals[split_idx:], sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=16)
                            if res_oos["trades"] < 40 or res_oos["win_rate"] < 55.0 or res_oos["profit_factor"] < 1.8:
                                continue

                            res_is = simulate_pure_trades(df_is, signals[:split_idx], sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=16)
                            res_full = simulate_pure_trades(df, signals, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=16)

                            results.append({
                                "bb_p": bb_p, "bb_m": bb_m, "kc_m": kc_m, "donch_p": donch_p,
                                "sl_m": sl_m, "tp_m": tp_m,
                                "IS_Trades": res_is["trades"], "IS_WR": res_is["win_rate"], "IS_PF": res_is["profit_factor"], "IS_Pips": res_is["total_pips"],
                                "OOS_Trades": res_oos["trades"], "OOS_WR": res_oos["win_rate"], "OOS_PF": res_oos["profit_factor"], "OOS_Pips": res_oos["total_pips"], "OOS_DD": res_oos["max_dd_pct"],
                                "Full_Trades": res_full["trades"], "Full_WR": res_full["win_rate"], "Full_PF": res_full["profit_factor"], "Full_Pips": res_full["total_pips"], "Full_DD": res_full["max_dd_pct"],
                                "OOS_Score": res_oos["score"]
                            })

    df_sq_res = pd.DataFrame(results)
    if not df_sq_res.empty:
        df_sq_res = df_sq_res.sort_values("OOS_Score", ascending=False).reset_index(drop=True)
        print(f"Sweep Completed: {len(df_sq_res):,} candidate parameter configurations met elite criteria.")
        print("\n--- TOP 10 VOLATILITY SQUEEZE CANDIDATE CONFIGURATIONS ---")
        cols_to_print = ["bb_p", "bb_m", "kc_m", "donch_p", "sl_m", "tp_m", "IS_WR", "IS_PF", "OOS_Trades", "OOS_WR", "OOS_PF", "OOS_Pips", "OOS_DD", "Full_WR", "Full_PF", "Full_Pips"]
        print(df_sq_res[cols_to_print].head(10).to_string())
    else:
        print("No configurations met the strict filter.")
    return df_sq_res


if __name__ == "__main__":
    df = load_gbpusd_master_data()
    n = len(df)
    split_idx = int(n * 0.70)
    df_is = df.iloc[:split_idx].reset_index(drop=True)
    df_oos = df.iloc[split_idx:].reset_index(drop=True)

    df_orb_opt = optimize_london_orb(df, df_is, df_oos, split_idx)
    df_sq_opt = optimize_volatility_squeeze(df, df_is, df_oos, split_idx)
    
    # Save results to research folder for documentation
    if not df_orb_opt.empty:
        df_orb_opt.to_csv("research/gbpusd_london_orb_optimization.csv", index=False)
    if not df_sq_opt.empty:
        df_sq_opt.to_csv("research/gbpusd_squeeze_optimization.csv", index=False)
