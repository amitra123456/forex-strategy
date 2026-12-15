import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.currency_strength_matrix_backtest import (
    load_all_pairs,
    compute_currency_strength_matrix,
    simulate_strategy,
    compute_metrics
)

def main():
    print("=" * 105)
    print("🔬 QUANTITATIVE RESEARCH AUDIT: CURRENCY RELATIVE STRENGTH MATRIX (CSI)")
    print("=" * 105)
    print("Universe: EURUSD, GBPUSD, USDJPY, USDCAD, AUDUSD, EURJPY, GBPJPY (7-Pair Concordance)")
    print("In-Sample (IS):     2014-01-01 to 2022-12-31 (9.0 Years)")
    print("Out-of-Sample (OOS): 2023-01-01 to 2026-10-05 (3.75 Years)")
    print("=" * 105)
    print("Loading 12-year synchronized 15-minute bar data...")

    aligned_dfs, common_idx = load_all_pairs()
    print(f"✓ Loaded {len(aligned_dfs)} pairs with {len(common_idx):,} aligned bars from {common_idx[0].date()} to {common_idx[-1].date()}.\n")

    # Extract closes
    closes = pd.DataFrame({p: aligned_dfs[p]["close"] for p in aligned_dfs})
    csi_matrix = compute_currency_strength_matrix(closes, lookback=16)

    target_pairs = ["EURUSD", "GBPUSD", "USDJPY"]
    
    all_is_results = {}
    all_oos_results = {}
    all_full_results = {}

    for sym in target_pairs:
        print(f"\n>>> Running Comparative Simulation for {sym}...")
        diff_col = f"DIFF_{sym}"
        res = simulate_strategy(aligned_dfs[sym], sym, csi_matrix[diff_col], sl_mult=1.5, tp_mult=2.5, max_hold=16)

        print(f"\n--- {sym} PERFORMANCE BREAKDOWN ---")
        header = f"{'Mode':<20} | {'Split':<6} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<14} | {'Total R':<10} | {'Net Pips':<10} | {'Max DD (R)':<10}"
        print(header)
        print("-" * len(header))

        for mode in ["Baseline", "CSI_Concordance", "CSI_Strong"]:
            df_trades = res[mode]
            
            # Full
            m_full = compute_metrics(df_trades)
            # IS
            df_is = df_trades[~df_trades["is_oos"]]
            m_is = compute_metrics(df_is)
            # OOS
            df_oos = df_trades[df_trades["is_oos"]]
            m_oos = compute_metrics(df_oos)

            print(f"{mode:<20} | {'IS':<6} | {m_is['trades']:<7} | {m_is['win_rate']:5.1f}%   | {m_is['profit_factor']:6.2f}         | {m_is['total_r']:+7.1f}R   | {m_is['total_pips']:+8.1f}p  | {m_is['max_dd_r']:5.1f}R")
            print(f"{'':<20} | {'OOS':<6} | {m_oos['trades']:<7} | {m_oos['win_rate']:5.1f}%   | {m_oos['profit_factor']:6.2f}         | {m_oos['total_r']:+7.1f}R   | {m_oos['total_pips']:+8.1f}p  | {m_oos['max_dd_r']:5.1f}R")
            print(f"{'':<20} | {'FULL':<6} | {m_full['trades']:<7} | {m_full['win_rate']:5.1f}%   | {m_full['profit_factor']:6.2f}         | {m_full['total_r']:+7.1f}R   | {m_full['total_pips']:+8.1f}p  | {m_full['max_dd_r']:5.1f}R")
            print("-" * len(header))

            # Store for portfolio aggregate
            if mode not in all_is_results:
                all_is_results[mode] = []
                all_oos_results[mode] = []
                all_full_results[mode] = []
            all_is_results[mode].append(df_is)
            all_oos_results[mode].append(df_oos)
            all_full_results[mode].append(df_trades)

    # Combined Portfolio Summary
    print("\n" + "=" * 105)
    print("🏆 COMBINED 3-PAIR PORTFOLIO COMPOSITE (EURUSD + GBPUSD + USDJPY)")
    print("=" * 105)
    print(f"{'Mode':<20} | {'Split':<6} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<14} | {'Total R':<10} | {'Avg Trade':<10} | {'Max DD (R)':<10}")
    print("-" * 105)

    for mode in ["Baseline", "CSI_Concordance", "CSI_Strong"]:
        p_is = pd.concat(all_is_results[mode]).sort_values("entry_time")
        p_oos = pd.concat(all_oos_results[mode]).sort_values("entry_time")
        p_full = pd.concat(all_full_results[mode]).sort_values("entry_time")

        m_is = compute_metrics(p_is)
        m_oos = compute_metrics(p_oos)
        m_full = compute_metrics(p_full)

        print(f"{mode:<20} | {'IS':<6} | {m_is['trades']:<7} | {m_is['win_rate']:5.1f}%   | {m_is['profit_factor']:6.2f}         | {m_is['total_r']:+7.1f}R   | {m_is['avg_r']:+5.3f}R    | {m_is['max_dd_r']:5.1f}R")
        print(f"{'':<20} | {'OOS':<6} | {m_oos['trades']:<7} | {m_oos['win_rate']:5.1f}%   | {m_oos['profit_factor']:6.2f}         | {m_oos['total_r']:+7.1f}R   | {m_oos['avg_r']:+5.3f}R    | {m_oos['max_dd_r']:5.1f}R")
        print(f"{'':<20} | {'FULL':<6} | {m_full['trades']:<7} | {m_full['win_rate']:5.1f}%   | {m_full['profit_factor']:6.2f}         | {m_full['total_r']:+7.1f}R   | {m_full['avg_r']:+5.3f}R    | {m_full['max_dd_r']:5.1f}R")
        print("-" * 105)

if __name__ == "__main__":
    main()
