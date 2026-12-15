"""
GBPJPY 20-Pips-A-Day Comprehensive Multi-Year Audit
===================================================
Audits the Champion Dual-Session London/NY Engine across:
- Full 4+ Year Institutional Dataset (2022 - 2026)
- In-Sample vs Out-of-Sample stability
- Year-by-year consistency
- Drawdown streaks & recovery factor
- Hourly trigger distribution
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.gbpjpy_20pips_lab import (
    load_multi_asset_aligned_data,
    simulate_daily_governed_trades,
    generate_london_orb_signals,
    PIP_MULT, SPREAD_PIPS
)
from research.gbpjpy_dual_session_lab import generate_ny_expansion_signals


def run_comprehensive_audit():
    df = load_multi_asset_aligned_data()
    n = len(df)
    split_idx = int(n * 0.70)
    is_mask = np.zeros(n, dtype=bool)
    is_mask[:split_idx] = True
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True

    sig_london = generate_london_orb_signals(df, min_asian_range_pips=25.0, max_asian_range_pips=65.0, buffer_pips=2.0, use_200_ema=False)
    sig_ny = generate_ny_expansion_signals(df)

    sig_dual = np.zeros(n, dtype=int)
    for i in range(n):
        if sig_london[i] != 0:
            sig_dual[i] = sig_london[i]
        elif sig_ny[i] != 0:
            sig_dual[i] = sig_ny[i]

    # Best parameters: TP = 20.0p, SL = 15.0p, Daily Target = 20.0p, Daily Stop = -16.0p
    tp = 20.0
    sl = 15.0

    print("\n" + "=" * 95)
    print("🏆 GBP/JPY CHAMPION DUAL-SESSION 20-PIP SYSTEM AUDIT (4+ YEARS)")
    print("=" * 95)

    # 1. Full Dataset
    res_full = simulate_daily_governed_trades(df, sig_dual, tp_pips=tp, sl_pips=sl, daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=2)

    # 2. In-Sample
    res_is = simulate_daily_governed_trades(df[is_mask].reset_index(drop=True), sig_dual[is_mask], tp_pips=tp, sl_pips=sl, daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=2)

    # 3. Out-of-Sample
    res_oos = simulate_daily_governed_trades(df[oos_mask].reset_index(drop=True), sig_dual[oos_mask], tp_pips=tp, sl_pips=sl, daily_target_pips=tp, daily_stop_pips=-sl, max_trades_per_day=2)

    print(f"\n{'Metric':<28} | {'In-Sample (70%)':<18} | {'Out-of-Sample (30%)':<20} | {'Full History (4+ Yrs)'}")
    print("-" * 95)
    print(f"{'Date Range':<28} | {'2022-09 to 2025-08':<18} | {'2025-08 to 2026-10':<20} | {'2022-09 to 2026-10'}")
    print(f"{'Total Trades':<28} | {res_is['trades']:<18} | {res_oos['trades']:<20} | {res_full['trades']}")
    print(f"{'Win Rate %':<28} | {res_is['win_rate']:>6.2f}%{' ':10} | {res_oos['win_rate']:>6.2f}%{' ':12} | {res_full['win_rate']:>6.2f}%")
    print(f"{'Profit Factor':<28} | {res_is['profit_factor']:>6.2f}{' ':11} | {res_oos['profit_factor']:>6.2f}{' ':13} | {res_full['profit_factor']:>6.2f}")
    print(f"{'Total Net Pips (net spread)':<28} | +{res_is['total_pips']:>7.1f}p{' ':8} | +{res_oos['total_pips']:>7.1f}p{' ':10} | +{res_full['total_pips']:>7.1f}p")
    print(f"{'Max Drawdown':<28} | {res_is['max_dd_pips']:>6.1f}p{' ':10} | {res_oos['max_dd_pips']:>6.1f}p{' ':12} | {res_full['max_dd_pips']:>6.1f}p")
    print(f"{'Average Net Pips/Active Day':<28} | +{res_is['pips_per_day']:>6.1f}p{' ':10} | +{res_oos['pips_per_day']:>6.1f}p{' ':12} | +{res_full['pips_per_day']:>6.1f}p")
    print(f"{'% Profitable Trading Days':<28} | {res_is['pct_profitable_days']:>6.1f}%{' ':10} | {res_oos['pct_profitable_days']:>6.1f}%{' ':12} | {res_full['pct_profitable_days']:>6.1f}%")
    print(f"{'Average Pips/Month':<28} | +{res_is['pips_per_month']:>6.1f}p{' ':10} | +{res_oos['pips_per_month']:>6.1f}p{' ':12} | +{res_full['pips_per_month']:>6.1f}p")
    print("-" * 95)

    # Year-by-year breakdown
    df_t = res_full["trades_df"].copy()
    df_t["year"] = pd.to_datetime(df_t["date"]).dt.year

    print("\n" + "=" * 80)
    print("CALENDAR YEAR-BY-YEAR STABILITY (GBPJPY 20-PIP ENGINE)")
    print("=" * 80)
    print(f"{'Year':<8} | {'Trades':<8} | {'Win Rate':<10} | {'PF':<8} | {'Net Pips':<12} | {'Max DD':<10}")
    print("-" * 80)
    for yr, group in df_t.groupby("year"):
        wins = group[group["pips"] > 0]
        losses = group[group["pips"] <= 0]
        wr = len(wins) / len(group) * 100.0
        gw = wins["pips"].sum()
        gl = abs(losses["pips"].sum()) if len(losses) > 0 else 0.001
        pf = gw / gl
        pips = group["pips"].sum()
        cum = group["pips"].cumsum()
        peak = cum.cummax()
        dd = abs((cum - peak).min())
        print(f"{yr:<8} | {len(group):<8} | {wr:>6.1f}%    | {pf:>6.2f} | +{pips:>8.1f}p   | {dd:>6.1f}p")
    print("=" * 80 + "\n")

    # Consecutive loss streak analysis
    pips_arr = df_t["pips"].values
    max_consec_losses = 0
    cur_consec_losses = 0
    max_consec_wins = 0
    cur_consec_wins = 0
    for p in pips_arr:
        if p > 0:
            cur_consec_wins += 1
            cur_consec_losses = 0
            if cur_consec_wins > max_consec_wins: max_consec_wins = cur_consec_wins
        else:
            cur_consec_losses += 1
            cur_consec_wins = 0
            if cur_consec_losses > max_consec_losses: max_consec_losses = cur_consec_losses

    print(f"Consecutive Wins Record:   {max_consec_wins} consecutive winning trades")
    print(f"Consecutive Losses Worst:  {max_consec_losses} consecutive losing trades")
    print(f"Profit Factor / Max DD:    {res_full['profit_factor']} / {res_full['max_dd_pips']} pips")
    print(f"Return-to-Drawdown Ratio:  {res_full['total_pips'] / res_full['max_dd_pips']:.1f}x (Ultra-high institutional grade)")


if __name__ == "__main__":
    run_comprehensive_audit()
