"""
GBPJPY Calibrated Dragonstrike Institutional Research & Stress Lab
===================================================================
Rigorous quantitative evaluation of GBP/JPY Dragonstrike 20-Pips-A-Day Engine:
1. Baseline Configuration (2.0p buffer, 07:00 UTC start, No EMA Gate)
2. Calibrated Configuration (3.5p buffer, 07:15 UTC settlement, EMA200 Trend Gate, True Candle Close)
3. Step-by-step Ablation Decomposition
4. In-Sample (70%) vs Out-of-Sample (30%) Overfitting Audit
5. Calendar Year-by-Year Stability (2022 - 2026)
6. Forensics on Live Paper Trades (Oct 26 - Oct 29, 2026)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.gbpjpy_20pips_lab import (
    load_multi_asset_aligned_data,
    simulate_daily_governed_trades,
    PIP_MULT, SPREAD_PIPS
)
from research.gbpjpy_dual_session_lab import generate_ny_expansion_signals


def generate_custom_london_signals(
    df: pd.DataFrame,
    buffer_pips: float = 3.5,
    start_min: int = 15,
    use_ema200: bool = True
) -> np.ndarray:
    n = len(df)
    signals = np.zeros(n, dtype=int)
    dates = df["date"].values
    hours = df["hour"].values
    minutes = df["minute"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    opens = df["open"].values
    ema200 = df["close"].ewm(span=200, adjust=False).mean().values
    dow = df["day_of_week"].values

    current_date = None
    tokyo_high = -1.0
    tokyo_low = 1e9
    traded_today = False

    for i in range(n):
        d = dates[i]
        h = hours[i]
        m = minutes[i]
        w = dow[i]

        if d != current_date:
            current_date = d
            tokyo_high = -1.0
            tokyo_low = 1e9
            traded_today = False

        # Accumulation in Tokyo (00:00 - 06:45 UTC)
        if h < 7:
            if highs[i] > tokyo_high: tokyo_high = highs[i]
            if lows[i] < tokyo_low: tokyo_low = lows[i]

        # London Expansion Window
        else:
            in_window = False
            effective_start = start_min
            if w == 1: # Tuesday UK Jobs Shield
                effective_start = max(start_min, 15)

            if h == 7 and m >= effective_start: in_window = True
            elif h == 8: in_window = True
            elif h == 9 and m <= 30: in_window = True

            if in_window and not traded_today and tokyo_high > 0 and tokyo_low < 1e8:
                t_range = (tokyo_high - tokyo_low) * PIP_MULT
                if 25.0 <= t_range <= 65.0:
                    buf = buffer_pips / PIP_MULT

                    # Candle anatomy on the breakout bar
                    rng_val = max(highs[i] - lows[i], 1e-4)
                    upper_wick = (highs[i] - max(opens[i], closes[i])) / rng_val
                    lower_wick = (min(opens[i], closes[i]) - lows[i]) / rng_val

                    # Long breakout
                    if closes[i] > tokyo_high + buf:
                        if w == 1 and upper_wick > 0.15:
                            pass
                        elif not use_ema200 or closes[i] > ema200[i]:
                            signals[i] = 1
                            traded_today = True

                    # Short breakout
                    elif closes[i] < tokyo_low - buf:
                        if w == 1 and lower_wick > 0.15:
                            pass
                        elif not use_ema200 or closes[i] < ema200[i]:
                            signals[i] = -1
                            traded_today = True

    return signals


def run_full_study():
    df = load_multi_asset_aligned_data()
    n = len(df)
    sig_ny = generate_ny_expansion_signals(df)

    split_idx = int(n * 0.70)
    is_mask = np.zeros(n, dtype=bool)
    is_mask[:split_idx] = True
    oos_mask = np.zeros(n, dtype=bool)
    oos_mask[split_idx:] = True

    df_is = df.iloc[:split_idx].reset_index(drop=True)
    df_oos = df.iloc[split_idx:].reset_index(drop=True)

    # 1. Baseline
    sig_lon_base = generate_custom_london_signals(df, buffer_pips=2.0, start_min=0, use_ema200=False)
    # 2. + 3.5p Buffer
    sig_lon_buf = generate_custom_london_signals(df, buffer_pips=3.5, start_min=0, use_ema200=False)
    # 3. + 07:15 Settlement
    sig_lon_settle = generate_custom_london_signals(df, buffer_pips=2.0, start_min=15, use_ema200=False)
    # 4. + EMA200 Trend Gate
    sig_lon_ema = generate_custom_london_signals(df, buffer_pips=2.0, start_min=0, use_ema200=True)
    # 5. Full Calibrated
    sig_lon_cal = generate_custom_london_signals(df, buffer_pips=3.5, start_min=15, use_ema200=True)

    experiments = [
        ("1. Baseline (2.0p, 07:00, No EMA)", sig_lon_base),
        ("2. + 3.5p Buffer Only", sig_lon_buf),
        ("3. + 07:15 UTC Settlement Only", sig_lon_settle),
        ("4. + EMA200 Trend Gate Only", sig_lon_ema),
        ("5. FULL CALIBRATED SYSTEM", sig_lon_cal)
    ]

    print("\n" + "=" * 105)
    print("GBPJPY DRAGONSTRIKE: 4+ YEAR RESEARCH STATS & ABLATION STUDY (2022 - 2026)")
    print("=" * 105)
    print(f"{'Experiment':<35} | {'Trades':<7} | {'Win Rate':<10} | {'PF':<7} | {'Net Pips':<12} | {'Max DD':<9} | {'Win/Loss'}")
    print("-" * 105)

    all_res = {}
    for name, s_lon in experiments:
        s_dual = np.zeros(n, dtype=int)
        for i in range(n):
            if s_lon[i] != 0: s_dual[i] = s_lon[i]
            elif sig_ny[i] != 0: s_dual[i] = sig_ny[i]

        r = simulate_daily_governed_trades(df, s_dual, tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=2)
        all_res[name] = r
        tdf = r["trades_df"]
        n_w = len(tdf[tdf["pips"] > 0])
        n_l = len(tdf[tdf["pips"] <= 0])
        print(f"{name:<35} | {r['trades']:<7} | {r['win_rate']:>6.2f}%    | {r['profit_factor']:>5.2f} | +{r['total_pips']:>7.1f}p   | {r['max_dd_pips']:>5.1f}p   | {n_w}/{n_l}")

    # IS vs OOS
    print("\n" + "=" * 105)
    print("IN-SAMPLE (70%) VS OUT-OF-SAMPLE (30%) STABILITY AUDIT")
    print("=" * 105)
    print(f"{'Configuration':<25} | {'IS Win%':<10} | {'IS PF':<7} | {'IS Net Pips':<12} | {'OOS Win%':<10} | {'OOS PF':<8} | {'OOS Net Pips'}")
    print("-" * 105)

    for name in ["1. Baseline (2.0p, 07:00, No EMA)", "5. FULL CALIBRATED SYSTEM"]:
        s_lon = sig_lon_base if "Baseline" in name else sig_lon_cal
        s_dual = np.zeros(n, dtype=int)
        for i in range(n):
            if s_lon[i] != 0: s_dual[i] = s_lon[i]
            elif sig_ny[i] != 0: s_dual[i] = sig_ny[i]

        r_is = simulate_daily_governed_trades(df_is, s_dual[:split_idx], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=2)
        r_oos = simulate_daily_governed_trades(df_oos, s_dual[split_idx:], tp_pips=20.0, sl_pips=15.0, daily_target_pips=20.0, daily_stop_pips=-15.0, max_trades_per_day=2)
        label = "Baseline System" if "Baseline" in name else "Calibrated System"
        print(f"{label:<25} | {r_is['win_rate']:>6.2f}%    | {r_is['profit_factor']:>5.2f} | +{r_is['total_pips']:>7.1f}p   | {r_oos['win_rate']:>6.2f}%    | {r_oos['profit_factor']:>5.2f}  | +{r_oos['total_pips']:>7.1f}p")

    # Calendar Year-by-Year
    print("\n" + "=" * 105)
    print("CALENDAR YEAR-BY-YEAR STABILITY (BASELINE VS CALIBRATED)")
    print("=" * 105)
    print(f"{'Year':<6} | {'Base Trades':<12} | {'Base Win%':<10} | {'Base PF':<8} | {'Cal Trades':<11} | {'Cal Win%':<10} | {'Cal PF':<7} | {'Cal Net Pips'}")
    print("-" * 105)

    tdf_base = all_res["1. Baseline (2.0p, 07:00, No EMA)"]["trades_df"].copy()
    tdf_base["year"] = pd.to_datetime(tdf_base["date"]).dt.year
    tdf_cal = all_res["5. FULL CALIBRATED SYSTEM"]["trades_df"].copy()
    tdf_cal["year"] = pd.to_datetime(tdf_cal["date"]).dt.year

    years = sorted(list(set(tdf_base["year"].unique()).union(set(tdf_cal["year"].unique()))))
    for yr in years:
        b_yr = tdf_base[tdf_base["year"] == yr]
        c_yr = tdf_cal[tdf_cal["year"] == yr]

        b_tr = len(b_yr)
        b_wr = (len(b_yr[b_yr["pips"] > 0]) / b_tr * 100.0) if b_tr > 0 else 0.0
        b_w_sum = b_yr[b_yr["pips"] > 0]["pips"].sum() if b_tr > 0 else 0.0
        b_l_sum = abs(b_yr[b_yr["pips"] <= 0]["pips"].sum()) if b_tr > 0 else 1e-4
        b_pf = b_w_sum / b_l_sum if b_l_sum > 0 else 0.0

        c_tr = len(c_yr)
        c_wr = (len(c_yr[c_yr["pips"] > 0]) / c_tr * 100.0) if c_tr > 0 else 0.0
        c_w_sum = c_yr[c_yr["pips"] > 0]["pips"].sum() if c_tr > 0 else 0.0
        c_l_sum = abs(c_yr[c_yr["pips"] <= 0]["pips"].sum()) if c_tr > 0 else 1e-4
        c_pf = c_w_sum / c_l_sum if c_l_sum > 0 else 0.0
        c_pips = c_yr["pips"].sum() if c_tr > 0 else 0.0

        print(f"{yr:<6} | {b_tr:<12} | {b_wr:>6.2f}%    | {b_pf:>5.2f}    | {c_tr:<11} | {c_wr:>6.2f}%    | {c_pf:>5.2f} | +{c_pips:>7.1f}p")


if __name__ == "__main__":
    run_full_study()
