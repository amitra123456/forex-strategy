"""
EUR/USD Midpoint Alpha Exit Counterfactual Fate Analysis (ANT_FOREX Research)
Determines the true fate of trades exited early by Midpoint Alpha Check if held full time:
- How many would have hit Take-Profit (TP)?
- How many would have hit Stop-Loss (SL)?
- How many would have timed out at Max-Hold Expiry?
- Net P&L difference: Was early exit an alpha saver or profit robber?
"""

import sys
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from config.sessions import MASTER_SESSION_WINDOWS
from analysis.simulation_engine import (
    compute_ml_probabilities,
    compute_model3_probabilities,
    get_pip_multiplier,
    get_dollar_per_pip,
    get_m5_telemetry
)


def run_counterfactual_study(
    df: pd.DataFrame,
    p: Dict[str, Any],
    session_allowed: List[Tuple[int, int]],
    ml_probs: np.ndarray,
    m3_probs_long: np.ndarray,
    m3_probs_short: np.ndarray,
    check_mode: str = "current_engine",  # "current_engine" (bars 6-10), "candle_7" (single bar 7), "bars_4_to_7"
    target_candle: int = 7
) -> pd.DataFrame:
    pip_mult = get_pip_multiplier("EURUSD")
    dollar_per_pip = get_dollar_per_pip("EURUSD", p["lot_size"])

    time_arr = pd.to_datetime(df["time"]).values
    open_arr = df["open"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    regimes = df["regime"].values if "regime" in df.columns else np.array(["London Trend"] * len(df))

    # Precalculate ATR (14) array in pips
    prev_c = np.roll(close_arr, 1)
    prev_c[0] = open_arr[0]
    tr = np.maximum(high_arr - low_arr, np.maximum(np.abs(high_arr - prev_c), np.abs(low_arr - prev_c))) * pip_mult
    atr_arr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    times_dt = pd.to_datetime(df["time"], utc=True)
    times_ny = times_dt.dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values
    minutes_ny = times_ny.dt.minute.values

    # Parameters
    sl_atr_mult = p["sl_atr_mult"]
    tp_atr_mult = p["tp_atr_mult"]
    sl_buffer_pips = p.get("sl_buffer_pips", 0.0)
    max_hold_bars = p["max_hold_bars"]
    spread_pips = p["spread_pips"]
    long_thresh = p["long_thresh"]
    short_thresh = p["short_thresh"]
    model3_threshold = p["model3_threshold"]
    long_slope_mode = p["long_slope_filter"]
    short_slope_mode = p["short_slope_filter"]
    midpoint_tp_pct = p["midpoint_tp_pct"]

    m5_tel = get_m5_telemetry("EURUSD")

    counterfactual_records = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_entry_time = None
    pos_entry_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0

    n_bars = len(df)
    start_idx = 205 if len(df) > 250 else 10

    for i in range(start_idx, n_bars - max_hold_bars - 2):
        curr_time = time_arr[i]
        curr_hour = hours_ny[i]

        # 1. Manage Active Position
        if in_pos:
            bars_held = i - pos_entry_idx
            high_price = high_arr[i]
            low_price = low_arr[i]
            exit_price = None
            exit_reason = None

            is_midpoint_bar = False
            if check_mode == "current_engine":
                is_midpoint_bar = (max(2, (max_hold_bars // 2) - 2) <= bars_held <= min(max_hold_bars - 2, (max_hold_bars // 2) + 2))
            elif check_mode == "candle_7":
                is_midpoint_bar = (bars_held == 7)
            elif check_mode == "bars_4_to_7":
                is_midpoint_bar = (4 <= bars_held <= 7)

            if pos_dir == 1:  # LONG
                if low_price <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif high_price >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                elif is_midpoint_bar:
                    cur_gain = (close_arr[i] - pos_entry) * pip_mult
                    tp_target = (pos_tp - pos_entry) * pip_mult
                    joint_conv = ml_probs[i - 1] if ml_probs is not None else 0.50

                    gain_sat = (cur_gain >= tp_target * midpoint_tp_pct)
                    conv_flip = (joint_conv < 0.50)

                    if gain_sat or conv_flip:
                        exit_price = close_arr[i]
                        exit_trigger = "Both" if (gain_sat and conv_flip) else ("Gain >= 55% TP" if gain_sat else "Conviction Flip < 0.50")
                        actual_pips = (exit_price - pos_entry) * pip_mult - spread_pips

                        # NOW EVALUATE COUNTERFACTUAL FATE:
                        # What if we did NOT exit here and held until full max_hold_bars?
                        cf_fate = "Max-Hold Time"
                        cf_exit_price = close_arr[pos_entry_idx + max_hold_bars]
                        cf_exit_bar = max_hold_bars

                        for step in range(bars_held + 1, max_hold_bars + 1):
                            bar_idx = pos_entry_idx + step
                            b_high = high_arr[bar_idx]
                            b_low = low_arr[bar_idx]

                            if b_low <= pos_sl:
                                cf_fate = "Stop-Loss"
                                cf_exit_price = pos_sl
                                cf_exit_bar = step
                                break
                            elif b_high >= pos_tp:
                                cf_fate = "Take-Profit"
                                cf_exit_price = pos_tp
                                cf_exit_bar = step
                                break

                        cf_pips = (cf_exit_price - pos_entry) * pip_mult - spread_pips

                        counterfactual_records.append({
                            "entry_time": pos_entry_time,
                            "midpoint_exit_time": curr_time,
                            "direction": "BUY",
                            "entry_price": pos_entry,
                            "midpoint_exit_bar": bars_held,
                            "midpoint_trigger": exit_trigger,
                            "actual_exit_price": exit_price,
                            "actual_pips": actual_pips,
                            "tp_target_pips": tp_target,
                            "sl_risk_pips": (pos_entry - pos_sl) * pip_mult,
                            "cf_fate": cf_fate,
                            "cf_exit_bar": cf_exit_bar,
                            "cf_exit_price": cf_exit_price,
                            "cf_pips": cf_pips,
                            "alpha_delta_pips": actual_pips - cf_pips  # Positive means Midpoint check SAVED pips!
                        })

                if exit_price is None and bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Max-Hold Time"

            else:  # SHORT
                if high_price >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif low_price <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                elif is_midpoint_bar:
                    cur_gain = (pos_entry - close_arr[i]) * pip_mult
                    tp_target = (pos_entry - pos_tp) * pip_mult
                    joint_conv = (1.0 - ml_probs[i - 1]) if ml_probs is not None else 0.50

                    gain_sat = (cur_gain >= tp_target * midpoint_tp_pct)
                    conv_flip = (joint_conv < 0.50)

                    if gain_sat or conv_flip:
                        exit_price = close_arr[i]
                        exit_trigger = "Both" if (gain_sat and conv_flip) else ("Gain >= 55% TP" if gain_sat else "Conviction Flip < 0.50")
                        actual_pips = (pos_entry - exit_price) * pip_mult - spread_pips

                        # NOW EVALUATE COUNTERFACTUAL FATE:
                        cf_fate = "Max-Hold Time"
                        cf_exit_price = close_arr[pos_entry_idx + max_hold_bars]
                        cf_exit_bar = max_hold_bars

                        for step in range(bars_held + 1, max_hold_bars + 1):
                            bar_idx = pos_entry_idx + step
                            b_high = high_arr[bar_idx]
                            b_low = low_arr[bar_idx]

                            if b_high >= pos_sl:
                                cf_fate = "Stop-Loss"
                                cf_exit_price = pos_sl
                                cf_exit_bar = step
                                break
                            elif b_low <= pos_tp:
                                cf_fate = "Take-Profit"
                                cf_exit_price = pos_tp
                                cf_exit_bar = step
                                break

                        cf_pips = (pos_entry - cf_exit_price) * pip_mult - spread_pips

                        counterfactual_records.append({
                            "entry_time": pos_entry_time,
                            "midpoint_exit_time": curr_time,
                            "direction": "SELL",
                            "entry_price": pos_entry,
                            "midpoint_exit_bar": bars_held,
                            "midpoint_trigger": exit_trigger,
                            "actual_exit_price": exit_price,
                            "actual_pips": actual_pips,
                            "tp_target_pips": tp_target,
                            "sl_risk_pips": (pos_sl - pos_entry) * pip_mult,
                            "cf_fate": cf_fate,
                            "cf_exit_bar": cf_exit_bar,
                            "cf_exit_price": cf_exit_price,
                            "cf_pips": cf_pips,
                            "alpha_delta_pips": actual_pips - cf_pips
                        })

                if exit_price is None and bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Max-Hold Time"

            if exit_price is not None:
                in_pos = False

        # 2. Check Session Filter
        if session_allowed:
            in_session = any(start <= curr_hour < end for start, end in session_allowed)
            if not in_session:
                continue

        # 2b. Rollover Filter
        if p["block_rollover"] and curr_hour == 21:
            continue

        if in_pos:
            continue

        # 3. Entry Signal Generation
        signal = 0
        prob = ml_probs[i - 1]
        if prob >= long_thresh:
            signal = 1
        elif prob <= short_thresh:
            signal = -1

        if signal != 0 and p["use_model3"]:
            if signal == 1 and m3_probs_long[i - 1] < model3_threshold:
                signal = 0
            elif signal == -1 and m3_probs_short[i - 1] < model3_threshold:
                signal = 0

        if signal != 0 and (long_slope_mode != "Off" or short_slope_mode != "Off"):
            c0, c_m5, c_m10 = None, None, None
            if m5_tel is not None:
                m5_idx = np.searchsorted(m5_tel["times"], curr_time)
                t0 = m5_idx - 1
                if 2 <= t0 < m5_tel["len"]:
                    c0 = m5_tel["m1_probs"][t0]
                    c_m5 = m5_tel["m1_probs"][t0 - 1]
                    c_m10 = m5_tel["m1_probs"][t0 - 2]

            if c0 is not None and c_m5 is not None and c_m10 is not None:
                if signal == 1 and "Continuous 2-Bar" in long_slope_mode and not (c0 >= c_m5 >= c_m10):
                    signal = 0
                elif signal == -1 and "Continuous 2-Bar" in short_slope_mode and not (c0 <= c_m5 <= c_m10):
                    signal = 0

        if signal != 0:
            in_pos = True
            pos_dir = signal
            pos_entry = open_arr[i]
            pos_entry_time = curr_time
            pos_entry_idx = i

            curr_atr = atr_arr[i - 1] if not np.isnan(atr_arr[i - 1]) and atr_arr[i - 1] > 0 else 10.0
            curr_sl = max(round(curr_atr * sl_atr_mult + sl_buffer_pips, 1), 3.5)
            curr_tp = max(round(curr_atr * tp_atr_mult, 1), 6.0)

            if signal == 1:
                pos_sl = pos_entry - (curr_sl / pip_mult)
                pos_tp = pos_entry + (curr_tp / pip_mult)
            else:
                pos_sl = pos_entry + (curr_sl / pip_mult)
                pos_tp = pos_entry - (curr_tp / pip_mult)

    return pd.DataFrame(counterfactual_records)


def analyze_cf_results(cf_df: pd.DataFrame, title: str):
    print(f"\n{'='*30} {title} {'='*30}")
    n = len(cf_df)
    if n == 0:
        print("No midpoint alpha exits recorded.")
        return

    print(f"Total Midpoint Alpha Exits: {n:,}")

    # Counterfactual Fate Breakdown
    fates = cf_df["cf_fate"].value_counts()
    fates_pct = cf_df["cf_fate"].value_counts(normalize=True) * 100.0

    print("\n--- COUNTERFACTUAL FATE BREAKDOWN (IF HELD FULL TIME) ---")
    for fate, count in fates.items():
        pct = fates_pct[fate]
        sub = cf_df[cf_df["cf_fate"] == fate]
        avg_act = sub["actual_pips"].mean()
        avg_cf = sub["cf_pips"].mean()
        tot_diff = sub["alpha_delta_pips"].sum()
        print(f"  {fate:<15}: {count:4d} trades ({pct:5.1f}%) | Actual: {avg_act:+5.1f}p -> If Held: {avg_cf:+5.1f}p | Net Saved/Lost: {tot_diff:+8.1f}p")

    # Aggregate Pips Comparison
    tot_actual_pips = cf_df["actual_pips"].sum()
    tot_cf_pips = cf_df["cf_pips"].sum()
    net_alpha_saved = tot_actual_pips - tot_cf_pips

    print("\n--- OVERALL PAYOFF & ALPHA IMPACT ---")
    print(f"  Pips Actually Banked (Midpoint Alpha Exit): {tot_actual_pips:+9.1f} pips (Avg {tot_actual_pips/n:+4.1f}p / trade)")
    print(f"  Pips If Held Full Duration (Counterfactual): {tot_cf_pips:+9.1f} pips (Avg {tot_cf_pips/n:+4.1f}p / trade)")
    print(f"  Net Alpha Advantage of Midpoint Check:       {net_alpha_saved:+9.1f} pips ({'+' if net_alpha_saved > 0 else ''}{net_alpha_saved/abs(tot_cf_pips)*100.0:.1f}%)")

    # Decomposition by Exit Trigger: Gain Lock vs Conviction Flip
    print("\n--- BREAKDOWN BY EXIT TRIGGER TYPE ---")
    for trig, grp in cf_df.groupby("midpoint_trigger"):
        t_cnt = len(grp)
        t_fates = grp["cf_fate"].value_counts(normalize=True) * 100.0
        tp_pct = t_fates.get("Take-Profit", 0.0)
        sl_pct = t_fates.get("Stop-Loss", 0.0)
        mh_pct = t_fates.get("Max-Hold Time", 0.0)
        act_pips = grp["actual_pips"].sum()
        cf_pips = grp["cf_pips"].sum()
        diff = act_pips - cf_pips
        print(f"  Trigger '{trig}': {t_cnt:3d} trades | If Held: {tp_pct:.1f}% TP, {sl_pct:.1f}% SL, {mh_pct:.1f}% Timeout | Net Alpha: {diff:+7.1f}p")


def main():
    conn = sqlite3.connect(PROJECT_ROOT / "data" / "forex_params.db")
    p = pd.read_sql("SELECT * FROM pair_parameters WHERE symbol='EURUSD'", conn).to_dict(orient="records")[0]
    session_allowed = MASTER_SESSION_WINDOWS.get(p["session_window"], [(0, 24)])

    for dr in ["Last 1 Year", "Full History (4 Years)"]:
        df = load_candles(symbol="EURUSD", timeframe_str="M15", date_range=dr)
        ml_probs = compute_ml_probabilities(df, symbol="EURUSD", timeframe="M15")
        m3_probs_long = compute_model3_probabilities(df, symbol="EURUSD", direction=1, timeframe="M15")
        m3_probs_short = compute_model3_probabilities(df, symbol="EURUSD", direction=-1, timeframe="M15")

        # 1. Current Engine Check (Bars 6 to 10)
        cf_def = run_counterfactual_study(
            df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
            check_mode="current_engine"
        )
        analyze_cf_results(cf_def, f"{dr.upper()} - CURRENT ENGINE DEFAULT (BARS 6-10)")

        # 2. Optimal Check at Candle 7
        cf_c7 = run_counterfactual_study(
            df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
            check_mode="candle_7"
        )
        analyze_cf_results(cf_c7, f"{dr.upper()} - SINGLE CANDLE 7 CHECK")

        # Save to CSV for persistent research record
        csv_name = f"research/eurusd_midpoint_counterfactual_{dr.lower().replace(' ', '_').replace('(', '').replace(')', '')}.csv"
        cf_def.to_csv(PROJECT_ROOT / csv_name, index=False)
        print(f"\nSaved detailed trade-by-trade counterfactual audit to: {csv_name}")


if __name__ == "__main__":
    main()
