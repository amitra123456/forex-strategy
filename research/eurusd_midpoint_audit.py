"""
Forensic Midpoint Alpha Timing Research Engine for EUR/USD (ANT_FOREX Research)
Systematically evaluates at which candle (from Candle 1 to Candle 15) the Midpoint Alpha Check
yields the highest return, profit factor, win rate, and drawdown protection for EUR/USD.
"""

import sys
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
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
    get_lgbm_model,
    get_model3_model,
    compute_ml_probabilities,
    compute_model3_probabilities,
    get_pip_multiplier,
    get_dollar_per_pip,
    get_m5_telemetry,
    _build_simulation_metrics
)


def run_custom_midpoint_simulation(
    df: pd.DataFrame,
    p: Dict[str, Any],
    session_allowed: List[Tuple[int, int]],
    ml_probs: np.ndarray,
    m3_probs_long: np.ndarray,
    m3_probs_short: np.ndarray,
    midpoint_mode: str = "single_candle",  # "single_candle", "window", "from_candle_onward", "off"
    target_candle: int = 4,
    window_half_width: int = 1,
    midpoint_tp_pct: float = 0.55,
    exit_trigger_type: str = "both"  # "both", "gain_only", "conviction_only"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Step-through simulation specifically exposing parameterization of Midpoint Alpha Check timing.
    """
    pip_mult = get_pip_multiplier("EURUSD")
    dollar_per_pip = get_dollar_per_pip("EURUSD", p["lot_size"])
    capital = 100000.0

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
    dates = times_ny.dt.date.values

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

    # Pre-fetch M5 telemetry for slope filters
    m5_tel = get_m5_telemetry("EURUSD")

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_entry_time = None
    pos_entry_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_be_trigger = 0.0

    n_bars = len(df)
    start_idx = 205 if len(df) > 250 else 10

    for i in range(start_idx, n_bars - 1):
        curr_time = time_arr[i]
        curr_date = dates[i]
        curr_regime = regimes[i]
        curr_hour = hours_ny[i]
        curr_minute = minutes_ny[i]

        # 1. Manage Active Position
        if in_pos:
            bars_held = i - pos_entry_idx
            high_price = high_arr[i]
            low_price = low_arr[i]
            exit_price = None
            exit_reason = None

            # Determine whether current bar satisfies Midpoint Alpha Timing Condition
            is_midpoint_bar = False
            if midpoint_mode == "single_candle":
                is_midpoint_bar = (bars_held == target_candle)
            elif midpoint_mode == "window":
                is_midpoint_bar = (target_candle - window_half_width <= bars_held <= target_candle + window_half_width)
            elif midpoint_mode == "from_candle_onward":
                is_midpoint_bar = (target_candle <= bars_held < max_hold_bars)
            elif midpoint_mode == "default_engine":
                # Engine default: max(2, (max_hold_bars // 2) - 2) <= bars_held <= min(max_hold_bars - 2, (max_hold_bars // 2) + 2)
                is_midpoint_bar = (max(2, (max_hold_bars // 2) - 2) <= bars_held <= min(max_hold_bars - 2, (max_hold_bars // 2) + 2))
            elif midpoint_mode == "off":
                is_midpoint_bar = False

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
                    m1_p = ml_probs[i - 1] if ml_probs is not None else 0.50
                    m3_p = m3_probs_long[i - 1] if m3_probs_long is not None else 0.50
                    joint_conv = m1_p

                    gain_satisfied = (cur_gain >= tp_target * midpoint_tp_pct)
                    conviction_collapsed = (joint_conv < 0.50)

                    trigger = False
                    if exit_trigger_type == "both":
                        trigger = gain_satisfied or conviction_collapsed
                    elif exit_trigger_type == "gain_only":
                        trigger = gain_satisfied
                    elif exit_trigger_type == "conviction_only":
                        trigger = conviction_collapsed

                    if trigger:
                        exit_price = close_arr[i]
                        exit_reason = f"Midpoint-Alpha-Exit (Bar {bars_held})"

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
                    m1_p = (1.0 - ml_probs[i - 1]) if ml_probs is not None else 0.50
                    m3_p = m3_probs_short[i - 1] if m3_probs_short is not None else 0.50
                    joint_conv = m1_p

                    gain_satisfied = (cur_gain >= tp_target * midpoint_tp_pct)
                    conviction_collapsed = (joint_conv < 0.50)

                    trigger = False
                    if exit_trigger_type == "both":
                        trigger = gain_satisfied or conviction_collapsed
                    elif exit_trigger_type == "gain_only":
                        trigger = gain_satisfied
                    elif exit_trigger_type == "conviction_only":
                        trigger = conviction_collapsed

                    if trigger:
                        exit_price = close_arr[i]
                        exit_reason = f"Midpoint-Alpha-Exit (Bar {bars_held})"

                if exit_price is None and bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Max-Hold Time"

            if exit_price is not None:
                if pos_dir == 1:
                    raw_pips = (exit_price - pos_entry) * pip_mult
                else:
                    raw_pips = (pos_entry - exit_price) * pip_mult

                net_pips = raw_pips - spread_pips
                dollar_pnl = net_pips * dollar_per_pip
                ret_pct = dollar_pnl / capital

                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": curr_time,
                    "symbol": "EURUSD",
                    "direction": "BUY" if pos_dir == 1 else "SELL",
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": net_pips,
                    "pnl": dollar_pnl,
                    "return": ret_pct,
                    "reason": exit_reason,
                    "bars_held": bars_held,
                    "date": curr_date
                })
                in_pos = False

        # 2. Check Session Filter
        if session_allowed:
            in_session = any(start <= curr_hour < end for start, end in session_allowed)
            if not in_session:
                continue

        # 2b. Rollover Filter (16:45 to 17:30 ET -> 21:00 UTC)
        if p["block_rollover"] and curr_hour == 21:
            continue

        # 3. Entry Signal Generation
        if in_pos:
            continue

        signal = 0
        prob = ml_probs[i - 1]
        if prob >= long_thresh:
            signal = 1
        elif prob <= short_thresh:
            signal = -1

        # Model 3 Gate
        if signal != 0 and p["use_model3"]:
            if signal == 1 and m3_probs_long is not None:
                if m3_probs_long[i - 1] < model3_threshold:
                    signal = 0
            elif signal == -1 and m3_probs_short is not None:
                if m3_probs_short[i - 1] < model3_threshold:
                    signal = 0

        # Continuous 2-Bar Slope Filter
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

    _, _, metrics = _build_simulation_metrics(trades, capital, p["lot_size"], spread_pips, dollar_per_pip)
    trades_df = pd.DataFrame(trades)
    return trades_df, metrics


def main():
    print("=" * 85)
    print("🔬 FORENSIC MIDPOINT ALPHA TIMING RESEARCH ENGINE: EUR/USD (M15)")
    print("=" * 85)

    conn = sqlite3.connect(PROJECT_ROOT / "data" / "forex_params.db")
    p = pd.read_sql("SELECT * FROM pair_parameters WHERE symbol='EURUSD'", conn).to_dict(orient="records")[0]
    session_allowed = MASTER_SESSION_WINDOWS.get(p["session_window"], [(0, 24)])

    print(f"Current DB Parameters for EUR/USD:")
    print(f"  Max Hold Bars:     {p['max_hold_bars']} bars ({p['max_hold_bars'] * 15} minutes / 4.0 hours)")
    print(f"  Target Mode:       {p['target_mode']} (SL={p['sl_atr_mult']}x + {p['sl_buffer_pips']}p buffer, TP={p['tp_atr_mult']}x)")
    print(f"  Long/Short Thresh: {p['long_thresh']} / {p['short_thresh']}")
    print(f"  Model 3 Gate:      Threshold={p['model3_threshold']}")
    print(f"  Slope Filter:      {p['long_slope_filter']}")
    print(f"  Session Window:    {p['session_window']}")
    print(f"  Midpoint TP Pct:   {p['midpoint_tp_pct'] * 100:.0f}%\n")

    for dr in ["Last 1 Year", "Full History (4 Years)"]:
        print(f"\n{'='*35} {dr.upper()} {'='*35}")
        df = load_candles(symbol="EURUSD", timeframe_str="M15", date_range=dr)
        print(f"Loaded {len(df):,} candles.")

        print("Pre-calculating Model 1 and Model 3 probabilities...")
        ml_probs = compute_ml_probabilities(df, symbol="EURUSD", timeframe="M15")
        m3_probs_long = compute_model3_probabilities(df, symbol="EURUSD", direction=1, timeframe="M15")
        m3_probs_short = compute_model3_probabilities(df, symbol="EURUSD", direction=-1, timeframe="M15")

        # 1. Baseline: Midpoint Check OFF
        _, m_off = run_custom_midpoint_simulation(
            df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
            midpoint_mode="off"
        )

        # 2. Baseline: Current Engine Default (Window at max_hold // 2 = Bars 6 to 10)
        tdf_def, m_def = run_custom_midpoint_simulation(
            df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
            midpoint_mode="default_engine", midpoint_tp_pct=p["midpoint_tp_pct"]
        )

        print("\n--- BENCHMARK BASELINES ---")
        print(f"1. Midpoint Check OFF:              Trades={m_off['trades']:3d} | WR={m_off['win_rate_pct']:5.2f}% | PF={m_off['profit_factor']:4.2f} | Pips={m_off['total_pips']:+7.1f}p | Ret={m_off['net_return_pct']:+6.2f}% | DD={m_off['max_dd_pct']:5.2f}%")
        print(f"2. Current Engine Default (Bars 6-10): Trades={m_def['trades']:3d} | WR={m_def['win_rate_pct']:5.2f}% | PF={m_def['profit_factor']:4.2f} | Pips={m_def['total_pips']:+7.1f}p | Ret={m_def['net_return_pct']:+6.2f}% | DD={m_def['max_dd_pct']:5.2f}%")

        # 3. Sweep Exact Single Candle Checks (Candle 1 to Candle 15)
        print("\n--- SINGLE CANDLE TIMING SWEEP (Candle 1 to 15) ---")
        print(f"{'Check Candle':<14} | {'Hold Time':<10} | {'Trades':<6} | {'Win Rate':<8} | {'PF':<6} | {'Total Pips':<11} | {'Net Return':<11} | {'Max DD':<7} | {'Midpoint Exits'}")
        print("-" * 105)

        single_records = []
        for c in range(1, p["max_hold_bars"]):
            tdf_c, m_c = run_custom_midpoint_simulation(
                df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
                midpoint_mode="single_candle", target_candle=c, midpoint_tp_pct=p["midpoint_tp_pct"]
            )
            mp_exits = len(tdf_c[tdf_c["reason"].str.startswith("Midpoint")]) if tdf_c is not None and len(tdf_c) > 0 else 0
            hold_min = c * 15
            print(f"Candle {c:2d} (T+{c:2d})   | {hold_min:3d} mins   | {m_c['trades']:6d} | {m_c['win_rate_pct']:6.2f}% | {m_c['profit_factor']:4.2f} | {m_c['total_pips']:+9.1f}p | {m_c['net_return_pct']:+9.2f}% | {m_c['max_dd_pct']:5.2f}% | {mp_exits:3d} exits")
            single_records.append({
                "candle": c, "hold_mins": hold_min, "trades": m_c["trades"],
                "win_rate": m_c["win_rate_pct"], "profit_factor": m_c["profit_factor"],
                "total_pips": m_c["total_pips"], "net_return": m_c["net_return_pct"],
                "max_dd": m_c["max_dd_pct"], "mp_exits": mp_exits
            })

        # 4. Sweep "From Candle K Onwards" (Persistent Monitoring from Candle K to Expire)
        print("\n--- PERSISTENT MONITORING (From Candle K to Expiry) ---")
        print(f"{'Start Candle':<14} | {'Window':<10} | {'Trades':<6} | {'Win Rate':<8} | {'PF':<6} | {'Total Pips':<11} | {'Net Return':<11} | {'Max DD':<7} | {'Midpoint Exits'}")
        print("-" * 105)

        onward_records = []
        for c in range(1, p["max_hold_bars"] - 1):
            tdf_k, m_k = run_custom_midpoint_simulation(
                df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
                midpoint_mode="from_candle_onward", target_candle=c, midpoint_tp_pct=p["midpoint_tp_pct"]
            )
            mp_exits = len(tdf_k[tdf_k["reason"].str.startswith("Midpoint")]) if tdf_k is not None and len(tdf_k) > 0 else 0
            print(f"From Candle {c:2d} | Bars {c:2d}-15 | {m_k['trades']:6d} | {m_k['win_rate_pct']:6.2f}% | {m_k['profit_factor']:4.2f} | {m_k['total_pips']:+9.1f}p | {m_k['net_return_pct']:+9.2f}% | {m_k['max_dd_pct']:5.2f}% | {mp_exits:3d} exits")
            onward_records.append({
                "start_candle": c, "trades": m_k["trades"],
                "win_rate": m_k["win_rate_pct"], "profit_factor": m_k["profit_factor"],
                "total_pips": m_k["total_pips"], "net_return": m_k["net_return_pct"],
                "max_dd": m_k["max_dd_pct"], "mp_exits": mp_exits
            })

        # 5. Condition Decomposition at Optimal Timing: Gain Only vs Conviction Decay Only vs Both
        best_single = max(single_records, key=lambda x: x["net_return"])
        best_c = best_single["candle"]
        print(f"\n--- CONDITION DECOMPOSITION AT BEST CANDLE ({best_c} / {best_c * 15} mins) ---")
        for mode_name, cond in [("Both (Gain >= 55% OR Conviction < 0.50)", "both"),
                                ("Gain Lock Only (Gain >= 55% TP)", "gain_only"),
                                ("De-Risk Only (Conviction Flip < 0.50)", "conviction_only")]:
            tdf_cond, m_cond = run_custom_midpoint_simulation(
                df, p, session_allowed, ml_probs, m3_probs_long, m3_probs_short,
                midpoint_mode="single_candle", target_candle=best_c,
                midpoint_tp_pct=p["midpoint_tp_pct"], exit_trigger_type=cond
            )
            mp_exits = len(tdf_cond[tdf_cond["reason"].str.startswith("Midpoint")]) if tdf_cond is not None and len(tdf_cond) > 0 else 0
            print(f"  {mode_name:<45}: WR={m_cond['win_rate_pct']:5.2f}% | PF={m_cond['profit_factor']:4.2f} | Pips={m_cond['total_pips']:+7.1f}p | Ret={m_cond['net_return_pct']:+6.2f}% | DD={m_cond['max_dd_pct']:5.2f}% | Exits={mp_exits}")


if __name__ == "__main__":
    main()
