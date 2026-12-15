"""
EUR/JPY Research Study: Entry Timing & Candle Delay Optimization
Investigates whether delaying entry by 1 or 2 candles (with and without confirmation)
improves Win Rate, Profit Factor, Drawdown, and PnL on In-Sample (70%) and Out-of-Sample (30%) data.
"""

import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles, compute_atr, get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import (
    compute_ml_probabilities,
    compute_model3_probabilities
)
from config.sessions import is_in_session

def run_entry_timing_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*90)
    print("🔬 EUR/JPY ENTRY TIMING RESEARCH: 0-CANDLE vs. 1-CANDLE vs. 2-CANDLE DELAY")
    print("="*90)

    df = load_candles(symbol, "M15", date_range="All History")
    n_total = len(df)
    n_train = int(n_total * 0.70)

    t0_str = df["time"].iloc[0].strftime("%Y-%m-%d")
    t_split_str = df["time"].iloc[n_train].strftime("%Y-%m-%d")
    t1_str = df["time"].iloc[-1].strftime("%Y-%m-%d")

    print(f"Total Candles: {n_total:,} ({t0_str} to {t1_str})")
    print(f"In-Sample (70%):  0 to {n_train:,} ({t0_str} to {t_split_str})")
    print(f"Out-of-Sample (30%): {n_train:,} to {n_total:,} ({t_split_str} to {t1_str})\n")

    # Precompute arrays
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    atr14 = compute_atr(df, pip_mult, 14).values

    # Precalculate M1 and M3 probabilities
    print("Precomputing Model 1 and Model 3 signals across full history...")
    t_pre = time.time()
    m1_probs = compute_ml_probabilities(df, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(df, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(df, symbol, direction=-1, timeframe="M15")
    print(f"Signals precomputed in {time.time()-t_pre:.2f}s\n")

    times_dt = pd.to_datetime(df["time"], utc=True)
    times_ny = times_dt.dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    # Active DB parameters
    long_thresh = float(p.get("long_thresh", 0.60))
    short_thresh = float(p.get("short_thresh", 0.35))
    m3_threshold = float(p.get("model3_threshold", 0.77))
    use_m3 = bool(p.get("use_model3", True))
    max_hold_bars = int(p.get("max_hold_bars", 10))
    sl_mult = float(p.get("sl_atr_mult", 2.2))
    tp_mult = float(p.get("tp_atr_mult", 2.4))
    spread_pips = float(p.get("spread_pips", 1.0))
    session_label = p.get("session_window", "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
    enable_midpoint = bool(p.get("enable_midpoint_check", True))
    midpoint_tp_pct = float(p.get("midpoint_tp_pct", 0.50))
    lot_size = float(p.get("lot_size", 11.27))
    dollar_per_pip = 10.0 * lot_size
    base_capital = 100000.0

    # Midpoint window boundaries
    mid_start = max(2, (max_hold_bars // 2) - 2) # Bar 3 for 10 bars
    mid_end = min(max_hold_bars - 2, (max_hold_bars // 2) + 2) # Bar 7 for 10 bars

    def simulate(delay_bars: int = 0, require_confirmation: bool = False, start_idx: int = 50, end_idx: int = n_total):
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry_price = 0.0
        pos_entry_idx = 0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_tp_pips = 0.0
        pending_signal = None # (signal_bar, dir)

        for i in range(start_idx, end_idx - 1):
            # 1. Manage Active Position
            if in_pos:
                bars_held = i - pos_entry_idx
                h_p = high[i]
                l_p = low[i]
                c_p = close[i]

                exit_price = None
                exit_reason = ""

                if pos_dir == 1: # LONG
                    if l_p <= pos_sl:
                        exit_price = pos_sl
                        exit_reason = "Stop-Loss"
                    elif h_p >= pos_tp:
                        exit_price = pos_tp
                        exit_reason = "Take-Profit"
                    elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                        cur_gain = (c_p - pos_entry_price) * pip_mult
                        conv_flipped = (m1_probs[i-1] < 0.50)
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or conv_flipped:
                            exit_price = c_p
                            exit_reason = "Midpoint-Alpha-Exit"
                    elif bars_held >= max_hold_bars:
                        exit_price = c_p
                        exit_reason = "Max-Hold"
                else: # SHORT
                    if h_p >= pos_sl:
                        exit_price = pos_sl
                        exit_reason = "Stop-Loss"
                    elif l_p <= pos_tp:
                        exit_price = pos_tp
                        exit_reason = "Take-Profit"
                    elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                        cur_gain = (pos_entry_price - c_p) * pip_mult
                        conv_flipped = (m1_probs[i-1] > 0.50)
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or conv_flipped:
                            exit_price = c_p
                            exit_reason = "Midpoint-Alpha-Exit"
                    elif bars_held >= max_hold_bars:
                        exit_price = c_p
                        exit_reason = "Max-Hold"

                if exit_price is not None:
                    raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                    net_pips = raw_pips - spread_pips
                    pnl_usd = net_pips * dollar_per_pip
                    trades.append({
                        "entry_idx": pos_entry_idx,
                        "exit_idx": i,
                        "pips": net_pips,
                        "pnl": pnl_usd,
                        "win": 1 if net_pips > 0 else 0,
                        "reason": exit_reason,
                        "bars_held": bars_held
                    })
                    in_pos = False
                    pos_dir = 0
                continue

            # 2. Check Pending Delayed Entry
            if pending_signal is not None:
                sig_bar, sig_dir = pending_signal
                elapsed_delay = i - sig_bar
                if elapsed_delay == delay_bars:
                    # Delay period has elapsed, evaluate confirmation
                    execute = True
                    if require_confirmation:
                        # Directional confirmation on intermediate candle
                        if sig_dir == 1:
                            # Must not have broken bearishly below signal candle low & M1 still positive
                            if m1_probs[i] < 0.50 or close[i] < low[sig_bar]:
                                execute = False
                        else:
                            # Must not have broken bullishly above signal candle high & M1 still negative
                            if m1_probs[i] > 0.50 or close[i] > high[sig_bar]:
                                execute = False

                    if execute:
                        in_pos = True
                        pos_dir = sig_dir
                        pos_entry_idx = i
                        pos_entry_price = open_p[i]
                        c_atr = max(atr14[i], 5.0)
                        pos_tp_pips = c_atr * tp_mult
                        sl_dist = (c_atr * sl_mult) / pip_mult
                        tp_dist = pos_tp_pips / pip_mult
                        if pos_dir == 1:
                            pos_sl = pos_entry_price - sl_dist
                            pos_tp = pos_entry_price + tp_dist
                        else:
                            pos_sl = pos_entry_price + sl_dist
                            pos_tp = pos_entry_price - tp_dist
                    pending_signal = None
                elif elapsed_delay > delay_bars:
                    pending_signal = None

            # 3. Check for New Signal at Candle Close
            if not in_pos and pending_signal is None:
                hour = hours_ny[i]
                if not is_in_session(hour, session_label):
                    continue

                sig = 0
                if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold):
                    sig = 1
                elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold):
                    sig = -1

                if sig != 0:
                    if delay_bars == 0:
                        # Immediate entry on next bar open
                        in_pos = True
                        pos_dir = sig
                        pos_entry_idx = i + 1
                        pos_entry_price = open_p[i + 1]
                        c_atr = max(atr14[i], 5.0)
                        pos_tp_pips = c_atr * tp_mult
                        sl_dist = (c_atr * sl_mult) / pip_mult
                        tp_dist = pos_tp_pips / pip_mult
                        if pos_dir == 1:
                            pos_sl = pos_entry_price - sl_dist
                            pos_tp = pos_entry_price + tp_dist
                        else:
                            pos_sl = pos_entry_price + sl_dist
                            pos_tp = pos_entry_price - tp_dist
                    else:
                        pending_signal = (i, sig)

        # Compute summary metrics
        t_df = pd.DataFrame(trades)
        if len(t_df) == 0:
            return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "max_dd": 0.0, "sharpe": 0.0}

        n_t = len(t_df)
        wins = t_df[t_df["win"] == 1]
        losses = t_df[t_df["win"] == 0]
        wr = len(wins) / n_t * 100.0
        tot_pips = t_df["pips"].sum()
        tot_pnl = t_df["pnl"].sum()

        gross_win = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 1e-5
        pf = gross_win / gross_loss if gross_loss > 0 else 99.0

        # Equity curve & drawdown
        equity = base_capital + t_df["pnl"].cumsum()
        peak = equity.cummax()
        dd = (equity - peak) / peak * 100.0
        max_dd = dd.min()

        # Sharpe ratio
        ret = t_df["pnl"] / base_capital
        sharpe = (ret.mean() / (ret.std() + 1e-8)) * np.sqrt(252 * (n_t / max(1, (end_idx - start_idx) / (24*4)))) if len(ret) > 1 else 0.0

        return {
            "trades": n_t,
            "wr": wr,
            "pnl": tot_pnl,
            "pips": tot_pips,
            "pf": pf,
            "max_dd": max_dd,
            "sharpe": sharpe
        }

    modes = [
        ("Original Entry (0-Candle Delay / Immediate)", 0, False),
        ("1-Candle Delay (Unconditional Wait)",         1, False),
        ("1-Candle Delay (Confirmed by Next Candle)",    1, True),
        ("2-Candles Delay (Unconditional Wait)",        2, False),
        ("2-Candles Delay (Confirmed by 2 Candles)",     2, True),
    ]

    all_results = []
    print("Executing simulations across IS (70%), OOS (30%), and Full History...\n")

    for name, delay, conf in modes:
        t_is = simulate(delay_bars=delay, require_confirmation=conf, start_idx=50, end_idx=n_train)
        t_oos = simulate(delay_bars=delay, require_confirmation=conf, start_idx=n_train, end_idx=n_total)
        t_full = simulate(delay_bars=delay, require_confirmation=conf, start_idx=50, end_idx=n_total)

        all_results.append({
            "name": name,
            "delay": delay,
            "conf": conf,
            "is": t_is,
            "oos": t_oos,
            "full": t_full
        })
        print(f"  [DONE] {name}")

    # Output Comparative Tables
    def print_section(title, key):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'Strategy / Entry Mode':<44} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Sharpe':<6}")
        print("-" * 115)
        for r in all_results:
            m = r[key]
            pnl_s = f"${m['pnl']:+,.2f}"
            print(f"{r['name']:<44} | {m['trades']:<6d} | {m['wr']:<7.1f}% | {pnl_s:<14} | {m['pips']:<+9.1f} | {m['pf']:<5.2f} | {m['max_dd']:<6.2f}% | {m['sharpe']:<6.2f}")
        print("="*115)

    print_section("IN-SAMPLE RESULTS (70% Data: Sept 2022 – June 2025 | 70,310 Bars)", "is")
    print_section("OUT-OF-SAMPLE RESULTS (30% Data: June 2025 – Sept 2026 | 30,133 Bars)", "oos")
    print_section("FULL 4-YEAR COMBINED HISTORY (100,443 Bars)", "full")

    return all_results

if __name__ == "__main__":
    run_entry_timing_study()
