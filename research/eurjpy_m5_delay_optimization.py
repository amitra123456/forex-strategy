"""
EUR/JPY Research Study: Multi-Timeframe M5 Entry Delay Optimization (0, 5, 10, 15, 20, 25 min)
Tests 5-minute increment confirmation delays against immediate 0-min baseline on EUR/JPY.
Evaluates In-Sample (70%) and Out-of-Sample (30%) across the full 100,000-candle M5 dataset.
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

from data.data_loader import compute_atr, get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import (
    compute_ml_probabilities,
    compute_model3_probabilities
)
from config.sessions import is_in_session

def run_m5_delay_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*95)
    print("🔬 EUR/JPY ENTRY TIMING OPTIMIZATION: 0 vs 5 vs 10 vs 15 vs 20 vs 25 MIN DELAY")
    print("="*95)

    df_m15 = pd.read_parquet("data/historical/EURJPY_M15.parquet")
    df_m5 = pd.read_parquet("data/historical/EURJPY_M5.parquet")

    df_m15["time"] = pd.to_datetime(df_m15["time"], utc=True)
    df_m5["time"] = pd.to_datetime(df_m5["time"], utc=True)

    df_m15.sort_values("time", inplace=True)
    df_m5.sort_values("time", inplace=True)
    df_m15.reset_index(drop=True, inplace=True)
    df_m5.reset_index(drop=True, inplace=True)

    t_start = max(df_m15["time"].min(), df_m5["time"].min())
    t_end = min(df_m15["time"].max(), df_m5["time"].max())

    # Filter to common overlap
    m15 = df_m15[(df_m15["time"] >= t_start) & (df_m15["time"] <= t_end)].copy().reset_index(drop=True)
    m5 = df_m5[(df_m5["time"] >= t_start) & (df_m5["time"] <= t_end)].copy().reset_index(drop=True)

    n_m15 = len(m15)
    n_m5 = len(m5)
    n_train_m15 = int(n_m15 * 0.70)

    t0_str = m15["time"].iloc[0].strftime("%Y-%m-%d")
    t_split_str = m15["time"].iloc[n_train_m15].strftime("%Y-%m-%d")
    t1_str = m15["time"].iloc[-1].strftime("%Y-%m-%d")

    print(f"Dataset: {n_m15:,} M15 bars & {n_m5:,} M5 bars ({t0_str} to {t1_str})")
    print(f"In-Sample (70%):  0 to {n_train_m15:,} M15 bars ({t0_str} to {t_split_str})")
    print(f"Out-of-Sample (30%): {n_train_m15:,} to {n_m15:,} M15 bars ({t_split_str} to {t1_str})\n")

    # Fast mapping from M15 to M5 indices using searchsorted
    m15_times = m15["time"].values
    m5_times = m5["time"].values
    m15_to_m5_idx = np.searchsorted(m5_times, m15_times)

    # Precalculate M15 Model 1 and Model 3 signals
    print("Precomputing Model 1 and Model 3 signals on M15 bars...")
    t_pre = time.time()
    m1_probs = compute_ml_probabilities(m15, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")
    print(f"Signals precomputed in {time.time()-t_pre:.2f}s\n")

    # Precompute arrays for speed
    m5_open = m5["open"].values
    m5_high = m5["high"].values
    m5_low = m5["low"].values
    m5_close = m5["close"].values

    m15_open = m15["open"].values
    m15_high = m15["high"].values
    m15_low = m15["low"].values
    m15_close = m15["close"].values
    m15_atr14 = compute_atr(m15, pip_mult, 14).values

    times_ny = pd.to_datetime(m15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    # Active DB parameters
    long_thresh = float(p.get("long_thresh", 0.60))
    short_thresh = float(p.get("short_thresh", 0.35))
    m3_threshold = float(p.get("model3_threshold", 0.77))
    use_m3 = bool(p.get("use_model3", True))
    max_hold_m15 = int(p.get("max_hold_bars", 10))
    max_hold_m5 = max_hold_m15 * 3 # 30 M5 bars
    sl_mult = float(p.get("sl_atr_mult", 2.2))
    tp_mult = float(p.get("tp_atr_mult", 2.4))
    spread_pips = float(p.get("spread_pips", 1.0))
    session_label = p.get("session_window", "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
    enable_midpoint = bool(p.get("enable_midpoint_check", True))
    midpoint_tp_pct = float(p.get("midpoint_tp_pct", 0.50))
    lot_size = float(p.get("lot_size", 11.27))
    dollar_per_pip = 10.0 * lot_size
    base_capital = 100000.0

    # Midpoint window in M5 bars (bars 9 to 21 on M5 = bars 3 to 7 on M15)
    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    def simulate(delay_minutes: int, require_confirmation: bool, start_m15_idx: int, end_m15_idx: int):
        delay_m5_bars = delay_minutes // 5
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry_price = 0.0
        pos_entry_m5_idx = 0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_tp_pips = 0.0
        cancelled_traps = 0

        # Build list of eligible M15 signals
        m15_signals = []
        for i in range(start_m15_idx, end_m15_idx - 1):
            hour = hours_ny[i]
            if not is_in_session(hour, session_label):
                continue
            sig = 0
            if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold):
                sig = 1
            elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold):
                sig = -1

            if sig != 0:
                # Signal closes at start of bar i+1
                m5_idx = m15_to_m5_idx[i + 1]
                if m5_idx < n_m5:
                    m15_signals.append({
                        "m15_idx": i,
                        "m5_idx": m5_idx,
                        "dir": sig,
                        "h": m15_high[i],
                        "l": m15_low[i],
                        "atr": m15_atr14[i]
                    })

        # Signal map indexed by trigger M5 bar
        signals_by_m5 = {s["m5_idx"]: s for s in m15_signals}

        # Step through M5 bars
        start_m5 = m15_to_m5_idx[start_m15_idx]
        end_m5 = min(m15_to_m5_idx[end_m15_idx - 1], n_m5 - 1)

        pending_signal = None # (m5_trigger, sig_data)

        for m5_i in range(start_m5, end_m5):
            # 1. Manage Active Position on M5
            if in_pos:
                bars_held = m5_i - pos_entry_m5_idx
                h_p = m5_high[m5_i]
                l_p = m5_low[m5_i]
                c_p = m5_close[m5_i]

                exit_price = None
                exit_reason = ""

                # Current M15 index for conviction flip check
                cur_m15_idx = np.searchsorted(m15_times, m5_times[m5_i], side="right") - 1
                cur_m15_idx = max(0, min(cur_m15_idx, n_m15 - 1))

                if pos_dir == 1: # LONG
                    if l_p <= pos_sl:
                        exit_price = pos_sl
                        exit_reason = "Stop-Loss"
                    elif h_p >= pos_tp:
                        exit_price = pos_tp
                        exit_reason = "Take-Profit"
                    elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                        cur_gain = (c_p - pos_entry_price) * pip_mult
                        conv_flipped = (m1_probs[cur_m15_idx] < 0.50)
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or conv_flipped:
                            exit_price = c_p
                            exit_reason = "Midpoint-Alpha-Exit"
                    elif bars_held >= max_hold_m5:
                        exit_price = c_p
                        exit_reason = "Max-Hold"
                else: # SHORT
                    if h_p >= pos_sl:
                        exit_price = pos_sl
                        exit_reason = "Stop-Loss"
                    elif l_p <= pos_tp:
                        exit_price = pos_tp
                        exit_reason = "Take-Profit"
                    elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                        cur_gain = (pos_entry_price - c_p) * pip_mult
                        conv_flipped = (m1_probs[cur_m15_idx] > 0.50)
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or conv_flipped:
                            exit_price = c_p
                            exit_reason = "Midpoint-Alpha-Exit"
                    elif bars_held >= max_hold_m5:
                        exit_price = c_p
                        exit_reason = "Max-Hold"

                if exit_price is not None:
                    raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                    net_pips = raw_pips - spread_pips
                    pnl_usd = net_pips * dollar_per_pip
                    trades.append({
                        "pips": net_pips,
                        "pnl": pnl_usd,
                        "win": 1 if net_pips > 0 else 0,
                        "reason": exit_reason
                    })
                    in_pos = False
                    pos_dir = 0
                continue

            # 2. Check Pending Signal Delay / Confirmation
            if pending_signal is not None:
                trigger_m5, s_data = pending_signal
                elapsed_m5 = m5_i - trigger_m5

                if elapsed_m5 == delay_m5_bars:
                    # Delay period has elapsed, verify confirmation
                    execute = True
                    if require_confirmation:
                        if s_data["dir"] == 1: # BUY
                            # 1. Did not violate M15 signal candle low
                            lowest_in_delay = min(m5_low[trigger_m5 : m5_i])
                            if lowest_in_delay < s_data["l"]:
                                execute = False
                            # 2. Latest M5 closed bullish or flat vs trigger open
                            if m5_close[m5_i - 1] < m5_open[trigger_m5]:
                                execute = False
                            # 3. If delay >= 15m, check if new M15 candle flipped bearish
                            if delay_minutes >= 15:
                                new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                                if m1_probs[new_m15] < 0.50:
                                    execute = False
                        else: # SELL
                            # 1. Did not violate M15 signal candle high
                            highest_in_delay = max(m5_high[trigger_m5 : m5_i])
                            if highest_in_delay > s_data["h"]:
                                execute = False
                            # 2. Latest M5 closed bearish or flat vs trigger open
                            if m5_close[m5_i - 1] > m5_open[trigger_m5]:
                                execute = False
                            # 3. If delay >= 15m, check if new M15 candle flipped bullish
                            if delay_minutes >= 15:
                                new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                                if m1_probs[new_m15] > 0.50:
                                    execute = False

                    if execute:
                        in_pos = True
                        pos_dir = s_data["dir"]
                        pos_entry_m5_idx = m5_i
                        pos_entry_price = m5_open[m5_i]
                        c_atr = max(s_data["atr"], 5.0)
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
                        cancelled_traps += 1
                    pending_signal = None
                elif elapsed_m5 > delay_m5_bars:
                    pending_signal = None

            # 3. Check for New M15 Signal arriving at this M5 bar
            if not in_pos and pending_signal is None:
                if m5_i in signals_by_m5:
                    s_data = signals_by_m5[m5_i]
                    if delay_minutes == 0:
                        # Immediate entry
                        in_pos = True
                        pos_dir = s_data["dir"]
                        pos_entry_m5_idx = m5_i
                        pos_entry_price = m5_open[m5_i]
                        c_atr = max(s_data["atr"], 5.0)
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
                        pending_signal = (m5_i, s_data)

        # Performance Metrics
        t_df = pd.DataFrame(trades)
        if len(t_df) == 0:
            return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "max_dd": 0.0, "sharpe": 0.0, "traps": 0}

        n_t = len(t_df)
        wins = t_df[t_df["win"] == 1]
        losses = t_df[t_df["win"] == 0]
        wr = len(wins) / n_t * 100.0
        tot_pips = t_df["pips"].sum()
        tot_pnl = t_df["pnl"].sum()

        gross_win = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 1e-5
        pf = gross_win / gross_loss if gross_loss > 0 else 99.0

        equity = base_capital + t_df["pnl"].cumsum()
        peak = equity.cummax()
        dd = (equity - peak) / peak * 100.0
        max_dd = dd.min()

        ret = t_df["pnl"] / base_capital
        sharpe = (ret.mean() / (ret.std() + 1e-8)) * np.sqrt(252 * (n_t / max(1, (end_m5 - start_m5) / (24*12)))) if len(ret) > 1 else 0.0

        return {
            "trades": n_t,
            "wr": wr,
            "pnl": tot_pnl,
            "pips": tot_pips,
            "pf": pf,
            "max_dd": max_dd,
            "sharpe": sharpe,
            "traps": cancelled_traps
        }

    delay_cases = [
        ("0 min (Immediate / Baseline)",   0, False),
        ("5 min Delay (Confirmed M5)",     5, True),
        ("10 min Delay (Confirmed M5)",   10, True),
        ("15 min Delay (Confirmed M5)",   15, True),
        ("20 min Delay (Confirmed M5)",   20, True),
        ("25 min Delay (Confirmed M5)",   25, True),
    ]

    all_results = []
    print("Running simulations across In-Sample (70%) and Out-of-Sample (30%)...\n")

    for name, delay, conf in delay_cases:
        t_is = simulate(delay, conf, 50, n_train_m15)
        t_oos = simulate(delay, conf, n_train_m15, n_m15)
        t_full = simulate(delay, conf, 50, n_m15)
        all_results.append({
            "name": name,
            "delay": delay,
            "is": t_is,
            "oos": t_oos,
            "full": t_full
        })
        print(f"  [DONE] {name}")

    def print_table(title, key):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'Confirmation Delay Window':<32} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Sharpe':<6} | {'Traps Filtered'}")
        print("-" * 115)
        for r in all_results:
            m = r[key]
            pnl_s = f"${m['pnl']:+,.2f}"
            print(f"{r['name']:<32} | {m['trades']:<6d} | {m['wr']:<7.1f}% | {pnl_s:<14} | {m['pips']:<+9.1f} | {m['pf']:<5.2f} | {m['max_dd']:<6.2f}% | {m['sharpe']:<6.2f} | {m['traps']}")
        print("="*115)

    print_table("OUT-OF-SAMPLE RESULTS (30% Unseen: ~5 Months | 30,000 M5 Bars)", "oos")
    print_table("IN-SAMPLE RESULTS (70% Training: ~11 Months | 70,000 M5 Bars)", "is")
    print_table("FULL 16-MONTH OVERLAP HISTORY (100,000 M5 Bars)", "full")

    return all_results

if __name__ == "__main__":
    run_m5_delay_study()

