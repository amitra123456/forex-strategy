"""
Quick comparison script for different confirmation rules on M5 delays.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.data_loader import compute_atr, get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from config.sessions import is_in_session

symbol = "EURJPY"
p = get_pair_parameters(symbol)
pip_mult = get_pip_multiplier(symbol)

df15 = pd.read_parquet("data/historical/EURJPY_M15.parquet")
df5 = pd.read_parquet("data/historical/EURJPY_M5.parquet")
df15["time"] = pd.to_datetime(df15["time"], utc=True)
df5["time"] = pd.to_datetime(df5["time"], utc=True)
df15.sort_values("time", inplace=True)
df5.sort_values("time", inplace=True)
df15.reset_index(drop=True, inplace=True)
df5.reset_index(drop=True, inplace=True)

t_start = max(df15["time"].min(), df5["time"].min())
t_end = min(df15["time"].max(), df5["time"].max())
m15 = df15[(df15["time"] >= t_start) & (df15["time"] <= t_end)].copy().reset_index(drop=True)
m5 = df5[(df5["time"] >= t_start) & (df5["time"] <= t_end)].copy().reset_index(drop=True)

n_m15 = len(m15)
n_m5 = len(m5)
n_train_m15 = int(n_m15 * 0.70)

m15_times = m15["time"].values
m5_times = m5["time"].values
m15_to_m5_idx = np.searchsorted(m5_times, m15_times)

m1_probs = compute_ml_probabilities(m15, symbol, timeframe="M15")
m3_long = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
m3_short = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")

m5_open = m5["open"].values
m5_high = m5["high"].values
m5_low = m5["low"].values
m5_close = m5["close"].values

m15_high = m15["high"].values
m15_low = m15["low"].values
m15_close = m15["close"].values
m15_atr14 = compute_atr(m15, pip_mult, 14).values

times_ny = pd.to_datetime(m15["time"]).dt.tz_convert("America/New_York")
hours_ny = times_ny.dt.hour.values

long_thresh = float(p.get("long_thresh", 0.60))
short_thresh = float(p.get("short_thresh", 0.35))
m3_threshold = float(p.get("model3_threshold", 0.77))
use_m3 = bool(p.get("use_model3", True))
max_hold_m15 = int(p.get("max_hold_bars", 10))
max_hold_m5 = max_hold_m15 * 3
sl_mult = float(p.get("sl_atr_mult", 2.2))
tp_mult = float(p.get("tp_atr_mult", 2.4))
spread_pips = float(p.get("spread_pips", 1.0))
session_label = p.get("session_window", "🌟 EUR/JPY Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
enable_midpoint = bool(p.get("enable_midpoint_check", True))
midpoint_tp_pct = float(p.get("midpoint_tp_pct", 0.50))
lot_size = float(p.get("lot_size", 11.27))
dollar_per_pip = 10.0 * lot_size
base_capital = 100000.0

mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

def simulate_engine(delay_minutes: int, rule_mode: str, start_m15: int, end_m15: int):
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

    m15_signals = []
    for i in range(start_m15, end_m15 - 1):
        hour = hours_ny[i]
        if not is_in_session(hour, session_label):
            continue
        sig = 0
        if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold):
            sig = 1
        elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold):
            sig = -1

        if sig != 0:
            m5_idx = m15_to_m5_idx[i + 1]
            if m5_idx < n_m5:
                m15_signals.append({
                    "m15_idx": i,
                    "m5_idx": m5_idx,
                    "dir": sig,
                    "h": m15_high[i],
                    "l": m15_low[i],
                    "c": m15_close[i],
                    "atr": m15_atr14[i]
                })

    signals_by_m5 = {s["m5_idx"]: s for s in m15_signals}
    start_m5 = m15_to_m5_idx[start_m15]
    end_m5 = min(m15_to_m5_idx[end_m15 - 1], n_m5 - 1)
    pending_signal = None

    for m5_i in range(start_m5, end_m5):
        if in_pos:
            bars_held = m5_i - pos_entry_m5_idx
            h_p = m5_high[m5_i]
            l_p = m5_low[m5_i]
            c_p = m5_close[m5_i]
            exit_price = None

            cur_m15_idx = np.searchsorted(m15_times, m5_times[m5_i], side="right") - 1
            cur_m15_idx = max(0, min(cur_m15_idx, n_m15 - 1))

            if pos_dir == 1:
                if l_p <= pos_sl:
                    exit_price = pos_sl
                elif h_p >= pos_tp:
                    exit_price = pos_tp
                elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                    cur_gain = (c_p - pos_entry_price) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[cur_m15_idx] < 0.50):
                        exit_price = c_p
                elif bars_held >= max_hold_m5:
                    exit_price = c_p
            else:
                if h_p >= pos_sl:
                    exit_price = pos_sl
                elif l_p <= pos_tp:
                    exit_price = pos_tp
                elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                    cur_gain = (pos_entry_price - c_p) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[cur_m15_idx] > 0.50):
                        exit_price = c_p
                elif bars_held >= max_hold_m5:
                    exit_price = c_p

            if exit_price is not None:
                raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                net_pips = raw_pips - spread_pips
                trades.append({
                    "pips": net_pips,
                    "pnl": net_pips * dollar_per_pip,
                    "win": 1 if net_pips > 0 else 0
                })
                in_pos = False
                pos_dir = 0
            continue

        if pending_signal is not None:
            trigger_m5, s_data = pending_signal
            elapsed_m5 = m5_i - trigger_m5

            if elapsed_m5 == delay_m5_bars:
                execute = True
                if rule_mode == "unconditional":
                    execute = True
                elif rule_mode == "trap_only":
                    # Only cancel if intermediate price broke signal candle extreme
                    if s_data["dir"] == 1:
                        if min(m5_low[trigger_m5 : m5_i]) < s_data["l"]:
                            execute = False
                        if delay_minutes >= 15:
                            new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                            if m1_probs[new_m15] < 0.50:
                                execute = False
                    else:
                        if max(m5_high[trigger_m5 : m5_i]) > s_data["h"]:
                            execute = False
                        if delay_minutes >= 15:
                            new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                            if m1_probs[new_m15] > 0.50:
                                execute = False
                elif rule_mode == "candle_color":
                    # Intermediate M5 candle must be green for BUY or red for SELL
                    if s_data["dir"] == 1:
                        if m5_close[m5_i - 1] < m5_open[m5_i - 1]:
                            execute = False
                    else:
                        if m5_close[m5_i - 1] > m5_open[m5_i - 1]:
                            execute = False
                elif rule_mode == "strict":
                    # Trap + Directional Close
                    if s_data["dir"] == 1:
                        if min(m5_low[trigger_m5 : m5_i]) < s_data["l"] or m5_close[m5_i - 1] < m5_open[trigger_m5]:
                            execute = False
                        if delay_minutes >= 15:
                            new_m15 = np.searchsorted(m15_times, m5_times[m5_i - 1], side="right") - 1
                            if m1_probs[new_m15] < 0.50:
                                execute = False
                    else:
                        if max(m5_high[trigger_m5 : m5_i]) > s_data["h"] or m5_close[m5_i - 1] > m5_open[trigger_m5]:
                            execute = False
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

        if not in_pos and pending_signal is None:
            if m5_i in signals_by_m5:
                s_data = signals_by_m5[m5_i]
                if delay_minutes == 0:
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

    t_df = pd.DataFrame(trades)
    if len(t_df) == 0:
        return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pf": 0.0, "traps": 0}
    n_t = len(t_df)
    wins = t_df[t_df["win"] == 1]
    losses = t_df[t_df["win"] == 0]
    wr = len(wins) / n_t * 100.0
    tot_pnl = t_df["pnl"].sum()
    gross_win = wins["pnl"].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses["pnl"].sum()) if len(losses) > 0 else 1e-5
    pf = gross_win / gross_loss if gross_loss > 0 else 99.0
    return {"trades": n_t, "wr": wr, "pnl": tot_pnl, "pf": pf, "traps": cancelled_traps}

print("Running Rule Comparison on OOS (30% Unseen)...")
print(f"{'Delay':<8} | {'Rule':<15} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'PF':<5} | {'Traps'}")
print("-" * 75)

base = simulate_engine(0, "unconditional", n_train_m15, n_m15)
print(f"{'0 min':<8} | {'Baseline':<15} | {base['trades']:<6d} | {base['wr']:<7.1f}% | ${base['pnl']:+,.2f} | {base['pf']:<5.2f} | {base['traps']}")

for d in [5, 10, 15, 20, 25]:
    for r in ["unconditional", "trap_only", "candle_color", "strict"]:
        res = simulate_engine(d, r, n_train_m15, n_m15)
        print(f"{str(d)+' min':<8} | {r:<15} | {res['trades']:<6d} | {res['wr']:<7.1f}% | ${res['pnl']:+,.2f} | {res['pf']:<5.2f} | {res['traps']}")
