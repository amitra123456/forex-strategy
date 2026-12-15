"""
Deep-dive cross-tabulation: Trade Outcome vs. Absolute M1 Level at Open vs. M1 Slope.
Analyzes whether a high M1 level protects against a negative slope, or if negative slope
indicates an exhaustion trap regardless of the initial conviction level.
"""

import sys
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
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from config.sessions import is_in_session

def run_level_vs_slope_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🔬 CROSS-TABULATION: ABSOLUTE M1 LEVEL AT OPEN vs. M1 SLOPE (INTO THE CLOSE)")
    print("="*105)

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

    print("Precomputing Model 1 and Model 3 signals...")
    m1_probs_m15 = compute_ml_probabilities(m15, symbol, timeframe="M15")
    m3_long_m15 = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
    m3_short_m15 = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")

    m1_probs_m5 = compute_ml_probabilities(m5, symbol, timeframe="M5")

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

    m5_open = m5["open"].values
    m5_high = m5["high"].values
    m5_low = m5["low"].values
    m5_close = m5["close"].values
    m15_atr14 = compute_atr(m15, pip_mult, 14).values

    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry_price = 0.0
    pos_entry_m5_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    cur_t = None

    for m5_i in range(100, n_m5 - 1):
        if in_pos:
            bars_held = m5_i - pos_entry_m5_idx
            hp = m5_high[m5_i]; lp = m5_low[m5_i]; cp = m5_close[m5_i]
            exit_price = None

            cur_m15_idx = np.searchsorted(m15_times, m5_times[m5_i], side="right") - 1
            cur_m15_idx = max(0, min(cur_m15_idx, n_m15 - 1))

            if pos_dir == 1:
                if lp <= pos_sl: exit_price = pos_sl
                elif hp >= pos_tp: exit_price = pos_tp
                elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                    cur_gain = (cp - pos_entry_price) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs_m15[cur_m15_idx] < 0.50):
                        exit_price = cp
                elif bars_held >= max_hold_m5: exit_price = cp
            else:
                if hp >= pos_sl: exit_price = pos_sl
                elif lp <= pos_tp: exit_price = pos_tp
                elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                    cur_gain = (pos_entry_price - cp) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs_m15[cur_m15_idx] > 0.50):
                        exit_price = cp
                elif bars_held >= max_hold_m5: exit_price = cp

            if exit_price is not None:
                raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                net_pips = raw_pips - spread_pips
                cur_t["net_pips"] = net_pips
                cur_t["pnl"] = net_pips * dollar_per_pip
                cur_t["win"] = 1 if net_pips > 0 else 0
                trades.append(cur_t)
                in_pos = False
                pos_dir = 0
                cur_t = None
            continue

        if not in_pos:
            m15_i = np.searchsorted(m15_times, m5_times[m5_i])
            if m15_i < n_m15 and m15_to_m5_idx[m15_i] == m5_i and m15_i > 0:
                sig_bar = m15_i - 1
                hour = hours_ny[sig_bar]
                if is_in_session(hour, session_label):
                    sig = 0
                    if m1_probs_m15[sig_bar] >= long_thresh and (not use_m3 or m3_long_m15[sig_bar] >= m3_threshold): sig = 1
                    elif m1_probs_m15[sig_bar] <= short_thresh and (not use_m3 or m3_short_m15[sig_bar] >= m3_threshold): sig = -1

                    if sig != 0:
                        t0_idx = m5_i - 1
                        m5_minus_5 = m5_i - 2

                        conv = lambda idx: m1_probs_m5[idx] if sig == 1 else (1.0 - m1_probs_m5[idx])
                        conv_0 = conv(t0_idx)
                        conv_m5 = conv(m5_minus_5)
                        slope_5m = conv_0 - conv_m5

                        in_pos = True
                        pos_dir = sig
                        pos_entry_m5_idx = m5_i
                        pos_entry_price = m5_open[m5_i]
                        c_atr = max(m15_atr14[sig_bar], 5.0)
                        pos_tp_pips = c_atr * tp_mult
                        sl_d = (c_atr * sl_mult) / pip_mult
                        tp_d = pos_tp_pips / pip_mult
                        pos_sl = pos_entry_price - sl_d if pos_dir == 1 else pos_entry_price + sl_d
                        pos_tp = pos_entry_price + tp_d if pos_dir == 1 else pos_entry_price - tp_d

                        cur_t = {
                            "conv_0": conv_0,
                            "conv_m5": conv_m5,
                            "slope_5m": slope_5m,
                            "is_oos": 1 if sig_bar >= n_train_m15 else 0
                        }

    df = pd.DataFrame(trades)
    print(f"Total baseline trades simulated: {len(df):,} ({len(df[df['is_oos']==0]):,} Train, {len(df[df['is_oos']==1]):,} OOS)\n")

    # Define M1 Level Buckets at Open:
    # 0.60 to 0.65 (Moderate)
    # 0.65 to 0.70 (Strong)
    # 0.70 to 0.75 (Very Strong)
    # 0.75+        (Extreme / High Conviction)
    bins_level = [0.0, 0.65, 0.70, 0.75, 1.0]
    labels_level = ["Moderate (60-65%)", "Strong (65-70%)", "Very Strong (70-75%)", "Extreme (75%+)"]
    df["m1_bucket"] = pd.cut(df["conv_0"], bins=bins_level, labels=labels_level, right=False)

    # Define Slope Buckets:
    # Positive Slope: slope >= 0.0
    # Negative Slope: slope < 0.0
    df["slope_dir"] = np.where(df["slope_5m"] >= 0.0, "Positive Slope (>= 0)", "Negative Slope (< 0)")

    for scope_name, df_scope in [("OUT-OF-SAMPLE (30% Blind Unseen | 353 Trades)", df[df["is_oos"] == 1]),
                                 ("FULL 16-MONTH DATASET (1,004 Trades)", df)]:
        print("="*115)
        print(f"📊 {scope_name}: CROSS-TABULATION MATRIX (M1 LEVEL vs. M1 SLOPE)")
        print("="*115)
        print(f"{'M1 Level at Open':<24} | {'M1 Slope into Close':<24} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'PF':<5} | {'Loss Rate'}")
        print("-" * 115)

        for lvl in labels_level:
            sub_lvl = df_scope[df_scope["m1_bucket"] == lvl]
            if len(sub_lvl) == 0: continue

            for s_dir in ["Positive Slope (>= 0)", "Negative Slope (< 0)"]:
                cell = sub_lvl[sub_lvl["slope_dir"] == s_dir]
                if len(cell) == 0: continue
                n = len(cell)
                wins = len(cell[cell["win"] == 1])
                losses = len(cell[cell["win"] == 0])
                wr = wins / n * 100.0
                loss_rate = losses / n * 100.0
                pnl = cell["pnl"].sum()
                gw = cell[cell["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
                gl = abs(cell[cell["win"] == 0]["pnl"].sum()) if losses > 0 else 1e-5
                pf = gw / gl if gl > 0 else 99.0
                pnl_s = f"${pnl:+,.2f}"

                tag = "🚨 HIGH RISK" if loss_rate > 15.0 else ("🏆 SAFE" if wr > 90.0 else "")
                print(f"{lvl:<24} | {s_dir:<24} | {n:<6d} | {wr:<7.1f}% | {pnl_s:<14} | {pf:<5.2f} | {loss_rate:5.1f}% {tag}")
            print("-" * 115)

        # Marginal summary: Level only
        print("\n📈 SUMMARY: WIN RATE & PROFIT FACTOR BY M1 LEVEL ALONE (IGNORING SLOPE):")
        for lvl in labels_level:
            sub = df_scope[df_scope["m1_bucket"] == lvl]
            if len(sub) == 0: continue
            n = len(sub); wins = len(sub[sub["win"] == 1])
            pnl = sub["pnl"].sum()
            gw = sub[sub["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
            gl = abs(sub[sub["win"] == 0]["pnl"].sum()) if len(sub) - wins > 0 else 1e-5
            pf = gw / gl if gl > 0 else 99.0
            print(f"  • {lvl:<24}: Trades={n:<4} | Win Rate={wins/n*100:5.1f}% | Net PnL=${pnl:+12,.2f} | Profit Factor={pf:5.2f}")

        # Marginal summary: Slope only
        print("\n📈 SUMMARY: WIN RATE & PROFIT FACTOR BY SLOPE ALONE (IGNORING LEVEL):")
        for s_dir in ["Positive Slope (>= 0)", "Negative Slope (< 0)"]:
            sub = df_scope[df_scope["slope_dir"] == s_dir]
            if len(sub) == 0: continue
            n = len(sub); wins = len(sub[sub["win"] == 1])
            pnl = sub["pnl"].sum()
            gw = sub[sub["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
            gl = abs(sub[sub["win"] == 0]["pnl"].sum()) if len(sub) - wins > 0 else 1e-5
            pf = gw / gl if gl > 0 else 99.0
            print(f"  • {s_dir:<24}: Trades={n:<4} | Win Rate={wins/n*100:5.1f}% | Net PnL=${pnl:+12,.2f} | Profit Factor={pf:5.2f}")

if __name__ == "__main__":
    run_level_vs_slope_study()
