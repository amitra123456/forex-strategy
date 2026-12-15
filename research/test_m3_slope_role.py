"""
Research Study: Does the slope of Model 3 (M3) also play a role?
Evaluates:
1. M3 slope alone at T-5m and T-10m for Longs and Shorts:
   - Does rising M3 conviction improve Win Rate and Profit Factor?
   - Does falling M3 conviction predict losers?
2. Confluence of M1 slope AND M3 slope:
   - Double Positive (Both M1 and M3 accelerating)
   - M1 Positive, M3 Negative
   - M1 Negative, M3 Positive
   - Double Negative (Both fading)
Evaluated across Out-of-Sample (30%) and Full Dataset on EUR/JPY.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import compute_atr, get_pip_multiplier
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from config.sessions import is_in_session

def run_m3_slope_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*115)
    print("🔬 MODEL 3 (M3) SLOPE RESEARCH STUDY: DOES M3 SLOPE PLAY A CRITICAL ROLE?")
    print("="*115)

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

    print("Precomputing Model 1 and Model 3 signals on M15 and M5...")
    m1_probs_m15 = compute_ml_probabilities(m15, symbol, timeframe="M15")
    m3_long_m15 = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
    m3_short_m15 = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")

    m1_probs_m5 = compute_ml_probabilities(m5, symbol, timeframe="M5")
    m3_long_m5 = compute_model3_probabilities(m5, symbol, direction=1, timeframe="M15")
    m3_short_m5 = compute_model3_probabilities(m5, symbol, direction=-1, timeframe="M15")

    times_ny = pd.to_datetime(m15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    # Strategy Parameters
    long_thresh = float(p.get("long_thresh", 0.60))
    short_thresh = float(p.get("short_thresh", 0.40))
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
                    if m1_probs_m15[sig_bar] >= long_thresh and (not use_m3 or m3_long_m15[sig_bar] >= m3_threshold):
                        sig = 1
                    elif m1_probs_m15[sig_bar] <= short_thresh and (not use_m3 or m3_short_m15[sig_bar] >= m3_threshold):
                        sig = -1

                    if sig != 0:
                        t0_idx = m5_i - 1
                        m5_minus_5 = m5_i - 2
                        m5_minus_10 = m5_i - 3

                        # M1 directional conviction
                        conv_m1_0 = m1_probs_m5[t0_idx] if sig == 1 else (1.0 - m1_probs_m5[t0_idx])
                        conv_m1_m5 = m1_probs_m5[m5_minus_5] if sig == 1 else (1.0 - m1_probs_m5[m5_minus_5])
                        conv_m1_m10 = m1_probs_m5[m5_minus_10] if sig == 1 else (1.0 - m1_probs_m5[m5_minus_10])

                        m1_slope_5m = conv_m1_0 - conv_m1_m5
                        m1_slope_10m = conv_m1_0 - conv_m1_m10

                        # M3 directional probability (M3 is already direction-specific)
                        m3_arr = m3_long_m5 if sig == 1 else m3_short_m5
                        m3_0 = m3_arr[t0_idx]
                        m3_m5 = m3_arr[m5_minus_5]
                        m3_m10 = m3_arr[m5_minus_10]

                        m3_slope_5m = m3_0 - m3_m5
                        m3_slope_10m = m3_0 - m3_m10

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
                            "dir": "BUY" if sig == 1 else "SELL",
                            "m1_0": conv_m1_0,
                            "m1_slope_5m": m1_slope_5m,
                            "m1_slope_10m": m1_slope_10m,
                            "m3_0": m3_0,
                            "m3_slope_5m": m3_slope_5m,
                            "m3_slope_10m": m3_slope_10m,
                            "is_m1_slope_pos": m1_slope_5m >= 0,
                            "is_m3_slope_5m_pos": m3_slope_5m >= 0,
                            "is_m3_slope_10m_pos": m3_slope_10m >= 0,
                            "is_oos": 1 if sig_bar >= n_train_m15 else 0
                        }

    df_trades = pd.DataFrame(trades)
    print(f"Captured {len(df_trades):,} total trades ({len(df_trades[df_trades['is_oos']==0]):,} Train, {len(df_trades[df_trades['is_oos']==1]):,} OOS)")

    def report(sub_df, title):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'Condition':<46} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'PF':<5} | {'Loss Rate'}")
        print("-" * 115)

        categories = [
            ("BASELINE (All Trades)", sub_df),
            ("-" * 46, None),
            ("M3 SLOPE AT T-5m:", None),
            ("  ├── M3 Slope >= 0 (T-5m)", sub_df[sub_df["is_m3_slope_5m_pos"] == True]),
            ("  └── M3 Slope < 0 (T-5m Fading)", sub_df[sub_df["is_m3_slope_5m_pos"] == False]),
            ("-" * 46, None),
            ("M3 SLOPE AT T-10m:", None),
            ("  ├── M3 Slope >= 0 (T-10m)", sub_df[sub_df["is_m3_slope_10m_pos"] == True]),
            ("  └── M3 Slope < 0 (T-10m Fading)", sub_df[sub_df["is_m3_slope_10m_pos"] == False]),
            ("-" * 46, None),
            ("M1 & M3 CONFLUENCE MATRIX (T-5m):", None),
            ("  ├── 🚀 BOTH M1 & M3 Rising (M1>=0 & M3>=0)", sub_df[(sub_df["is_m1_slope_pos"] == True) & (sub_df["is_m3_slope_5m_pos"] == True)]),
            ("  ├── ⚠️ M1 Rising, M3 Fading (M1>=0 & M3<0)", sub_df[(sub_df["is_m1_slope_pos"] == True) & (sub_df["is_m3_slope_5m_pos"] == False)]),
            ("  ├── ⚠️ M1 Fading, M3 Rising (M1<0 & M3>=0)", sub_df[(sub_df["is_m1_slope_pos"] == False) & (sub_df["is_m3_slope_5m_pos"] == True)]),
            ("  └── 🚨 BOTH Fading (M1<0 & M3<0)", sub_df[(sub_df["is_m1_slope_pos"] == False) & (sub_df["is_m3_slope_5m_pos"] == False)]),
            ("-" * 46, None),
            ("LONGS: M3 Slope Breakdown:", None),
            ("  ├── Long + M3 Slope >= 0 (Rising)", sub_df[(sub_df["dir"] == "BUY") & (sub_df["is_m3_slope_5m_pos"] == True)]),
            ("  ├── Long + Both M1 & M3 Rising", sub_df[(sub_df["dir"] == "BUY") & (sub_df["is_m1_slope_pos"] == True) & (sub_df["is_m3_slope_5m_pos"] == True)]),
            ("  └── Long + M3 Slope < 0 (Fading)", sub_df[(sub_df["dir"] == "BUY") & (sub_df["is_m3_slope_5m_pos"] == False)]),
            ("-" * 46, None),
            ("SHORTS: M3 Slope Breakdown:", None),
            ("  ├── Short + M3 Slope >= 0 (Rising Bearish)", sub_df[(sub_df["dir"] == "SELL") & (sub_df["is_m3_slope_5m_pos"] == True)]),
            ("  ├── Short + Both M1 & M3 Rising Bearish", sub_df[(sub_df["dir"] == "SELL") & (sub_df["is_m1_slope_pos"] == True) & (sub_df["is_m3_slope_5m_pos"] == True)]),
            ("  └── Short + M3 Slope < 0 (Fading Bearish)", sub_df[(sub_df["dir"] == "SELL") & (sub_df["is_m3_slope_5m_pos"] == False)]),
        ]

        for c_name, grp in categories:
            if grp is None:
                if c_name.startswith("-"):
                    print("-" * 115)
                else:
                    print(f"{c_name}")
                continue
            if len(grp) == 0:
                print(f"{c_name:<46} | 0      | 0.0%     | $+0.00         | 0.00  | 0.0%")
                continue
            n = len(grp)
            wins = len(grp[grp["win"] == 1])
            losses = len(grp[grp["win"] == 0])
            wr = wins / n * 100.0
            loss_rate = losses / n * 100.0
            tot_pnl = grp["pnl"].sum()
            gw = grp[grp["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
            gl = abs(grp[grp["win"] == 0]["pnl"].sum()) if losses > 0 else 1e-5
            pf = gw / gl if gl > 0 else 99.0
            pnl_s = f"${tot_pnl:+,.2f}"

            tag = ""
            if loss_rate >= 18.0: tag = "🚨 HIGH RISK"
            elif wr >= 92.0: tag = "🏆 ELITE"

            print(f"{c_name:<46} | {n:<6d} | {wr:<7.1f}% | {pnl_s:<14} | {pf:<5.2f} | {loss_rate:5.1f}% {tag}")
        print("="*115)

    report(df_trades[df_trades["is_oos"] == 1], "OUT-OF-SAMPLE (30% Unseen) | EUR/JPY M3 SLOPE EVALUATION")
    report(df_trades, "FULL 16-MONTH DATASET | EUR/JPY M3 SLOPE EVALUATION")

if __name__ == "__main__":
    run_m3_slope_study()
