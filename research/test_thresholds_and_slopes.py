"""
Research Study: Testing M1 Thresholds (0.60/0.40 vs. 0.55/0.45) & Slope Behavior for Longs and Shorts on EUR/JPY.
Evaluates:
- Threshold Set 1: Long >= 0.60 | Short <= 0.40
- Threshold Set 2: Long >= 0.55 | Short <= 0.45
Analyzes slope behavior separately for BUY (Longs) and SELL (Shorts) across IS and OOS.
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

def run_threshold_slope_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*115)
    print("🔬 M1 THRESHOLD & SLOPE BEHAVIOR STUDY: 0.60/0.40 vs. 0.55/0.45 (LONGS & SHORTS)")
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

    print("Precomputing Model 1 and Model 3 signals...")
    m1_probs_m15 = compute_ml_probabilities(m15, symbol, timeframe="M15")
    m3_long_m15 = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
    m3_short_m15 = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")

    m1_probs_m5 = compute_ml_probabilities(m5, symbol, timeframe="M5")

    times_ny = pd.to_datetime(m15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    # Base Strategy Parameters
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

    m5_open = m5["open"].values
    m5_high = m5["high"].values
    m5_low = m5["low"].values
    m5_close = m5["close"].values
    m15_atr14 = compute_atr(m15, pip_mult, 14).values

    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    def simulate_thresholds(l_thresh: float, s_thresh: float):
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
                        if m1_probs_m15[sig_bar] >= l_thresh and (not use_m3 or m3_long_m15[sig_bar] >= m3_threshold):
                            sig = 1
                        elif m1_probs_m15[sig_bar] <= s_thresh and (not use_m3 or m3_short_m15[sig_bar] >= m3_threshold):
                            sig = -1

                        if sig != 0:
                            t0_idx = m5_i - 1
                            m5_minus_5 = m5_i - 2

                            # Raw M1 values
                            raw_m1_0 = m1_probs_m5[t0_idx]
                            raw_m1_m5 = m1_probs_m5[m5_minus_5]

                            # Directional Conviction (0.0 to 1.0)
                            # For BUY: conviction = raw_m1
                            # For SELL: conviction = 1.0 - raw_m1
                            conv_0 = raw_m1_0 if sig == 1 else (1.0 - raw_m1_0)
                            conv_m5 = raw_m1_m5 if sig == 1 else (1.0 - raw_m1_m5)
                            directional_slope = conv_0 - conv_m5

                            # Raw slope (positive means m1 is rising, negative means falling)
                            raw_slope = raw_m1_0 - raw_m1_m5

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
                                "raw_m1_0": raw_m1_0,
                                "raw_m1_m5": raw_m1_m5,
                                "conv_0": conv_0,
                                "conv_m5": conv_m5,
                                "raw_slope": raw_slope,
                                "directional_slope": directional_slope,
                                "is_favorable_slope": directional_slope >= 0.0,
                                "is_oos": 1 if sig_bar >= n_train_m15 else 0
                            }

        return pd.DataFrame(trades)

    sets = [
        ("SET 1: Standard [Long >= 0.60 | Short <= 0.40]", 0.60, 0.40),
        ("SET 2: Wide / Loose [Long >= 0.55 | Short <= 0.45]", 0.55, 0.45),
    ]

    for set_label, l_th, s_th in sets:
        print("\n" + "#"*115)
        print(f"📌 {set_label}")
        print("#"*115)

        df_trades = simulate_thresholds(l_th, s_th)
        print(f"Total Trades: {len(df_trades):,} ({len(df_trades[df_trades['is_oos']==0]):,} Train, {len(df_trades[df_trades['is_oos']==1]):,} OOS)")

        def print_partition_analysis(df_scope, title):
            print("\n" + "="*115)
            print(f"📊 {title}")
            print("="*115)
            print(f"{'Partition / Direction & Slope':<42} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Loss Rate'}")
            print("-" * 115)

            # Subsets to analyze
            groups = [
                ("ALL TRADES (Combined)", df_scope),
                ("  ├── Accelerating (Slope >= 0)", df_scope[df_scope["is_favorable_slope"] == True]),
                ("  └── Decelerating / Fading (Slope < 0)", df_scope[df_scope["is_favorable_slope"] == False]),
                ("-" * 42, None),
                ("LONGS ONLY (BUY)", df_scope[df_scope["dir"] == "BUY"]),
                ("  ├── Long: Rising M1 (Slope >= 0)", df_scope[(df_scope["dir"] == "BUY") & (df_scope["is_favorable_slope"] == True)]),
                ("  └── Long: Falling M1 (Slope < 0)", df_scope[(df_scope["dir"] == "BUY") & (df_scope["is_favorable_slope"] == False)]),
                ("-" * 42, None),
                ("SHORTS ONLY (SELL)", df_scope[df_scope["dir"] == "SELL"]),
                ("  ├── Short: Favorable (Bearish Slope >= 0)", df_scope[(df_scope["dir"] == "SELL") & (df_scope["is_favorable_slope"] == True)]),
                ("  └── Short: Fading (Bearish Slope < 0)", df_scope[(df_scope["dir"] == "SELL") & (df_scope["is_favorable_slope"] == False)]),
            ]

            for label, sub in groups:
                if sub is None:
                    print("-" * 115)
                    continue
                if len(sub) == 0:
                    print(f"{label:<42} | 0      | 0.0    % | $+0.00         | +0.0      | 0.00  | 0.0%")
                    continue
                n = len(sub)
                wins = len(sub[sub["win"] == 1])
                losses = len(sub[sub["win"] == 0])
                wr = wins / n * 100.0
                loss_rate = losses / n * 100.0
                tot_pnl = sub["pnl"].sum()
                tot_pips = sub["net_pips"].sum()
                gw = sub[sub["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
                gl = abs(sub[sub["win"] == 0]["pnl"].sum()) if losses > 0 else 1e-5
                pf = gw / gl if gl > 0 else 99.0
                pnl_s = f"${tot_pnl:+,.2f}"

                tag = ""
                if loss_rate >= 18.0: tag = "🚨 HIGH RISK"
                elif wr >= 90.0: tag = "🏆 ELITE"

                print(f"{label:<42} | {n:<6d} | {wr:<7.1f}% | {pnl_s:<14} | {tot_pips:<+9.1f} | {pf:<5.2f} | {loss_rate:5.1f}% {tag}")
            print("="*115)

        print_partition_analysis(df_trades[df_trades["is_oos"] == 1], f"OUT-OF-SAMPLE (30% Unseen) | {set_label}")
        print_partition_analysis(df_trades, f"FULL 16-MONTH DATASET (100k M5 Bars) | {set_label}")

if __name__ == "__main__":
    run_threshold_slope_study()
