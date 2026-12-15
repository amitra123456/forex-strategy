"""
Research Study: Intra-Candle Trend of Model 1 (M1) and Model 3 (M3) across +5, +10, +15 min M5 Candles.
Distinguishes Winners from Losers after 15-minute confirmation entry on EUR/JPY.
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

def run_intra_candle_trend_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🔬 INTRA-CANDLE M1 & M3 TREND STUDY (+5m, +10m, +15m) TO SEPARATE WINNERS FROM LOSERS")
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

    # Fast mappings
    m15_times = m15["time"].values
    m5_times = m5["time"].values
    m15_to_m5_idx = np.searchsorted(m5_times, m15_times)

    print("Precomputing Model 1 and Model 3 signals on M15 bars...")
    m1_probs_m15 = compute_ml_probabilities(m15, symbol, timeframe="M15")
    m3_long_m15 = compute_model3_probabilities(m15, symbol, direction=1, timeframe="M15")
    m3_short_m15 = compute_model3_probabilities(m15, symbol, direction=-1, timeframe="M15")

    print("Precomputing continuous Model 1 and Model 3 signals on M5 bars (100k bars)...")
    m1_probs_m5 = compute_ml_probabilities(m5, symbol, timeframe="M5")
    m3_long_m5 = compute_model3_probabilities(m5, symbol, direction=1, timeframe="M15")
    m3_short_m5 = compute_model3_probabilities(m5, symbol, direction=-1, timeframe="M15")

    times_ny = pd.to_datetime(m15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    # Strategy Parameters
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

    m15_high = m15["high"].values
    m15_low = m15["low"].values
    m15_atr14 = compute_atr(m15, pip_mult, 14).values

    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    # Collect and simulate all trades that enter at +15m confirmation
    print("\nSimulating trades with 15-minute confirmation delay across full history...")

    trades_telemetry = []
    in_pos = False
    pos_dir = 0
    pos_entry_price = 0.0
    pos_entry_m5_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    cur_telemetry = None
    pending_signal = None

    # Step through M5 timeline
    for m5_i in range(100, n_m5 - 1):
        if in_pos:
            bars_held = m5_i - pos_entry_m5_idx
            hp = m5_high[m5_i]; lp = m5_low[m5_i]; cp = m5_close[m5_i]
            exit_price = None
            exit_reason = ""

            cur_m15_idx = np.searchsorted(m15_times, m5_times[m5_i], side="right") - 1
            cur_m15_idx = max(0, min(cur_m15_idx, n_m15 - 1))

            if pos_dir == 1:
                if lp <= pos_sl: exit_price = pos_sl; exit_reason = "SL"
                elif hp >= pos_tp: exit_price = pos_tp; exit_reason = "TP"
                elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                    cur_gain = (cp - pos_entry_price) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs_m15[cur_m15_idx] < 0.50):
                        exit_price = cp; exit_reason = "Midpoint"
                elif bars_held >= max_hold_m5: exit_price = cp; exit_reason = "MaxHold"
            else:
                if hp >= pos_sl: exit_price = pos_sl; exit_reason = "SL"
                elif lp <= pos_tp: exit_price = pos_tp; exit_reason = "TP"
                elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                    cur_gain = (pos_entry_price - cp) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs_m15[cur_m15_idx] > 0.50):
                        exit_price = cp; exit_reason = "Midpoint"
                elif bars_held >= max_hold_m5: exit_price = cp; exit_reason = "MaxHold"

            if exit_price is not None:
                raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                net_pips = raw_pips - spread_pips
                cur_telemetry["net_pips"] = net_pips
                cur_telemetry["pnl"] = net_pips * dollar_per_pip
                cur_telemetry["win"] = 1 if net_pips > 0 else 0
                cur_telemetry["exit_reason"] = exit_reason
                cur_telemetry["bars_held"] = bars_held
                trades_telemetry.append(cur_telemetry)
                in_pos = False
                pos_dir = 0
                cur_telemetry = None
            continue

        # Check pending 15-minute signal
        if pending_signal is not None:
            trigger_m5, s_data = pending_signal
            elapsed = m5_i - trigger_m5

            if elapsed == 3: # Exactly 3 M5 candles = 15 minutes!
                # Price confirmation check
                execute = True
                if s_data["dir"] == 1:
                    if min(m5_low[trigger_m5 : m5_i]) < s_data["l"]: execute = False
                else:
                    if max(m5_high[trigger_m5 : m5_i]) > s_data["h"]: execute = False

                if execute:
                    # Capture the 3-candle intra-bar evolution of M1 and M3
                    # Trigger bar: trigger_m5 (T0)
                    # Bar 1 (+5m): trigger_m5 + 1
                    # Bar 2 (+10m): trigger_m5 + 2
                    # Bar 3 (+15m): trigger_m5 + 3 (m5_i)
                    m1_0 = m1_probs_m5[trigger_m5]
                    m1_5 = m1_probs_m5[trigger_m5 + 1]
                    m1_10 = m1_probs_m5[trigger_m5 + 2]
                    m1_15 = m1_probs_m5[m5_i]

                    # Direction-adjusted conviction (0.0 to 1.0)
                    # For BUY: conviction = prob
                    # For SELL: conviction = 1 - prob
                    conv1_0 = m1_0 if s_data["dir"] == 1 else (1.0 - m1_0)
                    conv1_5 = m1_5 if s_data["dir"] == 1 else (1.0 - m1_5)
                    conv1_10 = m1_10 if s_data["dir"] == 1 else (1.0 - m1_10)
                    conv1_15 = m1_15 if s_data["dir"] == 1 else (1.0 - m1_15)

                    # Model 3 values
                    m3_arr = m3_long_m5 if s_data["dir"] == 1 else m3_short_m5
                    m3_0 = m3_arr[trigger_m5]
                    m3_5 = m3_arr[trigger_m5 + 1]
                    m3_10 = m3_arr[trigger_m5 + 2]
                    m3_15 = m3_arr[m5_i]

                    # Slopes / Trajectories
                    delta_m1_total = conv1_15 - conv1_0
                    delta_m1_step1 = conv1_5 - conv1_0
                    delta_m1_step2 = conv1_10 - conv1_5
                    delta_m1_step3 = conv1_15 - conv1_10

                    delta_m3_total = m3_15 - m3_0
                    delta_m3_step3 = m3_15 - m3_10

                    # Trend classification:
                    # Rising: conv1_15 > conv1_0 and conv1_15 >= conv1_10
                    # Falling: conv1_15 < conv1_0
                    is_m1_rising = (conv1_15 > conv1_0)
                    is_m1_decaying = (conv1_15 < conv1_0)
                    is_m1_collapsed = (conv1_15 < 0.50) # Conviction flipped below neutral!

                    is_m3_rising = (m3_15 > m3_0)
                    is_m3_decaying = (m3_15 < m3_0)

                    in_pos = True
                    pos_dir = s_data["dir"]
                    pos_entry_m5_idx = m5_i
                    pos_entry_price = m5_open[m5_i]
                    c_atr = max(s_data["atr"], 5.0)
                    pos_tp_pips = c_atr * tp_mult
                    sl_d = (c_atr * sl_mult) / pip_mult
                    tp_d = pos_tp_pips / pip_mult
                    pos_sl = pos_entry_price - sl_d if pos_dir == 1 else pos_entry_price + sl_d
                    pos_tp = pos_entry_price + tp_d if pos_dir == 1 else pos_entry_price - tp_d

                    cur_telemetry = {
                        "m5_entry_idx": m5_i,
                        "time": str(m5["time"].iloc[m5_i]),
                        "dir": "BUY" if pos_dir == 1 else "SELL",
                        "is_oos": 1 if s_data["m15_idx"] >= n_train_m15 else 0,
                        # M1 trajectory
                        "conv1_0": conv1_0,
                        "conv1_5": conv1_5,
                        "conv1_10": conv1_10,
                        "conv1_15": conv1_15,
                        "delta_m1_total": delta_m1_total,
                        "delta_m1_step3": delta_m1_step3,
                        "is_m1_rising": is_m1_rising,
                        "is_m1_decaying": is_m1_decaying,
                        "is_m1_collapsed": is_m1_collapsed,
                        # M3 trajectory
                        "m3_0": m3_0,
                        "m3_5": m3_5,
                        "m3_10": m3_10,
                        "m3_15": m3_15,
                        "delta_m3_total": delta_m3_total,
                        "is_m3_rising": is_m3_rising,
                        "is_m3_decaying": is_m3_decaying,
                    }
                pending_signal = None
            elif elapsed > 3:
                pending_signal = None

        # Check for new M15 signal opening at this M5 bar
        if not in_pos and pending_signal is None:
            # Check if this M5 bar corresponds to an M15 bar open
            m15_i = np.searchsorted(m15_times, m5_times[m5_i])
            if m15_i < n_m15 and m15_to_m5_idx[m15_i] == m5_i and m15_i > 0:
                sig_bar = m15_i - 1
                hour = hours_ny[sig_bar]
                if is_in_session(hour, session_label):
                    sig = 0
                    if m1_probs_m15[sig_bar] >= long_thresh and (not use_m3 or m3_long_m15[sig_bar] >= m3_threshold): sig = 1
                    elif m1_probs_m15[sig_bar] <= short_thresh and (not use_m3 or m3_short_m15[sig_bar] >= m3_threshold): sig = -1

                    if sig != 0:
                        pending_signal = (m5_i, {
                            "m15_idx": sig_bar,
                            "dir": sig,
                            "h": m15_high[sig_bar],
                            "l": m15_low[sig_bar],
                            "atr": m15_atr14[sig_bar]
                        })

    df_t = pd.DataFrame(trades_telemetry)
    print(f"Captured {len(df_t):,} total 15m confirmed trades ({len(df_t[df_t['is_oos']==0]):,} Train, {len(df_t[df_t['is_oos']==1]):,} OOS)")

    for scope_name, df_scope in [("OUT-OF-SAMPLE (30% Unseen | ~5 Months)", df_t[df_t["is_oos"] == 1]),
                                 ("FULL 16-MONTH DATASET (100,000 M5 Bars)", df_t)]:
        winners = df_scope[df_scope["win"] == 1]
        losers = df_scope[df_scope["win"] == 0]

        print("\n" + "="*115)
        print(f"📊 {scope_name}: WINNERS vs LOSERS INTRA-CANDLE TRAJECTORY COMPARISON")
        print("="*115)

        print(f"Total Trades: {len(df_scope):,} | Winners: {len(winners):,} ({len(winners)/len(df_scope)*100:.1f}%) | Losers: {len(losers):,} ({len(losers)/len(df_scope)*100:.1f}%)")
        print("-" * 115)

        print(f"{'Metric / Feature Analyzed':<40} | {'WINNERS (Mean / Med)':<25} | {'LOSERS (Mean / Med)':<25} | {'Edge / Divergence'}")
        print("-" * 115)

        # 1. Model 1 Conviction Progression
        for col, desc in [("conv1_0", "M1 Conviction at Trigger (T0)"),
                          ("conv1_5", "M1 Conviction at +5 min (Bar 1)"),
                          ("conv1_10", "M1 Conviction at +10 min (Bar 2)"),
                          ("conv1_15", "M1 Conviction at +15 min (Entry)"),
                          ("delta_m1_total", "Net M1 Change (T+15m minus T0)"),
                          ("delta_m1_step3", "Final 5m Push (T+15m minus T+10m)")]:
            w_mean, w_med = winners[col].mean(), winners[col].median()
            l_mean, l_med = losers[col].mean(), losers[col].median()
            diff = w_mean - l_mean
            diff_str = f"{diff:+.3f} ({'+' if diff>0 else ''}{diff*100:.1f}%)"
            print(f"{desc:<40} | {w_mean:.3f} / {w_med:.3f}{' '*12} | {l_mean:.3f} / {l_med:.3f}{' '*12} | {diff_str}")

        print("-" * 115)

        # 2. Model 3 Conviction Progression
        for col, desc in [("m3_0", "M3 Score at Trigger (T0)"),
                          ("m3_5", "M3 Score at +5 min (Bar 1)"),
                          ("m3_10", "M3 Score at +10 min (Bar 2)"),
                          ("m3_15", "M3 Score at +15 min (Entry)"),
                          ("delta_m3_total", "Net M3 Change (T+15m minus T0)")]:
            w_mean, w_med = winners[col].mean(), winners[col].median()
            l_mean, l_med = losers[col].mean(), losers[col].median()
            diff = w_mean - l_mean
            diff_str = f"{diff:+.3f} ({'+' if diff>0 else ''}{diff*100:.1f}%)"
            print(f"{desc:<40} | {w_mean:.3f} / {w_med:.3f}{' '*12} | {l_mean:.3f} / {l_med:.3f}{' '*12} | {diff_str}")

        print("-" * 115)

        # 3. Categorical Trend Behavior
        print("\n📈 BEHAVIORAL PATTERNS (% OF TRADES EXHIBITING PATTERN):")
        for col, desc in [("is_m1_rising", "M1 Conviction Increased During Delay (+15m > T0)"),
                          ("is_m1_decaying", "M1 Conviction Dropped During Delay (+15m < T0)"),
                          ("is_m1_collapsed", "M1 Flipped Against Trade (Conviction < 50%)"),
                          ("is_m3_rising", "M3 Score Increased During Delay (+15m > T0)"),
                          ("is_m3_decaying", "M3 Score Dropped During Delay (+15m < T0)")]:
            w_pct = (winners[col].sum() / len(winners)) * 100.0
            l_pct = (losers[col].sum() / len(losers)) * 100.0
            print(f"  • {desc:<55}: Winners={w_pct:5.1f}% | Losers={l_pct:5.1f}% | Spread={w_pct-l_pct:+5.1f}%")

        # 4. What if we apply the optimal filter rule?
        print("\n🎯 IMPACT OF FILTERING BY M1/M3 INTRA-CANDLE TREND:")
        # Rule 1: M1 Conviction must NOT decay (conv1_15 >= conv1_0 - 0.05)
        # Rule 2: M1 Conviction must stay above 0.50
        # Rule 3: Rising M1 or M3
        rules = [
            ("Baseline (All 15m Confirmed)", lambda d: np.ones(len(d), dtype=bool)),
            ("Rule A: Reject if M1 Collapsed (< 50% Conviction)", lambda d: d["conv1_15"] >= 0.50),
            ("Rule B: Reject if M1 Dropped by > 5% (Decay Filter)", lambda d: d["delta_m1_total"] >= -0.05),
            ("Rule C: Require M1 Non-Decaying (conv1_15 >= conv1_0)", lambda d: d["conv1_15"] >= d["conv1_0"]),
            ("Rule D: Require Both M1 and M3 Sustained (conv1_15>=0.50 & m3_15>=0.75)", lambda d: (d["conv1_15"] >= 0.50) & (d["m3_15"] >= 0.75)),
            ("🏆 Rule E: Golden Momentum (M1 >= 52% & delta_m1 >= -0.03)", lambda d: (d["conv1_15"] >= 0.52) & (d["delta_m1_total"] >= -0.03)),
        ]

        print(f"{'Intra-Candle Filter Rule':<45} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'PF':<5} | {'Losers Avoided'}")
        print("-" * 100)
        base_losses = len(losers)
        for r_name, r_fn in rules:
            mask = r_fn(df_scope)
            sub = df_scope[mask]
            sub_w = sub[sub["win"] == 1]
            sub_l = sub[sub["win"] == 0]
            wr = len(sub_w) / max(1, len(sub)) * 100.0
            pnl = sub["pnl"].sum()
            gw = sub_w["pnl"].sum() if len(sub_w) > 0 else 0.0
            gl = abs(sub_l["pnl"].sum()) if len(sub_l) > 0 else 1e-5
            pf = gw / gl if gl > 0 else 99.0
            losers_cut = base_losses - len(sub_l)
            print(f"{r_name:<45} | {len(sub):<6d} | {wr:<7.1f}% | ${pnl:<+13,.2f} | {pf:<5.2f} | {losers_cut}")
        print("-" * 100)

if __name__ == "__main__":
    run_intra_candle_trend_study()
