"""
Research Study: Pre-Signal Lookback Trajectory of Model 1 (M1) and Model 3 (M3)
Analyzes M5 candles leading up to the signal candle (-20m, -15m, -10m, -5m, T0).
Identifies pre-signal patterns that distinguish Winners from Losers on Immediate Entry (0 min).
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

def run_pre_signal_lookback_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🔬 PRE-SIGNAL LOOKBACK STUDY (-20m, -15m, -10m, -5m -> T0): AVOIDING LOSERS AT SIGNAL CANDLE")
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
    m15_atr14 = compute_atr(m15, pip_mult, 14).values

    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    # Collect and simulate all trades that enter IMMEDIATELY at T0 (Signal Candle Close)
    print("\nSimulating Baseline Immediate Entry (0 min) to capture pre-signal telemetry...")

    trades_telemetry = []
    in_pos = False
    pos_dir = 0
    pos_entry_price = 0.0
    pos_entry_m5_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    cur_telemetry = None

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

        # Check for new M15 signal closing at this M5 bar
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
                        # Capture PRE-SIGNAL lookback telemetry on M5
                        # T0 is the M5 bar that just completed (index m5_i - 1)
                        # -5m is index m5_i - 2
                        # -10m is index m5_i - 3
                        # -15m is index m5_i - 4
                        # -20m is index m5_i - 5
                        t0_idx = m5_i - 1
                        m5_minus_5 = m5_i - 2
                        m5_minus_10 = m5_i - 3
                        m5_minus_15 = m5_i - 4
                        m5_minus_20 = m5_i - 5

                        # Direction-adjusted M1 conviction
                        conv = lambda idx: m1_probs_m5[idx] if sig == 1 else (1.0 - m1_probs_m5[idx])
                        conv_0 = conv(t0_idx)
                        conv_m5 = conv(m5_minus_5)
                        conv_m10 = conv(m5_minus_10)
                        conv_m15 = conv(m5_minus_15)
                        conv_m20 = conv(m5_minus_20)

                        # M3 scores
                        m3_arr = m3_long_m5 if sig == 1 else m3_short_m5
                        m3_0 = m3_arr[t0_idx]
                        m3_m5 = m3_arr[m5_minus_5]
                        m3_m10 = m3_arr[m5_minus_10]
                        m3_m15 = m3_arr[m5_minus_15]
                        m3_m20 = m3_arr[m5_minus_20]

                        # Trajectory metrics
                        delta_build_15m = conv_0 - conv_m15   # Net conviction gained during the signal candle
                        delta_final_5m = conv_0 - conv_m5     # Conviction change in final 5 min
                        delta_mid_5m = conv_m5 - conv_m10     # Conviction change in middle 5 min

                        # Patterns:
                        # 1. Steady Ramp: conv_m15 < conv_m10 <= conv_m5 <= conv_0
                        is_steady_ramp = (conv_m15 <= conv_m10) and (conv_m10 <= conv_m5) and (conv_m5 <= conv_0)
                        # 2. Sudden Spike: final 5m surged by > 0.10
                        is_sudden_spike = (delta_final_5m >= 0.10)
                        # 3. Peaked Early: peak conviction was at -5m or -10m and dropped into T0!
                        is_peaked_early = (conv_m5 > conv_0) or (conv_m10 > conv_0)
                        # 4. Pre-warmed: conviction was already > 0.55 at -15m (prior momentum)
                        is_pre_warmed = (conv_m15 >= 0.55)
                        # 5. Cold start: conviction was < 0.45 at -15m
                        is_cold_start = (conv_m15 < 0.45)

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

                        cur_telemetry = {
                            "m5_entry_idx": m5_i,
                            "time": str(m5["time"].iloc[m5_i]),
                            "dir": "BUY" if pos_dir == 1 else "SELL",
                            "is_oos": 1 if sig_bar >= n_train_m15 else 0,
                            # Pre-signal M1 trajectory
                            "conv_m20": conv_m20,
                            "conv_m15": conv_m15,
                            "conv_m10": conv_m10,
                            "conv_m5": conv_m5,
                            "conv_0": conv_0,
                            "delta_build_15m": delta_build_15m,
                            "delta_final_5m": delta_final_5m,
                            # M3 trajectory
                            "m3_m20": m3_m20,
                            "m3_m15": m3_m15,
                            "m3_m10": m3_m10,
                            "m3_m5": m3_m5,
                            "m3_0": m3_0,
                            "delta_m3_15m": m3_0 - m3_m15,
                            # Behavioral Patterns
                            "is_steady_ramp": is_steady_ramp,
                            "is_sudden_spike": is_sudden_spike,
                            "is_peaked_early": is_peaked_early,
                            "is_pre_warmed": is_pre_warmed,
                            "is_cold_start": is_cold_start,
                        }

    df_t = pd.DataFrame(trades_telemetry)
    print(f"Captured {len(df_t):,} total immediate entry baseline trades ({len(df_t[df_t['is_oos']==0]):,} Train, {len(df_t[df_t['is_oos']==1]):,} OOS)")

    for scope_name, df_scope in [("OUT-OF-SAMPLE (30% Unseen | ~5 Months)", df_t[df_t["is_oos"] == 1]),
                                 ("FULL 16-MONTH DATASET (100,000 M5 Bars)", df_t)]:
        winners = df_scope[df_scope["win"] == 1]
        losers = df_scope[df_scope["win"] == 0]

        print("\n" + "="*115)
        print(f"📊 {scope_name}: PRE-SIGNAL LOOKBACK TRAJECTORY (WINNERS vs LOSERS)")
        print("="*115)

        print(f"Total Baseline Trades: {len(df_scope):,} | Winners: {len(winners):,} ({len(winners)/len(df_scope)*100:.1f}%) | Losers: {len(losers):,} ({len(losers)/len(df_scope)*100:.1f}%)")
        print("-" * 115)

        print(f"{'Lookback Candle / Metric':<40} | {'WINNERS (Mean / Med)':<25} | {'LOSERS (Mean / Med)':<25} | {'Edge / Divergence'}")
        print("-" * 115)

        # 1. Model 1 Lookback Progression
        for col, desc in [("conv_m20", "M1 Conviction at -20 min"),
                          ("conv_m15", "M1 Conviction at -15 min (Candle Open)"),
                          ("conv_m10", "M1 Conviction at -10 min"),
                          ("conv_m5",  "M1 Conviction at -5 min"),
                          ("conv_0",   "M1 Conviction at T0 (Signal Trigger)"),
                          ("delta_build_15m", "Conviction Built in Candle (T0 minus -15m)"),
                          ("delta_final_5m",  "Final 5m Push (T0 minus -5m)")]:
            w_mean, w_med = winners[col].mean(), winners[col].median()
            l_mean, l_med = losers[col].mean(), losers[col].median()
            diff = w_mean - l_mean
            diff_str = f"{diff:+.3f} ({'+' if diff>0 else ''}{diff*100:.1f}%)"
            print(f"{desc:<40} | {w_mean:.3f} / {w_med:.3f}{' '*12} | {l_mean:.3f} / {l_med:.3f}{' '*12} | {diff_str}")

        print("-" * 115)

        # 2. Model 3 Lookback Progression
        for col, desc in [("m3_m20", "M3 Score at -20 min"),
                          ("m3_m15", "M3 Score at -15 min (Candle Open)"),
                          ("m3_m10", "M3 Score at -10 min"),
                          ("m3_m5",  "M3 Score at -5 min"),
                          ("m3_0",   "M3 Score at T0 (Signal Trigger)"),
                          ("delta_m3_15m", "M3 Built in Candle (T0 minus -15m)")]:
            w_mean, w_med = winners[col].mean(), winners[col].median()
            l_mean, l_med = losers[col].mean(), losers[col].median()
            diff = w_mean - l_mean
            diff_str = f"{diff:+.3f} ({'+' if diff>0 else ''}{diff*100:.1f}%)"
            print(f"{desc:<40} | {w_mean:.3f} / {w_med:.3f}{' '*12} | {l_mean:.3f} / {l_med:.3f}{' '*12} | {diff_str}")

        print("-" * 115)

        # 3. Behavioral Lookback Patterns
        print("\n📈 PRE-SIGNAL BEHAVIORAL PATTERNS (% OF TRADES EXHIBITING PATTERN):")
        for col, desc in [("is_steady_ramp", "Steady Conviction Ramp (-15m <= -10m <= -5m <= T0)"),
                          ("is_pre_warmed",  "Pre-Warmed Momentum (Conviction was >= 55% at -15m)"),
                          ("is_peaked_early", "Early Peak Warning (Conviction peaked at -5m/-10m)"),
                          ("is_sudden_spike", "Last-Minute Spike (> 10% jump in final 5 min)"),
                          ("is_cold_start",   "Cold Start (Conviction was < 45% at -15m)")]:
            w_pct = (winners[col].sum() / len(winners)) * 100.0
            l_pct = (losers[col].sum() / len(losers)) * 100.0
            print(f"  • {desc:<55}: Winners={w_pct:5.1f}% | Losers={l_pct:5.1f}% | Spread={w_pct-l_pct:+5.1f}%")

        # 4. What if we filter immediate entries using pre-signal telemetry?
        print("\n🎯 IMPACT OF FILTERING IMMEDIATE ENTRIES AT T0 USING PRE-SIGNAL LOOKBACK:")
        rules = [
            ("Baseline (All Immediate T0 Entries)", lambda d: np.ones(len(d), dtype=bool)),
            ("Rule 1: Reject Early Peak (conv_0 must be the high of the candle)", lambda d: ~d["is_peaked_early"]),
            ("Rule 2: Require Pre-Warmed Momentum (conv_m15 >= 0.50)", lambda d: d["conv_m15"] >= 0.50),
            ("Rule 3: Reject Cold Starts (conv_m15 >= 0.45)", lambda d: ~d["is_cold_start"]),
            ("Rule 4: M3 Pre-Confirmation (m3_m5 >= 0.77 & m3_0 >= 0.77)", lambda d: (d["m3_m5"] >= 0.77) & (d["m3_0"] >= 0.77)),
            ("🏆 Rule 5: Synergy (No Early Peak + No Cold Start + M3 Aligned)", lambda d: (~d["is_peaked_early"]) & (~d["is_cold_start"]) & (d["m3_0"] >= 0.77)),
        ]

        print(f"{'Pre-Signal Filter Rule':<48} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'PF':<5} | {'Losers Avoided'}")
        print("-" * 105)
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
            print(f"{r_name:<48} | {len(sub):<6d} | {wr:<7.1f}% | ${pnl:<+13,.2f} | {pf:<5.2f} | {losers_cut}")
        print("-" * 105)

if __name__ == "__main__":
    run_pre_signal_lookback_study()
