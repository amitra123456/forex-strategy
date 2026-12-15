"""
Research Study: True Rolling 15-Minute Candles (Interleaved Phase Sampling) Every 5 Minutes
Evaluates:
- Phase 0: Standard M15 (:00, :15, :30, :45)
- Phase 1: Shifted +5m (:05, :20, :35, :50)
- Phase 2: Shifted +10m (:10, :25, :40, :55)
Interleaved into continuous M5 timeline with:
- Continuous 2-Bar Slope for Long: M1_0 >= M1_-5m >= M1_-10m
- Continuous 2-Bar Slope for Short: M1_0 <= M1_-5m <= M1_-10m (Bearish rising)
Evaluated across Out-of-Sample (30%) and Full 16-Month Dataset (100k M5 bars).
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

def run_true_rolling_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*115)
    print("🔬 TRUE ROLLING 15-MIN CANDLES EVERY 5 MIN: CONTINUOUS 2-BAR SLOPE EVALUATION")
    print("="*115)

    df5 = pd.read_parquet("data/historical/EURJPY_M5.parquet")
    df5["time"] = pd.to_datetime(df5["time"], utc=True)
    df5.sort_values("time", inplace=True)
    df5.reset_index(drop=True, inplace=True)

    n_total = len(df5)
    n_train = int(n_total * 0.70)
    print(f"Loaded {n_total:,} M5 bars. Train/Test split at bar {n_train:,} (70/30).")

    # Construct synthetic 15m candles for each of the 3 phase shifts
    # Phase 0: bar k, k-1, k-2 where k % 3 == 2
    # Phase 1: bar k, k-1, k-2 where k % 3 == 0
    # Phase 2: bar k, k-1, k-2 where k % 3 == 1
    m1_continuous_rolling = np.zeros(n_total, dtype=float)
    m3_long_continuous = np.zeros(n_total, dtype=float)
    m3_short_continuous = np.zeros(n_total, dtype=float)

    print("Computing M1 and M3 probabilities across all 3 phase shifts...")
    for phase in range(3):
        # Build 15m aggregated candles for this phase
        # Sub-sample starts at phase, steps by 3
        indices = np.arange(phase, n_total - 2, 3)
        sub_records = []
        for start_idx in indices:
            end_idx = start_idx + 2
            t_bar = df5["time"].iloc[end_idx]
            o_bar = df5["open"].iloc[start_idx]
            h_bar = df5["high"].iloc[start_idx:end_idx+1].max()
            l_bar = df5["low"].iloc[start_idx:end_idx+1].min()
            c_bar = df5["close"].iloc[end_idx]
            v_bar = df5["volume"].iloc[start_idx:end_idx+1].sum() if "volume" in df5.columns else 100.0
            sub_records.append({
                "time": t_bar, "open": o_bar, "high": h_bar, "low": l_bar, "close": c_bar, "volume": v_bar,
                "end_idx": end_idx
            })
        sub_df = pd.DataFrame(sub_records)
        sub_m1 = compute_ml_probabilities(sub_df, symbol, timeframe="M15")
        sub_m3_l = compute_model3_probabilities(sub_df, symbol, direction=1, timeframe="M15")
        sub_m3_s = compute_model3_probabilities(sub_df, symbol, direction=-1, timeframe="M15")

        end_indices = sub_df["end_idx"].values
        m1_continuous_rolling[end_indices] = sub_m1
        m3_long_continuous[end_indices] = sub_m3_l
        m3_short_continuous[end_indices] = sub_m3_s

    # Fill any leading zeros by forward-fill
    for arr in [m1_continuous_rolling, m3_long_continuous, m3_short_continuous]:
        mask = arr == 0.0
        idx = np.where(~mask, np.arange(mask.shape[0]), 0)
        np.maximum.accumulate(idx, out=idx)
        arr[:] = arr[idx]

    m5_times = df5["time"].values
    m5_open = df5["open"].values
    m5_high = df5["high"].values
    m5_low = df5["low"].values
    m5_close = df5["close"].values
    m5_atr14 = compute_atr(df5, pip_mult, 14).values

    times_ny = pd.to_datetime(df5["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values
    minutes_ny = times_ny.dt.minute.values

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

    mid_start_m5 = 3 * max(2, (max_hold_m15 // 2) - 2)
    mid_end_m5 = 3 * min(max_hold_m15 - 2, (max_hold_m15 // 2) + 2)

    def simulate(mode: str, require_continuous_slope: bool):
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry_price = 0.0
        pos_entry_m5_idx = 0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_tp_pips = 0.0
        cur_t = None

        for i in range(100, n_total - 1):
            if in_pos:
                bars_held = i - pos_entry_m5_idx
                hp = m5_high[i]; lp = m5_low[i]; cp = m5_close[i]
                exit_price = None

                if pos_dir == 1:
                    if lp <= pos_sl: exit_price = pos_sl
                    elif hp >= pos_tp: exit_price = pos_tp
                    elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                        cur_gain = (cp - pos_entry_price) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_continuous_rolling[i] < 0.50):
                            exit_price = cp
                    elif bars_held >= max_hold_m5: exit_price = cp
                else:
                    if hp >= pos_sl: exit_price = pos_sl
                    elif lp <= pos_tp: exit_price = pos_tp
                    elif enable_midpoint and (mid_start_m5 <= bars_held <= mid_end_m5):
                        cur_gain = (pos_entry_price - cp) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_continuous_rolling[i] > 0.50):
                            exit_price = cp
                    elif bars_held >= max_hold_m5: exit_price = cp

                if exit_price is not None:
                    raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                    net_pips = raw_pips - spread_pips
                    cur_t["net_pips"] = net_pips
                    cur_t["pnl"] = net_pips * dollar_per_pip
                    cur_t["win"] = 1 if net_pips > 0 else 0
                    cur_t["bars_held"] = bars_held
                    trades.append(cur_t)
                    in_pos = False
                    pos_dir = 0
                    cur_t = None
                continue

            if not in_pos:
                if mode == "fixed":
                    if minutes_ny[i] not in (0, 15, 30, 45):
                        continue

                sig_bar = i - 1
                hour = hours_ny[sig_bar]
                if not is_in_session(hour, session_label):
                    continue

                sig = 0
                if m1_continuous_rolling[sig_bar] >= long_thresh and (not use_m3 or m3_long_continuous[sig_bar] >= m3_threshold):
                    sig = 1
                elif m1_continuous_rolling[sig_bar] <= short_thresh and (not use_m3 or m3_short_continuous[sig_bar] >= m3_threshold):
                    sig = -1

                if sig != 0:
                    t0 = sig_bar
                    t_m5 = sig_bar - 1
                    t_m10 = sig_bar - 2

                    c0 = m1_continuous_rolling[t0]
                    c_m5 = m1_continuous_rolling[t_m5]
                    c_m10 = m1_continuous_rolling[t_m10]

                    passes_slope = True
                    if require_continuous_slope:
                        if sig == 1:
                            passes_slope = (c0 >= c_m5) and (c_m5 >= c_m10)
                        else:
                            passes_slope = (c0 <= c_m5) and (c_m5 <= c_m10)

                    if not passes_slope:
                        continue

                    in_pos = True
                    pos_dir = sig
                    pos_entry_m5_idx = i
                    pos_entry_price = m5_open[i]
                    c_atr = max(m5_atr14[sig_bar] * 1.732, 5.0)  # M15 ATR equivalent
                    pos_tp_pips = c_atr * tp_mult
                    sl_d = (c_atr * sl_mult) / pip_mult
                    tp_d = pos_tp_pips / pip_mult
                    pos_sl = pos_entry_price - sl_d if pos_dir == 1 else pos_entry_price + sl_d
                    pos_tp = pos_entry_price + tp_d if pos_dir == 1 else pos_entry_price - tp_d

                    cur_t = {
                        "entry_idx": i,
                        "time": str(df5["time"].iloc[i]),
                        "minute": minutes_ny[i],
                        "dir": "BUY" if sig == 1 else "SELL",
                        "is_oos": 1 if i >= n_train else 0,
                        "c0": c0,
                        "c_m5": c_m5,
                        "c_m10": c_m10,
                        "entry_price": pos_entry_price
                    }

        return pd.DataFrame(trades)

    configs = [
        ("1. Fixed M15 Baseline (:00, :15, :30, :45)", "fixed", False),
        ("2. Fixed M15 + Continuous 2-Bar Slope", "fixed", True),
        ("3. Rolling 15m (Evaluated Every 5 Min, No Slope)", "rolling", False),
        ("4. Rolling 15m + Continuous 2-Bar Slope (Every 5 Min)", "rolling", True),
    ]

    results = {}
    for label, mode, req_slope in configs:
        print(f"Simulating: {label}...")
        df_res = simulate(mode, req_slope)
        results[label] = df_res

    def analyze_results(title, oos_only=True):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'Strategy Architecture':<52} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Net Pips':<9} | {'PF':<5} | {'Loss Rate'}")
        print("-" * 115)

        for label, df_res in results.items():
            sub = df_res[df_res["is_oos"] == 1] if oos_only else df_res
            if len(sub) == 0:
                print(f"{label:<52} | 0      | 0.0%     | $+0.00         | +0.0      | 0.00  | 0.0%")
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

            tag = ""
            if pf >= 10.0: tag = "💎 UNSTOPPABLE"
            elif pf >= 6.0: tag = "🏆 ELITE"
            elif loss_rate >= 20.0: tag = "🚨 HIGH RISK"

            print(f"{label:<52} | {n:<6d} | {wr:<7.1f}% | ${tot_pnl:+13,.2f} | {tot_pips:<+9.1f} | {pf:<5.2f} | {loss_rate:5.1f}% {tag}")

        print("\n" + "-"*115)
        print("🔍 LONGS ONLY BREAKDOWN:")
        print("-"*115)
        for label, df_res in results.items():
            sub = df_res[df_res["is_oos"] == 1] if oos_only else df_res
            longs = sub[sub["dir"] == "BUY"]
            if len(longs) == 0: continue
            n = len(longs)
            wins = len(longs[longs["win"] == 1])
            wr = wins / n * 100.0
            tot_pnl = longs["pnl"].sum()
            gw = longs[longs["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
            gl = abs(longs[longs["win"] == 0]["pnl"].sum()) if (n - wins) > 0 else 1e-5
            pf = gw / gl if gl > 0 else 99.0
            print(f"{label:<52} | {n:<6d} | {wr:<7.1f}% | ${tot_pnl:+13,.2f} | PF: {pf:5.2f} | Losses: {n-wins}")

        print("\n" + "-"*115)
        print("🔍 SHORTS ONLY BREAKDOWN:")
        print("-"*115)
        for label, df_res in results.items():
            sub = df_res[df_res["is_oos"] == 1] if oos_only else df_res
            shorts = sub[sub["dir"] == "SELL"]
            if len(shorts) == 0: continue
            n = len(shorts)
            wins = len(shorts[shorts["win"] == 1])
            wr = wins / n * 100.0
            tot_pnl = shorts["pnl"].sum()
            gw = shorts[shorts["win"] == 1]["pnl"].sum() if wins > 0 else 0.0
            gl = abs(shorts[shorts["win"] == 0]["pnl"].sum()) if (n - wins) > 0 else 1e-5
            pf = gw / gl if gl > 0 else 99.0
            print(f"{label:<52} | {n:<6d} | {wr:<7.1f}% | ${tot_pnl:+13,.2f} | PF: {pf:5.2f} | Losses: {n-wins}")

        print("="*115)

    analyze_results("OUT-OF-SAMPLE (30% Unseen | ~5 Months)", oos_only=True)
    analyze_results("FULL 16-MONTH DATASET (100k M5 Bars)", oos_only=False)

if __name__ == "__main__":
    run_true_rolling_study()
