"""
H1 Market Trend Determination Study for Trade Entry Confirmation (Rule-Based Outside Model).
Tests various H1 trend filters (EMA 20/50, SuperTrend, EMA 200, Triple Stack) as an execution gate
on top of EUR/JPY M15 production signals.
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

def run_h1_study():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*95)
    print("📈 EUR/JPY H1 TREND CONFIRMATION STUDY: MULTI-TIMEFRAME MACRO BIAS GATES")
    print("="*95)

    df15 = pd.read_parquet("data/historical/EURJPY_M15.parquet")
    df_h1 = pd.read_parquet("data/historical/EURJPY_H1.parquet")

    df15["time"] = pd.to_datetime(df15["time"], utc=True)
    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)

    df15.sort_values("time", inplace=True)
    df_h1.sort_values("time", inplace=True)
    df15.reset_index(drop=True, inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    # Compute H1 Trend Indicators
    # 1. EMAs
    df_h1["ema20"] = df_h1["close"].ewm(span=20, adjust=False).mean()
    df_h1["ema50"] = df_h1["close"].ewm(span=50, adjust=False).mean()
    df_h1["ema200"] = df_h1["close"].ewm(span=200, adjust=False).mean()

    # 2. SuperTrend on H1 (10, 2.5)
    h1_atr = compute_atr(df_h1, pip_mult, 10).values / pip_mult
    h1_high = df_h1["high"].values
    h1_low = df_h1["low"].values
    h1_close = df_h1["close"].values
    n_h1 = len(df_h1)

    upper_band = np.zeros(n_h1)
    lower_band = np.zeros(n_h1)
    st = np.ones(n_h1)

    for i in range(1, n_h1):
        hl2 = (h1_high[i] + h1_low[i]) / 2.0
        up = hl2 + 2.5 * h1_atr[i]
        dn = hl2 - 2.5 * h1_atr[i]

        # Ratchet bands
        if dn > lower_band[i-1] or h1_close[i-1] < lower_band[i-1]:
            lower_band[i] = dn
        else:
            lower_band[i] = lower_band[i-1]

        if up < upper_band[i-1] or h1_close[i-1] > upper_band[i-1]:
            upper_band[i] = up
        else:
            upper_band[i] = upper_band[i-1]

        prev_st = st[i-1]
        if prev_st == 1:
            st[i] = -1 if h1_close[i] < lower_band[i] else 1
        else:
            st[i] = 1 if h1_close[i] > upper_band[i] else -1

    df_h1["supertrend"] = st

    # Align H1 to M15 using searchsorted (no lookahead: latest completed H1 candle)
    # An H1 candle at time T completes at T + 1 hour.
    h1_close_times = (df_h1["time"] + pd.Timedelta(hours=1)).values
    m15_times = df15["time"].values

    # For any M15 bar at time T, latest completed H1 bar is searchsorted(h1_close_times, T, side='right') - 1
    m15_to_h1_idx = np.searchsorted(h1_close_times, m15_times, side="right") - 1
    m15_to_h1_idx = np.clip(m15_to_h1_idx, 0, n_h1 - 1)

    # Pre-extract H1 values mapped to M15 bars
    h1_ema20 = df_h1["ema20"].values[m15_to_h1_idx]
    h1_ema50 = df_h1["ema50"].values[m15_to_h1_idx]
    h1_ema200 = df_h1["ema200"].values[m15_to_h1_idx]
    h1_close_mapped = df_h1["close"].values[m15_to_h1_idx]
    h1_st = df_h1["supertrend"].values[m15_to_h1_idx]

    # Precalculate M15 signals
    print("Precomputing Model 1 and Model 3 signals on M15 bars across full 100k history...")
    m1_probs = compute_ml_probabilities(df15, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(df15, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(df15, symbol, direction=-1, timeframe="M15")

    times_ny = pd.to_datetime(df15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    n_total = len(df15)
    n_train = int(n_total * 0.70)

    # Strategy Parameters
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

    high = df15["high"].values
    low = df15["low"].values
    close = df15["close"].values
    open_p = df15["open"].values
    atr14 = compute_atr(df15, pip_mult, 14).values

    mid_start = max(2, (max_hold_bars // 2) - 2)
    mid_end = min(max_hold_bars - 2, (max_hold_bars // 2) + 2)

    def simulate(h1_filter_mode: str, start_idx: int, end_idx: int):
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry_price = 0.0
        pos_entry_idx = 0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_tp_pips = 0.0
        filtered_by_h1 = 0

        for i in range(start_idx, end_idx - 1):
            if in_pos:
                bars_held = i - pos_entry_idx
                h_p = high[i]
                l_p = low[i]
                c_p = close[i]
                exit_price = None

                if pos_dir == 1:
                    if l_p <= pos_sl:
                        exit_price = pos_sl
                    elif h_p >= pos_tp:
                        exit_price = pos_tp
                    elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                        cur_gain = (c_p - pos_entry_price) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] < 0.50):
                            exit_price = c_p
                    elif bars_held >= max_hold_bars:
                        exit_price = c_p
                else:
                    if h_p >= pos_sl:
                        exit_price = pos_sl
                    elif l_p <= pos_tp:
                        exit_price = pos_tp
                    elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                        cur_gain = (pos_entry_price - c_p) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] > 0.50):
                            exit_price = c_p
                    elif bars_held >= max_hold_bars:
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

            # Check new signal
            hour = hours_ny[i]
            if not is_in_session(hour, session_label):
                continue

            sig = 0
            if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold):
                sig = 1
            elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold):
                sig = -1

            if sig != 0:
                # Apply H1 Trend Gate
                allow_trade = True
                if h1_filter_mode == "none":
                    allow_trade = True
                elif h1_filter_mode == "ema20_50":
                    # EMA 20 > EMA 50 for Long, EMA 20 < EMA 50 for Short
                    if sig == 1 and h1_ema20[i] <= h1_ema50[i]:
                        allow_trade = False
                    elif sig == -1 and h1_ema20[i] >= h1_ema50[i]:
                        allow_trade = False
                elif h1_filter_mode == "supertrend":
                    # SuperTrend = 1 for Long, -1 for Short
                    if sig == 1 and h1_st[i] != 1:
                        allow_trade = False
                    elif sig == -1 and h1_st[i] != -1:
                        allow_trade = False
                elif h1_filter_mode == "ema200":
                    # Close > EMA 200 for Long, Close < EMA 200 for Short
                    if sig == 1 and h1_close_mapped[i] <= h1_ema200[i]:
                        allow_trade = False
                    elif sig == -1 and h1_close_mapped[i] >= h1_ema200[i]:
                        allow_trade = False
                elif h1_filter_mode == "triple_ema":
                    # Stack: Close > EMA20 > EMA50 for Long
                    if sig == 1 and not (h1_close_mapped[i] > h1_ema20[i] > h1_ema50[i]):
                        allow_trade = False
                    elif sig == -1 and not (h1_close_mapped[i] < h1_ema20[i] < h1_ema50[i]):
                        allow_trade = False
                elif h1_filter_mode == "ema20_50_plus_price":
                    # EMA20 > EMA50 and Close > EMA20 for Long
                    if sig == 1 and not (h1_ema20[i] > h1_ema50[i] and h1_close_mapped[i] > h1_ema20[i]):
                        allow_trade = False
                    elif sig == -1 and not (h1_ema20[i] < h1_ema50[i] and h1_close_mapped[i] < h1_ema20[i]):
                        allow_trade = False

                if allow_trade:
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
                    filtered_by_h1 += 1

        t_df = pd.DataFrame(trades)
        if len(t_df) == 0:
            return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "max_dd": 0.0, "sharpe": 0.0, "filtered": 0}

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
        sharpe = (ret.mean() / (ret.std() + 1e-8)) * np.sqrt(252 * (n_t / max(1, (end_idx - start_idx) / (24*4)))) if len(ret) > 1 else 0.0

        return {
            "trades": n_t,
            "wr": wr,
            "pnl": tot_pnl,
            "pips": tot_pips,
            "pf": pf,
            "max_dd": max_dd,
            "sharpe": sharpe,
            "filtered": filtered_by_h1
        }

    test_filters = [
        ("None (M15 Baseline / Unfiltered)", "none"),
        ("H1 Filter A: EMA 20 vs EMA 50 Cross", "ema20_50"),
        ("H1 Filter B: SuperTrend (10, 2.5)", "supertrend"),
        ("H1 Filter C: Anchor EMA 200 Regime", "ema200"),
        ("H1 Filter D: EMA 20/50 + Close Aligned", "ema20_50_plus_price"),
        ("H1 Filter E: Triple EMA Stack (20>50>200)", "triple_ema")
    ]

    all_res = []
    print("\nSimulating H1 Filters across In-Sample (70%) and Out-of-Sample (30%)...")
    for name, mode in test_filters:
        t_is = simulate(mode, 50, n_train)
        t_oos = simulate(mode, n_train, n_total)
        t_full = simulate(mode, 50, n_total)
        all_res.append({
            "name": name,
            "is": t_is,
            "oos": t_oos,
            "full": t_full
        })
        print(f"  [DONE] {name}")

    def print_section(title, key):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'H1 Market Trend Filter':<40} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Sharpe':<6} | {'Signals Filtered'}")
        print("-" * 115)
        for r in all_res:
            m = r[key]
            pnl_s = f"${m['pnl']:+,.2f}"
            print(f"{r['name']:<40} | {m['trades']:<6d} | {m['wr']:<7.1f}% | {pnl_s:<14} | {m['pips']:<+9.1f} | {m['pf']:<5.2f} | {m['max_dd']:<6.2f}% | {m['sharpe']:<6.2f} | {m['filtered']}")
        print("="*115)

    print_section("OUT-OF-SAMPLE RESULTS (30% Blind Unseen: 30,133 M15 Bars | ~16 Months)", "oos")
    print_section("IN-SAMPLE RESULTS (70% Training: 70,310 M15 Bars | ~2.8 Years)", "is")
    print_section("FULL 4-YEAR COMBINED HISTORY (100,443 M15 Bars)", "full")

if __name__ == "__main__":
    run_h1_study()
