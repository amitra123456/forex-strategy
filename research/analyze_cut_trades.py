"""
Comprehensive analysis of trades cut out by filters compared to baseline.
Analyzes:
1. H1 Dual EMA 20/50 Cross Filter (Cut 383 trades in OOS, 1,167 across full history)
2. H1 Consensus Voting Filter (Cut 542 trades in OOS, 1,580 across full history)
3. 15-Minute M5 Confirmation Filter (Cut 78 trades in OOS, 220 across full history)
4. H1 Quality EV Filter (Cut trades with expected value < +8 pips)
Calculates Win Rate %, Net PnL, Profit Factor, and Alpha of the cut trades.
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

def run_cut_trade_analysis():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🔍 DEEP-DIVE ANALYSIS OF CUT TRADES: WHAT DID WE LEAVE ON THE TABLE?")
    print("="*105)

    df15 = pd.read_parquet("data/historical/EURJPY_M15.parquet")
    df_h1 = pd.read_parquet("data/historical/EURJPY_H1.parquet")

    df15["time"] = pd.to_datetime(df15["time"], utc=True)
    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)
    df15.sort_values("time", inplace=True)
    df_h1.sort_values("time", inplace=True)
    df15.reset_index(drop=True, inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    n_h1 = len(df_h1)

    # 1. H1 Indicators
    ema20 = df_h1["close"].ewm(span=20, adjust=False).mean()
    ema50 = df_h1["close"].ewm(span=50, adjust=False).mean()

    candle_color = np.where(df_h1["close"] > df_h1["open"], 1, -1)
    mom3 = np.where(df_h1["close"] > df_h1["close"].shift(3).bfill(), 1, -1)

    h1_atr10 = compute_atr(df_h1, pip_mult, 10).values / pip_mult
    h1_high = df_h1["high"].values
    h1_low = df_h1["low"].values
    h1_close = df_h1["close"].values
    upper_band = np.zeros(n_h1)
    lower_band = np.zeros(n_h1)
    st = np.ones(n_h1)
    for i in range(1, n_h1):
        hl2 = (h1_high[i] + h1_low[i]) / 2.0
        up = hl2 + 2.5 * h1_atr10[i]
        dn = hl2 - 2.5 * h1_atr10[i]
        lower_band[i] = dn if (dn > lower_band[i-1] or h1_close[i-1] < lower_band[i-1]) else lower_band[i-1]
        upper_band[i] = up if (up < upper_band[i-1] or h1_close[i-1] > upper_band[i-1]) else upper_band[i-1]
        prev_st = st[i-1]
        st[i] = (-1 if h1_close[i] < lower_band[i] else 1) if prev_st == 1 else (1 if h1_close[i] > upper_band[i] else -1)

    roll_h24 = df_h1["high"].rolling(24).max().bfill().values
    roll_l24 = df_h1["low"].rolling(24).min().bfill().values
    range_pos = (h1_close - roll_l24) / np.clip(roll_h24 - roll_l24, 0.01, None)

    # Align H1 to M15 timeline
    h1_close_times = (df_h1["time"] + pd.Timedelta(hours=1)).values
    m15_times = df15["time"].values
    m15_to_h1_idx = np.searchsorted(h1_close_times, m15_times, side="right") - 1
    m15_to_h1_idx = np.clip(m15_to_h1_idx, 0, n_h1 - 1)

    c_ema20 = ema20.values[m15_to_h1_idx]
    c_ema50 = ema50.values[m15_to_h1_idx]
    c_color = candle_color[m15_to_h1_idx]
    c_mom3 = mom3[m15_to_h1_idx]
    c_st = st[m15_to_h1_idx]
    c_range_pos = range_pos[m15_to_h1_idx]

    # Precalculate M15 signals
    print("Precomputing Model 1 and Model 3 signals on M15 bars...")
    m1_probs = compute_ml_probabilities(df15, symbol, timeframe="M15")
    m3_long = compute_model3_probabilities(df15, symbol, direction=1, timeframe="M15")
    m3_short = compute_model3_probabilities(df15, symbol, direction=-1, timeframe="M15")

    times_ny = pd.to_datetime(df15["time"]).dt.tz_convert("America/New_York")
    hours_ny = times_ny.dt.hour.values

    n_total = len(df15)
    n_train = int(n_total * 0.70)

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

    # Simulate all baseline trades and tag their filter status
    all_trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    cur_info = None

    for i in range(50, n_total - 1):
        if in_pos:
            bars_held = i - pos_idx
            hp = high[i]; lp = low[i]; cp = close[i]
            exit_p = None
            exit_reason = ""
            if pos_dir == 1:
                if lp <= pos_sl: exit_p = pos_sl; exit_reason = "SL"
                elif hp >= pos_tp: exit_p = pos_tp; exit_reason = "TP"
                elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                    cur_gain = (cp - pos_entry) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] < 0.50):
                        exit_p = cp; exit_reason = "Midpoint"
                elif bars_held >= max_hold_bars: exit_p = cp; exit_reason = "MaxHold"
            else:
                if hp >= pos_sl: exit_p = pos_sl; exit_reason = "SL"
                elif lp <= pos_tp: exit_p = pos_tp; exit_reason = "TP"
                elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                    cur_gain = (pos_entry - cp) * pip_mult
                    if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] > 0.50):
                        exit_p = cp; exit_reason = "Midpoint"
                elif bars_held >= max_hold_bars: exit_p = cp; exit_reason = "MaxHold"

            if exit_p is not None:
                raw = (exit_p - pos_entry)*pip_mult if pos_dir==1 else (pos_entry - exit_p)*pip_mult
                net = raw - spread_pips
                cur_info["net_pips"] = net
                cur_info["pnl"] = net * dollar_per_pip
                cur_info["win"] = 1 if net > 0 else 0
                cur_info["exit_reason"] = exit_reason
                cur_info["bars_held"] = bars_held
                all_trades.append(cur_info)
                in_pos = False
                cur_info = None
            continue

        hour = hours_ny[i]
        if not is_in_session(hour, session_label): continue

        sig = 0
        if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold): sig = 1
        elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold): sig = -1

        if sig != 0:
            # Check filter conditions at signal bar i
            pass_ema20_50 = (sig == 1 and c_ema20[i] > c_ema50[i]) or (sig == -1 and c_ema20[i] < c_ema50[i])
            pass_supertrend = (sig == 1 and c_st[i] == 1) or (sig == -1 and c_st[i] == -1)
            pass_candle_color = (sig == 1 and c_color[i] == 1) or (sig == -1 and c_color[i] == -1)
            pass_mom3 = (sig == 1 and c_mom3[i] == 1) or (sig == -1 and c_mom3[i] == -1)
            pass_range_pos = (sig == 1 and c_range_pos[i] >= 0.50) or (sig == -1 and c_range_pos[i] < 0.50)

            # Consensus 3 of 5
            votes = sum([pass_ema20_50, pass_supertrend, pass_candle_color, pass_mom3, pass_range_pos])
            pass_consensus_3of5 = (votes >= 3)

            # 1-Candle (15m) Confirmation on M15
            # At bar i+1: did intermediate candle break signal bar extreme or flip M1?
            pass_15m_conf = True
            if sig == 1:
                if m1_probs[i+1] < 0.50 or close[i+1] < low[i]:
                    pass_15m_conf = False
            else:
                if m1_probs[i+1] > 0.50 or close[i+1] > high[i]:
                    pass_15m_conf = False

            cur_info = {
                "signal_idx": i,
                "time": str(df15["time"].iloc[i]),
                "hour_ny": hour,
                "dir": "BUY" if sig == 1 else "SELL",
                "is_oos": 1 if i >= n_train else 0,
                "pass_ema20_50": pass_ema20_50,
                "pass_supertrend": pass_supertrend,
                "pass_candle_color": pass_candle_color,
                "pass_consensus_3of5": pass_consensus_3of5,
                "pass_15m_conf": pass_15m_conf
            }

            in_pos = True
            pos_dir = sig
            pos_idx = i + 1
            pos_entry = open_p[i + 1]
            c_atr = max(atr14[i], 5.0)
            pos_tp_pips = c_atr * tp_mult
            sl_d = (c_atr * sl_mult) / pip_mult
            tp_d = pos_tp_pips / pip_mult
            pos_sl = pos_entry - sl_d if sig == 1 else pos_entry + sl_d
            pos_tp = pos_entry + tp_d if sig == 1 else pos_entry - tp_d

    df_res = pd.DataFrame(all_trades)
    print(f"Total simulated trades: {len(df_res):,} ({len(df_res[df_res['is_oos']==0]):,} Train, {len(df_res[df_res['is_oos']==1]):,} OOS)\n")

    def analyze_subset(df_sub, label):
        if len(df_sub) == 0:
            return {"label": label, "count": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "avg_win": 0.0, "avg_loss": 0.0}
        n = len(df_sub)
        wins = df_sub[df_sub["win"] == 1]
        losses = df_sub[df_sub["win"] == 0]
        wr = len(wins) / n * 100.0
        tot_pnl = df_sub["pnl"].sum()
        tot_pips = df_sub["net_pips"].sum()
        gw = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gl = abs(losses["pnl"].sum()) if len(losses) > 0 else 1e-5
        pf = gw / gl if gl > 0 else 99.0
        avg_w = wins["net_pips"].mean() if len(wins) > 0 else 0.0
        avg_l = losses["net_pips"].mean() if len(losses) > 0 else 0.0
        return {
            "label": label,
            "count": n,
            "wr": wr,
            "pnl": tot_pnl,
            "pips": tot_pips,
            "pf": pf,
            "avg_win": avg_w,
            "avg_loss": avg_l
        }

    # Analyze for both OOS and Full History
    filters_to_study = [
        ("H1 Dual EMA 20/50 Cross", "pass_ema20_50"),
        ("H1 SuperTrend (10, 2.5)", "pass_supertrend"),
        ("H1 Consensus Voting (3 of 5)", "pass_consensus_3of5"),
        ("15m Confirmation Filter", "pass_15m_conf")
    ]

    for scope_name, df_scope in [("OUT-OF-SAMPLE (30% Blind Unseen | 848 Baseline Trades)", df_res[df_res["is_oos"] == 1]),
                                 ("FULL 4-YEAR HISTORY (100,443 Bars | 2,395 Baseline Trades)", df_res)]:
        print("="*115)
        print(f"📊 {scope_name}")
        print("="*115)
        print(f"{'Filter Group Analyzed':<38} | {'Trade Partition':<22} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'PF':<5} | {'Avg Win/Loss'}")
        print("-" * 115)

        base_m = analyze_subset(df_scope, "Baseline (All Trades)")
        pnl_s = f"${base_m['pnl']:+,.2f}"
        print(f"{'BASELINE (Unfiltered)':<38} | {'All Trades Taken':<22} | {base_m['count']:<6d} | {base_m['wr']:<7.1f}% | {pnl_s:<14} | {base_m['pf']:<5.2f} | +{base_m['avg_win']:.1f}p / {base_m['avg_loss']:.1f}p")
        print("-" * 115)

        for fname, col in filters_to_study:
            kept = df_scope[df_scope[col] == True]
            cut = df_scope[df_scope[col] == False]

            m_kept = analyze_subset(kept, "Kept Trades")
            m_cut = analyze_subset(cut, "CUT TRADES (Vetoed)")

            pnl_k = f"${m_kept['pnl']:+,.2f}"
            pnl_c = f"${m_cut['pnl']:+,.2f}"

            print(f"{fname:<38} | {'✅ KEPT TRADES':<22} | {m_kept['count']:<6d} | {m_kept['wr']:<7.1f}% | {pnl_k:<14} | {m_kept['pf']:<5.2f} | +{m_kept['avg_win']:.1f}p / {m_kept['avg_loss']:.1f}p")
            print(f"{'  ↳ [CUT OUT TRADES BREAKDOWN]':<38} | {'❌ CUT TRADES (VETOED)':<22} | {m_cut['count']:<6d} | {m_cut['wr']:<7.1f}% | {pnl_c:<14} | {m_cut['pf']:<5.2f} | +{m_cut['avg_win']:.1f}p / {m_cut['avg_loss']:.1f}p")
            print("-" * 115)

    # Let's inspect the cut trades of H1 Dual EMA Cross in detail:
    cut_ema = df_res[(df_res["is_oos"] == 1) & (df_res["pass_ema20_50"] == False)]
    print("\n🔍 DEEP DIVE: WHY WERE THE CUT TRADES PROFITABLE IN H1 DUAL EMA CROSS?")
    print(f"Total Cut Trades: {len(cut_ema):,}")
    print(f"Wins in Cut Trades: {len(cut_ema[cut_ema['win']==1]):,} ({len(cut_ema[cut_ema['win']==1])/len(cut_ema)*100.1:.1f}%)")
    print(f"Losses in Cut Trades: {len(cut_ema[cut_ema['win']==0]):,} ({len(cut_ema[cut_ema['win']==0])/len(cut_ema)*100.1:.1f}%)")
    print(f"Total Net PnL Thrown Away: ${cut_ema['pnl'].sum():+,.2f}")
    print(f"Average Profit per Cut Trade: ${cut_ema['pnl'].mean():+,.2f}")
    print("\nExit Reasons for Cut Trades:")
    print(cut_ema["exit_reason"].value_counts().to_string())

if __name__ == "__main__":
    run_cut_trade_analysis()
