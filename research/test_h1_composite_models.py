"""
Testing composite combination models for H1 market trend determination.
Evaluates Weighted Confluence Score, Consensus Voting, and Hierarchical Gates
on EUR/JPY across 4 years (100k M15 bars, In-Sample and Out-of-Sample).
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

def run_composite_test():
    symbol = "EURJPY"
    p = get_pair_parameters(symbol)
    pip_mult = get_pip_multiplier(symbol)

    print("="*105)
    print("🔬 COMPOSITE H1 MARKET TREND DETERMINATION ENGINE (MULTI-FACTOR CONFLUENCE)")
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

    # 1. Moving Averages & Slopes
    ema20 = df_h1["close"].ewm(span=20, adjust=False).mean()
    ema50 = df_h1["close"].ewm(span=50, adjust=False).mean()
    ema200 = df_h1["close"].ewm(span=200, adjust=False).mean()
    ema20_slope = ema20 - ema20.shift(3).bfill()

    # 2. Candle Flow & Short Momentum
    candle_color = np.where(df_h1["close"] > df_h1["open"], 1, -1)
    mom3 = np.where(df_h1["close"] > df_h1["close"].shift(3).bfill(), 1, -1)

    # 3. SuperTrend
    h1_atr = compute_atr(df_h1, pip_mult, 10).values / pip_mult
    h1_high = df_h1["high"].values
    h1_low = df_h1["low"].values
    h1_close = df_h1["close"].values

    upper_band = np.zeros(n_h1)
    lower_band = np.zeros(n_h1)
    st = np.ones(n_h1)
    for i in range(1, n_h1):
        hl2 = (h1_high[i] + h1_low[i]) / 2.0
        up = hl2 + 2.5 * h1_atr[i]
        dn = hl2 - 2.5 * h1_atr[i]
        lower_band[i] = dn if (dn > lower_band[i-1] or h1_close[i-1] < lower_band[i-1]) else lower_band[i-1]
        upper_band[i] = up if (up < upper_band[i-1] or h1_close[i-1] > upper_band[i-1]) else upper_band[i-1]
        prev_st = st[i-1]
        st[i] = (-1 if h1_close[i] < lower_band[i] else 1) if prev_st == 1 else (1 if h1_close[i] > upper_band[i] else -1)

    # 4. Market Structure (24-hour Pivot / Range Position)
    roll_high24 = df_h1["high"].rolling(24).max().bfill()
    roll_low24 = df_h1["low"].rolling(24).min().bfill()
    range24 = (roll_high24 - roll_low24).clip(lower=0.01)
    range_pos = (df_h1["close"] - roll_low24) / range24 # 0.0 (bottom) to 1.0 (top)

    # 5. Anti-Exhaustion (RSI 14 & Stretch from EMA 20)
    delta = df_h1["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi14 = (100 - (100 / (1 + rs))).bfill().values
    h1_atr14 = compute_atr(df_h1, pip_mult, 14).values / pip_mult
    stretch_atr = ((df_h1["close"] - ema20) / (h1_atr14 + 1e-5)).values

    # Pre-align all H1 indicators to M15 (strictly using completed H1 candles)
    h1_close_times = (df_h1["time"] + pd.Timedelta(hours=1)).values
    m15_times = df15["time"].values
    m15_to_h1_idx = np.searchsorted(h1_close_times, m15_times, side="right") - 1
    m15_to_h1_idx = np.clip(m15_to_h1_idx, 0, n_h1 - 1)

    c_ema20 = ema20.values[m15_to_h1_idx]
    c_ema50 = ema50.values[m15_to_h1_idx]
    c_ema200 = ema200.values[m15_to_h1_idx]
    c_slope = ema20_slope.values[m15_to_h1_idx]
    c_color = candle_color[m15_to_h1_idx]
    c_mom3 = mom3[m15_to_h1_idx]
    c_st = st[m15_to_h1_idx]
    c_range_pos = range_pos.values[m15_to_h1_idx]
    c_rsi = rsi14[m15_to_h1_idx]
    c_stretch = stretch_atr[m15_to_h1_idx]

    # Precalculate M15 signals
    print("Precomputing Model 1 and Model 3 signals across full history...")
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

    def evaluate_h1_trend(idx: int) -> dict:
        """
        Returns comprehensive H1 analysis for M15 index:
        - score: -100 (Extremely Bearish) to +100 (Extremely Bullish)
        - consensus_bull: count of bullish factors (0-5)
        - consensus_bear: count of bearish factors (0-5)
        - is_exhausted_bull: bool
        - is_exhausted_bear: bool
        """
        # Factor 1: Candle Flow (1H candle body)
        f_color = c_color[idx] # +1 or -1
        # Factor 2: Short Momentum (3-hour price change)
        f_mom = c_mom3[idx] # +1 or -1
        # Factor 3: Moving Average Trend & Slope
        f_ma = 1 if (c_ema20[idx] > c_ema50[idx] and c_slope[idx] > 0) else (-1 if (c_ema20[idx] < c_ema50[idx] and c_slope[idx] < 0) else 0)
        # Factor 4: Volatility Regime (SuperTrend)
        f_st = c_st[idx] # +1 or -1
        # Factor 5: Market Structure (24H Range Position: >0.55 Bullish, <0.45 Bearish)
        f_struct = 1 if c_range_pos[idx] >= 0.50 else -1

        # Anti-exhaustion check
        ex_bull = (c_rsi[idx] > 70) or (c_stretch[idx] > 2.0)
        ex_bear = (c_rsi[idx] < 30) or (c_stretch[idx] < -2.0)

        # Weighted Score (-100 to +100)
        score = 0
        score += 25 * f_color        # Candle flow: 25 pts
        score += 20 * f_mom          # 3-hour momentum: 20 pts
        score += 20 * f_st           # SuperTrend: 20 pts
        score += 20 * f_struct       # 24H Range Structure: 20 pts
        score += 15 * f_ma           # MA Alignment & Slope: 15 pts

        if ex_bull: score -= 30
        if ex_bear: score += 30

        # Consensus votes
        bull_votes = sum([1 for f in [f_color==1, f_mom==1, f_st==1, f_struct==1, f_ma==1] if f])
        bear_votes = sum([1 for f in [f_color==-1, f_mom==-1, f_st==-1, f_struct==-1, f_ma==-1] if f])

        return {
            "score": score,
            "bull_votes": bull_votes,
            "bear_votes": bear_votes,
            "ex_bull": ex_bull,
            "ex_bear": ex_bear,
            "f_color": f_color,
            "f_struct": f_struct
        }

    # Precalculate evaluation for all M15 bars for ultra-fast simulation
    evals = [evaluate_h1_trend(i) for i in range(n_total)]

    def simulate(mode: str, start_idx: int, end_idx: int):
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry_price = 0.0
        pos_entry_idx = 0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_tp_pips = 0.0
        vetoed = 0

        for i in range(start_idx, end_idx - 1):
            if in_pos:
                bars_held = i - pos_entry_idx
                h_p = high[i]
                l_p = low[i]
                c_p = close[i]
                exit_price = None

                if pos_dir == 1:
                    if l_p <= pos_sl: exit_price = pos_sl
                    elif h_p >= pos_tp: exit_price = pos_tp
                    elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                        cur_gain = (c_p - pos_entry_price) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] < 0.50):
                            exit_price = c_p
                    elif bars_held >= max_hold_bars: exit_price = c_p
                else:
                    if h_p >= pos_sl: exit_price = pos_sl
                    elif l_p <= pos_tp: exit_price = pos_tp
                    elif enable_midpoint and (mid_start <= bars_held <= mid_end):
                        cur_gain = (pos_entry_price - c_p) * pip_mult
                        if (cur_gain >= pos_tp_pips * midpoint_tp_pct) or (m1_probs[i-1] > 0.50):
                            exit_price = c_p
                    elif bars_held >= max_hold_bars: exit_price = c_p

                if exit_price is not None:
                    raw_pips = (exit_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - exit_price) * pip_mult
                    net_pips = raw_pips - spread_pips
                    trades.append({"pips": net_pips, "pnl": net_pips * dollar_per_pip, "win": 1 if net_pips > 0 else 0})
                    in_pos = False
                    pos_dir = 0
                continue

            hour = hours_ny[i]
            if not is_in_session(hour, session_label): continue

            sig = 0
            if m1_probs[i] >= long_thresh and (not use_m3 or m3_long[i] >= m3_threshold): sig = 1
            elif m1_probs[i] <= short_thresh and (not use_m3 or m3_short[i] >= m3_threshold): sig = -1

            if sig != 0:
                ev = evals[i]
                allow = True

                if mode == "baseline":
                    allow = True
                elif mode == "score_30":
                    # Confluence Score >= +30 for Long, <= -30 for Short
                    if sig == 1 and ev["score"] < 30: allow = False
                    elif sig == -1 and ev["score"] > -30: allow = False
                elif mode == "score_50":
                    # Strong Confluence Score >= +50 for Long, <= -50 for Short
                    if sig == 1 and ev["score"] < 50: allow = False
                    elif sig == -1 and ev["score"] > -50: allow = False
                elif mode == "consensus_3of5":
                    # At least 3 of 5 factors agree + No exhaustion against trade
                    if sig == 1 and (ev["bull_votes"] < 3 or ev["ex_bull"]): allow = False
                    elif sig == -1 and (ev["bear_votes"] < 3 or ev["ex_bear"]): allow = False
                elif mode == "consensus_4of5":
                    # Strong consensus 4 of 5 factors agree
                    if sig == 1 and (ev["bull_votes"] < 4 or ev["ex_bull"]): allow = False
                    elif sig == -1 and (ev["bear_votes"] < 4 or ev["ex_bear"]): allow = False
                elif mode == "smart_synergy":
                    # 1. Anti-Exhaustion Veto (never buy overbought / sell oversold)
                    # 2. H1 Candle Body must NOT oppose trade (no fighting previous H1 candle)
                    # 3. Net Score >= +10 (positive alignment)
                    if sig == 1:
                        if ev["ex_bull"] or ev["f_color"] == -1 or ev["score"] < 10:
                            allow = False
                    else:
                        if ev["ex_bear"] or ev["f_color"] == 1 or ev["score"] > -10:
                            allow = False

                if allow:
                    in_pos = True
                    pos_dir = sig
                    pos_entry_idx = i + 1
                    pos_entry_price = open_p[i + 1]
                    c_atr = max(atr14[i], 5.0)
                    pos_tp_pips = c_atr * tp_mult
                    sl_dist = (c_atr * sl_mult) / pip_mult
                    tp_dist = pos_tp_pips / pip_mult
                    pos_sl = pos_entry_price - sl_dist if sig == 1 else pos_entry_price + sl_dist
                    pos_tp = pos_entry_price + tp_dist if sig == 1 else pos_entry_price - tp_dist
                else:
                    vetoed += 1

        t_df = pd.DataFrame(trades)
        if len(t_df) == 0:
            return {"trades": 0, "wr": 0.0, "pnl": 0.0, "pips": 0.0, "pf": 0.0, "max_dd": 0.0, "sharpe": 0.0, "vetoed": 0}

        n_t = len(t_df)
        wins = t_df[t_df["win"] == 1]
        losses = t_df[t_df["win"] == 0]
        wr = len(wins) / n_t * 100.0
        tot_pips = t_df["pips"].sum()
        tot_pnl = t_df["pnl"].sum()
        gw = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gl = abs(losses["pnl"].sum()) if len(losses) > 0 else 1e-5
        pf = gw / gl if gl > 0 else 99.0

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
            "vetoed": vetoed
        }

    modes = [
        ("Baseline (Unfiltered)", "baseline"),
        ("Confluence Score >= 30", "score_30"),
        ("Confluence Score >= 50", "score_50"),
        ("Consensus Voting (3 of 5 Factors)", "consensus_3of5"),
        ("Consensus Voting (4 of 5 Factors)", "consensus_4of5"),
        ("🏆 Smart Synergy (Flow + Structure + Anti-Exhaustion)", "smart_synergy"),
    ]

    all_res = []
    print("\nRunning simulations across In-Sample (70%) and Out-of-Sample (30%)...\n")
    for name, m in modes:
        r_is = simulate(m, 50, n_train)
        r_oos = simulate(m, n_train, n_total)
        r_full = simulate(m, 50, n_total)
        all_res.append({"name": name, "is": r_is, "oos": r_oos, "full": r_full})
        print(f"  [DONE] {name}")

    def print_tab(title, key):
        print("\n" + "="*115)
        print(f"📊 {title}")
        print("="*115)
        print(f"{'H1 Composite Combination Engine':<45} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Sharpe':<6} | {'Vetoed'}")
        print("-" * 115)
        for r in all_res:
            m = r[key]
            pnl_s = f"${m['pnl']:+,.2f}"
            print(f"{r['name']:<45} | {m['trades']:<6d} | {m['wr']:<7.1f}% | {pnl_s:<14} | {m['pips']:<+9.1f} | {m['pf']:<5.2f} | {m['max_dd']:<6.2f}% | {m['sharpe']:<6.2f} | {m['vetoed']}")
        print("="*115)

    print_tab("OUT-OF-SAMPLE RESULTS (30% Blind Unseen: 30,133 M15 Bars | ~16 Months)", "oos")
    print_tab("IN-SAMPLE RESULTS (70% Training: 70,310 M15 Bars | ~2.8 Years)", "is")
    print_tab("FULL 4-YEAR COMBINED HISTORY (100,443 M15 Bars)", "full")

if __name__ == "__main__":
    run_composite_test()
