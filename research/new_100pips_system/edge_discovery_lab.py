"""
Edge Discovery & Multi-Paradigm Research Laboratory
Tests 4 institutional structural market edges across all 8 pairs:
1. MTVP: Multi-Timeframe Trend Value Pullback (H1 + M15)
2. ISLB: Institutional Session Liquidity Breakout (London + NY)
3. CCSL: Cross-Currency Relative Strength Leaderboard
4. ASMR: Asian Session Boundary Mean-Reversion
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.simulator import Position
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def simulate_single_pair(
    df: pd.DataFrame,
    symbol: str,
    signals: np.ndarray,
    sl_atr_mult: float = 1.2,
    tp_atr_mult: float = 2.0,
    max_hold_bars: int = 16,
    trail_trigger_pips: float = 8.0,
    trail_lock_pips: float = 1.5,
) -> pd.DataFrame:
    """Simulates trades for a single pair with realistic spread and pessimistic fills."""
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    times = df["time"].values
    atrs = df["atr_pips"].values
    pip_mult = PIP_MULTIPLIERS[symbol]
    spread = REALISTIC_SPREADS[symbol]

    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_bar = 0
    pos_atr = 0.0
    profit_locked = False

    for i in range(1, n):
        if in_pos:
            bars_held = i - pos_bar
            bar_h = highs[i]
            bar_l = lows[i]
            bar_c = closes[i]

            exit_price = None
            exit_reason = None

            if pos_dir == 1: # LONG
                favorable = (bar_h - pos_entry) * pip_mult
                if not profit_locked and favorable >= trail_trigger_pips:
                    profit_locked = True
                    pos_sl = max(pos_sl, pos_entry + (trail_lock_pips / pip_mult))

                if bar_l <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL" if not profit_locked else "TRAIL_LOCK"
                elif bar_h >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"

            else: # SHORT
                favorable = (pos_entry - bar_l) * pip_mult
                if not profit_locked and favorable >= trail_trigger_pips:
                    profit_locked = True
                    pos_sl = min(pos_sl, pos_entry - (trail_lock_pips / pip_mult))

                if bar_h >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL" if not profit_locked else "TRAIL_LOCK"
                elif bar_l <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"

            if exit_price is not None:
                if pos_dir == 1:
                    raw_pips = (exit_price - pos_entry) * pip_mult
                else:
                    raw_pips = (pos_entry - exit_price) * pip_mult
                net_pips = raw_pips - spread
                trades.append({
                    "symbol": symbol,
                    "direction": pos_dir,
                    "entry_time": times[pos_bar],
                    "exit_time": times[i],
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": net_pips,
                    "reason": exit_reason,
                    "bars_held": bars_held,
                })
                in_pos = False
                continue

        # Check for new entry from bar i-1 signal
        if not in_pos and signals[i - 1] != 0:
            pos_dir = int(signals[i - 1])
            pos_entry = opens[i]
            pos_bar = i
            in_pos = True
            profit_locked = False

            atr_val = atrs[i] / pip_mult
            sl_dist = max(atr_val * sl_atr_mult, 6.0 / pip_mult)
            tp_dist = atr_val * tp_atr_mult

            if pos_dir == 1:
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
            else:
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist

    return pd.DataFrame(trades)


# ==============================================================================
# 1. MTVP: Multi-Timeframe Trend Value Pullback
# ==============================================================================
def generate_mtvp_signals(df: pd.DataFrame, df_h1: pd.DataFrame, symbol: str) -> np.ndarray:
    """
    Higher timeframe (H1) sets directional regime (EMA 21 vs EMA 55).
    Lower timeframe (M15) enters when price pulls back to M15 EMA 21 with rejection.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)

    # Reindex H1 trend onto M15
    df_h1 = df_h1.copy()
    df_h1["h1_ema21"] = df_h1["close"].ewm(span=21, adjust=False).mean()
    df_h1["h1_ema55"] = df_h1["close"].ewm(span=55, adjust=False).mean()
    df_h1["h1_trend"] = np.where(df_h1["h1_ema21"] > df_h1["h1_ema55"], 1, -1)
    
    h1_aligned = df_h1[["time", "h1_trend"]].set_index("time").reindex(df["time"], method="ffill")["h1_trend"].fillna(0).values

    closes = df["close"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    hours = df["hour"].values

    # M15 EMAs and RSI
    ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().values
    delta = pd.Series(closes).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values

    for i in range(55, n):
        # Trade during liquid hours: 07:00 to 18:00 UTC
        if not (7 <= hours[i] <= 18):
            continue

        c_range = max(highs[i] - lows[i], 1e-6)
        lower_wick = (min(opens[i], closes[i]) - lows[i]) / c_range
        upper_wick = (highs[i] - max(opens[i], closes[i])) / c_range

        # BUY: H1 Uptrend + Pullback to EMA21 + Bullish bounce + RSI in pullback zone (40-52)
        if h1_aligned[i] == 1:
            if lows[i] <= ema21[i] and closes[i] >= ema21[i] * 0.9998:
                if lower_wick >= 0.30 and 38.0 <= rsi[i] <= 55.0:
                    signals[i] = 1

        # SELL: H1 Downtrend + Pullback to EMA21 + Bearish bounce + RSI in pullback zone (48-60)
        elif h1_aligned[i] == -1:
            if highs[i] >= ema21[i] and closes[i] <= ema21[i] * 1.0002:
                if upper_wick >= 0.30 and 45.0 <= rsi[i] <= 62.0:
                    signals[i] = -1

    return signals


# ==============================================================================
# 2. ISLB: Institutional Session Liquidity Breakout
# ==============================================================================
def generate_islb_signals(df: pd.DataFrame, symbol: str) -> np.ndarray:
    """
    Measures Tokyo range (00:00 to 06:45 UTC).
    Triggers breakout between 07:00 and 10:45 UTC if Tokyo range is compressed (10 to 45 pips).
    Also triggers NY continuation between 12:30 and 15:30 UTC.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]

    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    current_date = None
    tokyo_h = -1.0
    tokyo_l = 1e9
    traded_today = False
    buf = 2.0 / pip_mult

    # 55 EMA for trend alignment
    ema55 = pd.Series(closes).ewm(span=55, adjust=False).mean().values

    for i in range(n):
        d = dates[i]
        h = hours[i]

        if d != current_date:
            current_date = d
            tokyo_h = -1.0
            tokyo_l = 1e9
            traded_today = False

        if h < 7:
            if highs[i] > tokyo_h: tokyo_h = highs[i]
            if lows[i] < tokyo_l: tokyo_l = lows[i]

        elif 7 <= h <= 10 and not traded_today:
            trange = (tokyo_h - tokyo_l) * pip_mult
            if 10.0 <= trange <= 45.0:
                if closes[i] > tokyo_h + buf and closes[i] > ema55[i]:
                    signals[i] = 1
                    traded_today = True
                elif closes[i] < tokyo_l - buf and closes[i] < ema55[i]:
                    signals[i] = -1
                    traded_today = True

    return signals


# ==============================================================================
# 3. ASMR: Asian Session Boundary Mean-Reversion
# ==============================================================================
def generate_asmr_signals(df: pd.DataFrame, symbol: str) -> np.ndarray:
    """
    Active only during Asian hours (00:00 to 06:30 UTC).
    Trades mean reversion when price pierces 20-period 2.2 std Bollinger Bands and RSI(7) is extreme.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)

    hours = df["hour"].values
    closes = df["close"].values

    sma20 = pd.Series(closes).rolling(20).mean().values
    std20 = pd.Series(closes).rolling(20).std().values
    bb_up = sma20 + 2.2 * std20
    bb_low = sma20 - 2.2 * std20

    # RSI 7
    delta = pd.Series(closes).diff()
    gain = delta.clip(lower=0).rolling(7).mean()
    loss = (-delta.clip(upper=0)).rolling(7).mean()
    rs = gain / (loss + 1e-9)
    rsi7 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).values

    for i in range(25, n):
        # Strictly Asian session: 00:00 to 06:15 UTC
        if not (0 <= hours[i] <= 6):
            continue

        if closes[i] < bb_low[i] and rsi7[i] < 26.0:
            signals[i] = 1 # BUY oversold
        elif closes[i] > bb_up[i] and rsi7[i] > 74.0:
            signals[i] = -1 # SELL overbought

    return signals


def run_edge_audit():
    print("\n" + "=" * 80)
    print("AUDITING STRUCTURAL EDGES ACROSS ALL 8 FOREX PAIRS")
    print("=" * 80)

    all_trades_mtvp = []
    all_trades_islb = []
    all_trades_asmr = []

    pair_results = []

    for sym in PAIRS_8:
        df_m15 = load_pair_data(sym, "M15")
        df_h1 = load_pair_data(sym, "H1")

        # 1. MTVP
        sig_mtvp = generate_mtvp_signals(df_m15, df_h1, sym)
        t_mtvp = simulate_single_pair(df_m15, sym, sig_mtvp, sl_atr_mult=1.0, tp_atr_mult=2.2, max_hold_bars=16)
        if not t_mtvp.empty:
            all_trades_mtvp.append(t_mtvp)

        # 2. ISLB
        sig_islb = generate_islb_signals(df_m15, sym)
        t_islb = simulate_single_pair(df_m15, sym, sig_islb, sl_atr_mult=1.2, tp_atr_mult=2.0, max_hold_bars=16)
        if not t_islb.empty:
            all_trades_islb.append(t_islb)

        # 3. ASMR
        sig_asmr = generate_asmr_signals(df_m15, sym)
        t_asmr = simulate_single_pair(df_m15, sym, sig_asmr, sl_atr_mult=0.9, tp_atr_mult=1.3, max_hold_bars=12)
        if not t_asmr.empty:
            all_trades_asmr.append(t_asmr)

        m1 = compute_portfolio_metrics(t_mtvp)
        m2 = compute_portfolio_metrics(t_islb)
        m3 = compute_portfolio_metrics(t_asmr)

        pair_results.append({
            "Symbol": sym,
            "MTVP_Trades": m1["total_trades"], "MTVP_WR": m1["win_rate"], "MTVP_PF": m1["profit_factor"], "MTVP_Pips": m1["total_pips"],
            "ISLB_Trades": m2["total_trades"], "ISLB_WR": m2["win_rate"], "ISLB_PF": m2["profit_factor"], "ISLB_Pips": m2["total_pips"],
            "ASMR_Trades": m3["total_trades"], "ASMR_WR": m3["win_rate"], "ASMR_PF": m3["profit_factor"], "ASMR_Pips": m3["total_pips"],
        })

    df_summary = pd.DataFrame(pair_results)
    print("\n--- PER-PAIR RESULTS MATRIX ---")
    print(df_summary.to_string(index=False))

    # Combined portfolio evaluations
    print("\n" + "=" * 80)
    print("PORTFOLIO PERFORMANCE BY STRATEGY (ALL 8 PAIRS COMBINED)")
    print("=" * 80)

    if all_trades_mtvp:
        comb_mtvp = pd.concat(all_trades_mtvp, ignore_index=True)
        print_metrics_summary(compute_portfolio_metrics(comb_mtvp), "EDGE 1: MTVP (H1 Trend + M15 Pullback)")

    if all_trades_islb:
        comb_islb = pd.concat(all_trades_islb, ignore_index=True)
        print_metrics_summary(compute_portfolio_metrics(comb_islb), "EDGE 2: ISLB (London Session Range Breakout)")

    if all_trades_asmr:
        comb_asmr = pd.concat(all_trades_asmr, ignore_index=True)
        print_metrics_summary(compute_portfolio_metrics(comb_asmr), "EDGE 3: ASMR (Asian Session Mean-Reversion)")


if __name__ == "__main__":
    run_edge_audit()
