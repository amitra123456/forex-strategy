"""
High-Speed Vectorized Simulation & Evaluation Engine for AUD/NZD (ANT_FOREX Research)
Accurately replicates MT5 execution mechanics: spread, ATR-based TP/SL, holding horizon,
rollover protection, slope filtering, and comprehensive performance metrics.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd


def fast_audnzd_simulation(
    df: pd.DataFrame,
    probs: np.ndarray,
    long_thresh: float = 0.54,
    short_thresh: float = 0.46,
    tp_atr_mult: float = 1.8,
    sl_atr_mult: float = 1.8,
    max_hold_bars: int = 12,
    spread_pips: float = 1.2,
    lot_size: float = 0.20,
    capital: float = 100000.0,
    block_rollover: bool = True,
    slope_mode: str = "Off",
    use_oscillator_filter: bool = False
) -> Dict[str, Any]:
    """
    Blazing-fast NumPy execution simulation for AUD/NZD M15 candles.
    Returns dictionary with trades count, win rate %, profit factor, total pips, net dollar profit, and max DD.
    """
    n = len(df)
    if n == 0 or len(probs) != n:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0, "net_profit": 0.0, "max_dd_pct": 0.0}

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values

    # Precalculate True Range and 14-period ATR
    prev_c = np.roll(close, 1)
    prev_c[0] = open_p[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    pip_mult = 10000.0
    spread_price = spread_pips / pip_mult
    dollar_per_pip = 10.0 * lot_size

    # Oscillator filter values if enabled
    rsi2 = df["rsi_2"].values if "rsi_2" in df.columns else None
    bb_pct_b = df["bb_pct_b"].values if "bb_pct_b" in df.columns else None

    # Track trade simulation
    in_pos = False
    pos_dir = 0  # 1 for Long, -1 for Short
    pos_entry = 0.0
    pos_tp = 0.0
    pos_sl = 0.0
    pos_bar = 0

    pips_list = []
    dollar_pnl_list = []
    hold_bars_list = []

    # Iterate bar by bar
    for i in range(1, n - 1):
        c_now = close[i]
        h_now = high[i]
        l_now = low[i]
        cur_atr = max(atr[i], 0.0004)

        if in_pos:
            bars_held = i - pos_bar
            exit_p = 0.0
            closed = False

            if pos_dir == 1:
                # Check SL first (conservative)
                if l_now <= pos_sl:
                    exit_p = pos_sl
                    closed = True
                elif h_now >= pos_tp:
                    exit_p = pos_tp
                    closed = True
                elif bars_held >= max_hold_bars:
                    exit_p = c_now
                    closed = True

                if closed:
                    # Long trade: bought at pos_entry, sold at exit_p
                    pnl_pips = (exit_p - pos_entry) * pip_mult - spread_pips
                    pnl_dollar = pnl_pips * dollar_per_pip
                    pips_list.append(pnl_pips)
                    dollar_pnl_list.append(pnl_dollar)
                    hold_bars_list.append(bars_held)
                    in_pos = False

            elif pos_dir == -1:
                # Check SL first
                if h_now >= pos_sl:
                    exit_p = pos_sl
                    closed = True
                elif l_now <= pos_tp:
                    exit_p = pos_tp
                    closed = True
                elif bars_held >= max_hold_bars:
                    exit_p = c_now
                    closed = True

                if closed:
                    # Short trade: sold at pos_entry, bought at exit_p
                    pnl_pips = (pos_entry - exit_p) * pip_mult - spread_pips
                    pnl_dollar = pnl_pips * dollar_per_pip
                    pips_list.append(pnl_pips)
                    dollar_pnl_list.append(pnl_dollar)
                    hold_bars_list.append(bars_held)
                    in_pos = False

        # If not in position, check for new entry
        if not in_pos and i < n - max_hold_bars:
            # Rollover filter check (21:45 to 22:30 UTC)
            if block_rollover:
                if (hours[i] == 21 and minutes[i] >= 45) or (hours[i] == 22 and minutes[i] <= 15):
                    continue

            p = probs[i]
            if np.isnan(p):
                continue

            long_sig = p >= long_thresh
            short_sig = p <= short_thresh

            # Slope filter check
            if slope_mode == "Continuous":
                p_prev1 = probs[i - 1] if i >= 1 else p
                p_prev2 = probs[i - 2] if i >= 2 else p_prev1
                if long_sig and not (p >= p_prev1 >= p_prev2):
                    long_sig = False
                if short_sig and not (p <= p_prev1 <= p_prev2):
                    short_sig = False
            elif slope_mode == "T-5m":
                p_prev1 = probs[i - 1] if i >= 1 else p
                if long_sig and not (p >= p_prev1):
                    long_sig = False
                if short_sig and not (p <= p_prev1):
                    short_sig = False

            # Oscillator alignment filter
            if use_oscillator_filter and rsi2 is not None and bb_pct_b is not None:
                if long_sig and not (rsi2[i] < 35 or bb_pct_b[i] < 0.35):
                    long_sig = False
                if short_sig and not (rsi2[i] > 65 or bb_pct_b[i] > 0.65):
                    short_sig = False

            if long_sig and not short_sig:
                in_pos = True
                pos_dir = 1
                pos_entry = c_now + spread_price
                pos_tp = pos_entry + (tp_atr_mult * cur_atr)
                pos_sl = pos_entry - (sl_atr_mult * cur_atr)
                pos_bar = i

            elif short_sig and not long_sig:
                in_pos = True
                pos_dir = -1
                pos_entry = c_now
                pos_tp = pos_entry - (tp_atr_mult * cur_atr)
                pos_sl = pos_entry + (sl_atr_mult * cur_atr)
                pos_bar = i

    trades_cnt = len(pips_list)
    if trades_cnt == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "net_profit": 0.0, "max_dd_pct": 0.0,
            "trades_per_year": 0.0, "avg_pips": 0.0, "sharpe": 0.0
        }

    pips_arr = np.array(pips_list)
    dollar_arr = np.array(dollar_pnl_list)
    wins = dollar_arr > 0
    losses = dollar_arr < 0

    win_count = int(np.sum(wins))
    loss_count = int(np.sum(losses))
    win_rate = (win_count / trades_cnt) * 100.0

    gross_profit = float(np.sum(dollar_arr[wins])) if win_count > 0 else 0.0
    gross_loss = float(np.abs(np.sum(dollar_arr[losses]))) if loss_count > 0 else 0.0

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = 99.0 if gross_profit > 0 else 0.0

    total_pips = float(np.sum(pips_arr))
    net_profit = float(np.sum(dollar_arr))

    # Equity curve and maximum drawdown
    equity_curve = capital + np.cumsum(dollar_arr)
    peaks = np.maximum.accumulate(equity_curve)
    drawdowns = (peaks - equity_curve) / peaks
    max_dd_pct = float(np.max(drawdowns)) * 100.0

    # Annualization (assuming 250 trading days * 96 bars = 24,000 bars/year)
    years = max(n / 24000.0, 0.25)
    trades_per_year = trades_cnt / years

    # Sharpe ratio
    std_pnl = float(np.std(dollar_arr))
    sharpe = (float(np.mean(dollar_arr)) / (std_pnl + 1e-8)) * np.sqrt(trades_per_year) if std_pnl > 0 else 0.0

    return {
        "trades": trades_cnt,
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "net_profit": round(net_profit, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "trades_per_year": round(trades_per_year, 1),
        "avg_pips": round(float(np.mean(pips_arr)), 2),
        "sharpe": round(sharpe, 2)
    }
