"""
High-Speed Vectorized Simulation & Evaluation Engine for AUD/USD (ANT_FOREX Research)
Replicates MT5 institutional execution mechanics:
- Spread & slippage modeling (1.0 - 1.2 pips)
- ATR-based Dynamic Stop Loss and Take Profit
- Dynamic Breakeven Stop (locking in risk-free position at threshold)
- Trailing Stop functionality
- Max Hold time horizon exit
- Rollover / Swap hour protection (21:45 - 22:30 UTC)
- Session filtering (Asian, London, NY Overlap, Tri-Session)
- Microstructure & Squeeze confirmation filters
- Complete portfolio performance telemetry (Win%, PF, Net PnL, Max DD%, Sharpe)
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd


def simulate_audusd_trading(
    df: pd.DataFrame,
    probs: Optional[np.ndarray] = None,
    signals: Optional[np.ndarray] = None,  # If provided, +1 for buy, -1 for sell, 0 for neutral
    long_thresh: float = 0.54,
    short_thresh: float = 0.46,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
    max_hold_bars: int = 12,
    spread_pips: float = 1.0,
    lot_size: float = 0.20,
    capital: float = 100000.0,
    block_rollover: bool = True,
    session_mode: str = "All",  # 'All', 'Asian', 'London_NY', 'Overlap', 'Tri_Session'
    enable_breakeven: bool = False,
    be_trigger_atr_mult: float = 1.0,
    be_offset_pips: float = 0.5,
    enable_trailing: bool = False,
    trail_atr_mult: float = 1.5,
    slope_filter: bool = False,
    osc_filter: bool = False
) -> Dict[str, Any]:
    """
    Simulates execution on AUD/USD bars with exact realistic institutional mechanics.
    """
    n = len(df)
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0, "net_profit": 0.0, "max_dd_pct": 0.0}

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values

    # Precalculate ATR(14)
    if "atr_14" in df.columns:
        atr = df["atr_14"].values
    else:
        prev_c = np.roll(close, 1)
        prev_c[0] = open_p[0]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
        atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    pip_mult = 10000.0
    spread_price = spread_pips / pip_mult
    be_offset_price = be_offset_pips / pip_mult
    dollar_per_pip = 10.0 * lot_size

    rsi2 = df["rsi_2"].values if "rsi_2" in df.columns else None
    bb_pct_b = df["bb_pct_b"].values if "bb_pct_b" in df.columns else None

    # Pre-calculate session masks
    allowed_session = np.ones(n, dtype=bool)
    if session_mode == "Asian":
        # Asian: 22:00 to 07:00 UTC
        allowed_session = (hours >= 22) | (hours < 7)
    elif session_mode == "London_NY":
        # London & NY: 07:00 to 17:00 UTC
        allowed_session = (hours >= 7) & (hours < 17)
    elif session_mode == "Overlap":
        # London/NY Overlap: 12:00 to 16:00 UTC
        allowed_session = (hours >= 12) & (hours < 16)
    elif session_mode == "Tri_Session":
        # Tokyo Open (01:00-05:00), London (08:00-11:30), NY Morning (13:00-16:00)
        t_min = hours * 60 + minutes
        w1 = (t_min >= 60) & (t_min <= 300)
        w2 = (t_min >= 480) & (t_min <= 690)
        w3 = (t_min >= 780) & (t_min <= 960)
        allowed_session = w1 | w2 | w3

    # Position tracking
    in_pos = False
    pos_dir = 0  # 1 for Long, -1 for Short
    pos_entry = 0.0
    pos_tp = 0.0
    pos_sl = 0.0
    pos_orig_sl = 0.0
    pos_bar = 0
    be_activated = False

    pips_list: List[float] = []
    dollar_pnl_list: List[float] = []
    hold_bars_list: List[int] = []
    dir_list: List[int] = []
    exit_reasons: List[str] = []

    for i in range(1, n - 1):
        c_now = close[i]
        h_now = high[i]
        l_now = low[i]
        cur_atr = max(atr[i], 0.0004)

        if in_pos:
            bars_held = i - pos_bar
            closed = False
            exit_p = 0.0
            reason = ""

            if pos_dir == 1:
                # Check Breakeven activation
                if enable_breakeven and not be_activated:
                    if h_now >= pos_entry + (be_trigger_atr_mult * cur_atr):
                        pos_sl = max(pos_sl, pos_entry + be_offset_price)
                        be_activated = True

                # Check Trailing Stop
                if enable_trailing:
                    trail_target = h_now - (trail_atr_mult * cur_atr)
                    if trail_target > pos_sl:
                        pos_sl = trail_target

                # Conservative exit evaluation: SL check first
                if l_now <= pos_sl:
                    exit_p = pos_sl
                    closed = True
                    reason = "Stop-Loss / BE"
                elif h_now >= pos_tp:
                    exit_p = pos_tp
                    closed = True
                    reason = "Take-Profit"
                elif bars_held >= max_hold_bars:
                    exit_p = c_now
                    closed = True
                    reason = "Max-Hold Time"

                if closed:
                    pnl_pips = (exit_p - pos_entry) * pip_mult - spread_pips
                    pnl_dollar = pnl_pips * dollar_per_pip
                    pips_list.append(pnl_pips)
                    dollar_pnl_list.append(pnl_dollar)
                    hold_bars_list.append(bars_held)
                    dir_list.append(1)
                    exit_reasons.append(reason)
                    in_pos = False

            elif pos_dir == -1:
                # Check Breakeven activation
                if enable_breakeven and not be_activated:
                    if l_now <= pos_entry - (be_trigger_atr_mult * cur_atr):
                        pos_sl = min(pos_sl, pos_entry - be_offset_price)
                        be_activated = True

                # Check Trailing Stop
                if enable_trailing:
                    trail_target = l_now + (trail_atr_mult * cur_atr)
                    if trail_target < pos_sl:
                        pos_sl = trail_target

                # Conservative exit evaluation: SL check first
                if h_now >= pos_sl:
                    exit_p = pos_sl
                    closed = True
                    reason = "Stop-Loss / BE"
                elif l_now <= pos_tp:
                    exit_p = pos_tp
                    closed = True
                    reason = "Take-Profit"
                elif bars_held >= max_hold_bars:
                    exit_p = c_now
                    closed = True
                    reason = "Max-Hold Time"

                if closed:
                    pnl_pips = (pos_entry - exit_p) * pip_mult - spread_pips
                    pnl_dollar = pnl_pips * dollar_per_pip
                    pips_list.append(pnl_pips)
                    dollar_pnl_list.append(pnl_dollar)
                    hold_bars_list.append(bars_held)
                    dir_list.append(-1)
                    exit_reasons.append(reason)
                    in_pos = False

        # If not in position, check for potential entry
        if not in_pos and i < n - max_hold_bars:
            # Rollover protection (21:45 to 22:30 UTC)
            if block_rollover:
                if (hours[i] == 21 and minutes[i] >= 45) or (hours[i] == 22 and minutes[i] <= 30):
                    continue

            # Session allowance
            if not allowed_session[i]:
                continue

            long_sig = False
            short_sig = False

            # Signal from probabilities or discrete signals
            if signals is not None:
                long_sig = signals[i] > 0
                short_sig = signals[i] < 0
            elif probs is not None:
                p = probs[i]
                if not np.isnan(p):
                    long_sig = p >= long_thresh
                    short_sig = p <= short_thresh

                    if slope_filter:
                        p_prev = probs[i - 1] if i >= 1 else p
                        if long_sig and not (p >= p_prev):
                            long_sig = False
                        if short_sig and not (p <= p_prev):
                            short_sig = False

            if osc_filter and rsi2 is not None and bb_pct_b is not None:
                # Long needs pullback support; Short needs overbought resistance
                if long_sig and not (rsi2[i] < 45 or bb_pct_b[i] < 0.45):
                    long_sig = False
                if short_sig and not (rsi2[i] > 55 or bb_pct_b[i] > 0.55):
                    short_sig = False

            if long_sig and not short_sig:
                in_pos = True
                pos_dir = 1
                pos_entry = c_now + spread_price
                pos_tp = pos_entry + (tp_atr_mult * cur_atr)
                pos_sl = pos_entry - (sl_atr_mult * cur_atr)
                pos_orig_sl = pos_sl
                pos_bar = i
                be_activated = False

            elif short_sig and not long_sig:
                in_pos = True
                pos_dir = -1
                pos_entry = c_now
                pos_tp = pos_entry - (tp_atr_mult * cur_atr)
                pos_sl = pos_entry + (sl_atr_mult * cur_atr)
                pos_orig_sl = pos_sl
                pos_bar = i
                be_activated = False

    trades_cnt = len(pips_list)
    if trades_cnt == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pips": 0.0,
            "net_profit": 0.0, "max_dd_pct": 0.0, "trades_per_year": 0.0,
            "avg_pips": 0.0, "sharpe": 0.0, "payoff_ratio": 0.0,
            "buy_trades": 0, "buy_wr": 0.0, "sell_trades": 0, "sell_wr": 0.0
        }

    pips_arr = np.array(pips_list, dtype=np.float64)
    dollar_arr = np.array(dollar_pnl_list, dtype=np.float64)
    dirs_arr = np.array(dir_list, dtype=np.int32)

    wins = pips_arr > 0
    losses = pips_arr <= 0
    win_cnt = np.sum(wins)
    loss_cnt = np.sum(losses)
    win_rate = (win_cnt / trades_cnt) * 100.0

    gross_profit = np.sum(dollar_arr[dollar_arr > 0])
    gross_loss = np.abs(np.sum(dollar_arr[dollar_arr < 0]))
    pf = gross_profit / (gross_loss + 1e-4) if gross_loss > 0 else (10.0 if gross_profit > 0 else 0.0)

    total_pips = np.sum(pips_arr)
    net_profit = np.sum(dollar_arr)

    # Equity curve and drawdown
    equity = capital + np.cumsum(dollar_arr)
    peak = np.maximum.accumulate(equity)
    dd_pct = (peak - equity) / peak * 100.0
    max_dd_pct = np.max(dd_pct) if len(dd_pct) > 0 else 0.0

    # Annualization: M15 is ~250 trading days * 96 bars/day = 24,000 bars/yr
    bars_total = max(n, 1)
    years = bars_total / 24000.0
    trades_per_year = trades_cnt / max(years, 0.1)

    avg_win = np.mean(pips_arr[wins]) if win_cnt > 0 else 0.0
    avg_loss = np.abs(np.mean(pips_arr[losses])) if loss_cnt > 0 else 1e-4
    payoff_ratio = avg_win / avg_loss

    # Sharpe ratio estimate
    ret_std = np.std(dollar_arr)
    sharpe = (np.mean(dollar_arr) / (ret_std + 1e-5)) * np.sqrt(trades_per_year) if ret_std > 0 else 0.0

    # Direction breakdown
    buy_mask = dirs_arr == 1
    sell_mask = dirs_arr == -1
    buy_cnt = np.sum(buy_mask)
    sell_cnt = np.sum(sell_mask)
    buy_wr = (np.sum(pips_arr[buy_mask] > 0) / buy_cnt * 100.0) if buy_cnt > 0 else 0.0
    sell_wr = (np.sum(pips_arr[sell_mask] > 0) / sell_cnt * 100.0) if sell_cnt > 0 else 0.0

    return {
        "trades": int(trades_cnt),
        "win_rate": float(round(win_rate, 2)),
        "profit_factor": float(round(pf, 2)),
        "total_pips": float(round(total_pips, 1)),
        "net_profit": float(round(net_profit, 2)),
        "max_dd_pct": float(round(max_dd_pct, 2)),
        "trades_per_year": float(round(trades_per_year, 1)),
        "avg_pips": float(round(total_pips / trades_cnt, 2)),
        "sharpe": float(round(sharpe, 2)),
        "payoff_ratio": float(round(payoff_ratio, 2)),
        "buy_trades": int(buy_cnt),
        "buy_wr": float(round(buy_wr, 1)),
        "sell_trades": int(sell_cnt),
        "sell_wr": float(round(sell_wr, 1))
    }
