"""
Fast Vectorized & Precomputed Evaluator for Genetic Algorithm (ANT_FOREX Research)
Precalculates ML signals once and executes high-speed trade simulation in pure NumPy.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class PrecomputedData:
    """Holds time-aligned price and ML probability arrays in contiguous memory."""

    def __init__(
        self,
        times: np.ndarray,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        atr: np.ndarray,
        p_m1: np.ndarray,
        p_m2: np.ndarray,
        p_m3: Optional[np.ndarray] = None,
        is_chop: Optional[np.ndarray] = None,
        pip_mult: float = 10000.0,
        spread_pips: float = 0.8,
        p_m3_long: Optional[np.ndarray] = None,
        p_m3_short: Optional[np.ndarray] = None
    ):
        self.times = times
        self.opens = opens
        self.highs = highs
        self.lows = lows
        self.closes = closes
        self.atr = atr
        self.p_m1 = p_m1
        self.p_m2 = p_m2
        if p_m3_long is not None and p_m3_short is not None:
            self.p_m3_long = p_m3_long
            self.p_m3_short = p_m3_short
            self.p_m3 = p_m3_long
        elif p_m3 is not None:
            self.p_m3_long = p_m3
            self.p_m3_short = p_m3
            self.p_m3 = p_m3
        else:
            n = len(closes)
            self.p_m3_long = np.full(n, 0.60)
            self.p_m3_short = np.full(n, 0.60)
            self.p_m3 = self.p_m3_long
        self.is_chop = is_chop if is_chop is not None else np.zeros(len(closes), dtype=bool)
        self.pip_mult = pip_mult
        self.spread_pips = spread_pips
        self.length = len(closes)

    def slice(self, start_idx: int, end_idx: int) -> "PrecomputedData":
        """Returns a contiguous sub-slice for In-Sample vs Out-of-Sample splitting."""
        return PrecomputedData(
            times=self.times[start_idx:end_idx],
            opens=self.opens[start_idx:end_idx],
            highs=self.highs[start_idx:end_idx],
            lows=self.lows[start_idx:end_idx],
            closes=self.closes[start_idx:end_idx],
            atr=self.atr[start_idx:end_idx],
            p_m1=self.p_m1[start_idx:end_idx],
            p_m2=self.p_m2[start_idx:end_idx],
            p_m3_long=self.p_m3_long[start_idx:end_idx],
            p_m3_short=self.p_m3_short[start_idx:end_idx],
            is_chop=self.is_chop[start_idx:end_idx],
            pip_mult=self.pip_mult,
            spread_pips=self.spread_pips
        )


def load_and_precompute(symbol: str = "EURUSD", timeframe: str = "M15") -> PrecomputedData:
    """Loads historical parquet and precalculates Model 1, 2, 3 and HMM predictions."""
    from analysis.simulation_engine import compute_ml_probabilities, compute_meta_probabilities, compute_model3_probabilities
    from models.hmm_detector import get_pair_model
    from data.db_manager import get_pair_parameters

    parquet_path = PROJECT_ROOT / "data" / "historical" / f"{symbol.upper()}_{timeframe.upper()}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing historical data: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    pip_mult = 100.0 if "JPY" in symbol.upper() else 10000.0

    # ATR in pips
    prev_close = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())
    ) * pip_mult
    atr_series = tr.ewm(span=14).mean().fillna(15.0).values

    # Precalculate HMM regimes
    hmm = get_pair_model(symbol)
    if hmm:
        regime_preds = hmm.predict(df)
        chop_labels = [k for k, v in hmm.state_labels.items() if "chop" in str(v).lower()]
        is_chop = np.isin(regime_preds, chop_labels)
    else:
        is_chop = np.zeros(len(df), dtype=bool)

    # Precalculate ML probabilities
    p_m1 = compute_ml_probabilities(df, symbol, timeframe=timeframe)
    p_m2 = compute_meta_probabilities(df, symbol, p_m1, regimes=regime_preds if hmm else None)
    p_m3_long = compute_model3_probabilities(df, symbol, direction=1, timeframe=timeframe)
    p_m3_short = compute_model3_probabilities(df, symbol, direction=-1, timeframe=timeframe)

    return PrecomputedData(
        times=df["time"].values,
        opens=df["open"].values,
        highs=df["high"].values,
        lows=df["low"].values,
        closes=df["close"].values,
        atr=atr_series,
        p_m1=p_m1,
        p_m2=p_m2,
        p_m3_long=p_m3_long,
        p_m3_short=p_m3_short,
        is_chop=is_chop,
        pip_mult=pip_mult,
        spread_pips=float(get_pair_parameters(symbol).get("spread_pips", 1.0))
    )


def fast_backtest(data: PrecomputedData, genes: Dict[str, Any], fitness_mode: str = "balanced") -> Dict[str, Any]:
    """
    Executes a high-speed single-pass backtest over precomputed arrays.
    Returns trade statistics and multi-objective fitness score.
    Supports 'balanced' (rewards pip accumulation + win rate + volume) and 'sniper' (pure accuracy).
    """
    sl_atr_mult = float(genes["sl_atr_mult"])
    tp_atr_mult = float(genes["tp_atr_mult"])
    max_hold_bars = int(genes["max_hold_bars"])
    long_thresh = float(genes["long_thresh"])
    short_thresh = float(genes["short_thresh"])
    meta_threshold = float(genes["meta_threshold"])
    model3_threshold = float(genes["model3_threshold"])
    enable_breakeven = bool(genes.get("enable_breakeven", False))
    breakeven_trigger_pips = float(genes.get("breakeven_trigger_pips", 8.0))

    pip_mult = data.pip_mult
    spread = data.spread_pips / pip_mult
    be_trigger = breakeven_trigger_pips / pip_mult
    be_buffer = 1.0 / pip_mult

    opens = data.opens
    highs = data.highs
    lows = data.lows
    closes = data.closes
    atrs = data.atr
    p_m1 = data.p_m1
    p_m2 = data.p_m2
    p_m3_long = data.p_m3_long
    p_m3_short = data.p_m3_short
    is_chop = data.is_chop
    n = data.length

    pips_list = []
    i = 50

    while i < n - max_hold_bars - 2:
        # Check signal
        if is_chop[i]:
            i += 1
            continue

        m1_val = p_m1[i]
        if m1_val >= long_thresh:
            direction = 1
        elif m1_val <= short_thresh:
            direction = -1
        else:
            i += 1
            continue

        m2_val = p_m2[i]
        m3_val = p_m3_long[i] if direction == 1 else p_m3_short[i]
        if m2_val < meta_threshold or m3_val < model3_threshold:
            i += 1
            continue

        # Execute at open of next candle
        entry_idx = i + 1
        entry_price = opens[entry_idx]
        cur_atr = max(atrs[i], 3.0)
        sl_dist = (sl_atr_mult * cur_atr) / pip_mult
        tp_dist = (tp_atr_mult * cur_atr) / pip_mult

        if direction == 1:
            sl_price = entry_price - sl_dist - spread
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist + spread
            tp_price = entry_price - tp_dist

        breakeven_activated = False
        exit_pips = 0.0
        held_bars = max_hold_bars

        for h in range(1, max_hold_bars + 1):
            bar = entry_idx + h
            h_p = highs[bar]
            l_p = lows[bar]
            c_p = closes[bar]

            if direction == 1:
                # Check Breakeven activation
                if enable_breakeven and not breakeven_activated:
                    if (h_p - entry_price) >= be_trigger:
                        sl_price = entry_price + be_buffer
                        breakeven_activated = True

                # Check SL / TP
                if l_p <= sl_price:
                    exit_pips = (sl_price - entry_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
                elif h_p >= tp_price:
                    exit_pips = (tp_price - entry_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
            else:
                # Check Breakeven activation
                if enable_breakeven and not breakeven_activated:
                    if (entry_price - l_p) >= be_trigger:
                        sl_price = entry_price - be_buffer
                        breakeven_activated = True

                # Check SL / TP
                if h_p >= sl_price:
                    exit_pips = (entry_price - sl_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
                elif l_p <= tp_price:
                    exit_pips = (entry_price - tp_price) * pip_mult - data.spread_pips
                    held_bars = h
                    break
        else:
            # Timeout exit at close of last held bar
            timeout_bar = entry_idx + max_hold_bars
            if direction == 1:
                exit_pips = (closes[timeout_bar] - entry_price) * pip_mult - data.spread_pips
            else:
                exit_pips = (entry_price - closes[timeout_bar]) * pip_mult - data.spread_pips

        pips_list.append(exit_pips)
        # Advance outer loop past this trade
        i = entry_idx + held_bars

    trades = len(pips_list)
    if trades == 0:
        return {
            "trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "max_dd_pct": 100.0, "fitness": -999.0
        }

    pips_arr = np.array(pips_list)
    wins = np.sum(pips_arr > 0)
    win_rate = (wins / trades) * 100.0
    gross_win = np.sum(pips_arr[pips_arr > 0])
    gross_loss = np.abs(np.sum(pips_arr[pips_arr <= 0]))
    total_pips = float(np.sum(pips_arr))

    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    else:
        profit_factor = 25.0 if gross_win > 0 else 0.0

    # Drawdown on cumulative pip curve
    cum_pips = np.cumsum(pips_arr)
    running_max = np.maximum.accumulate(cum_pips)
    dd_pips = running_max - cum_pips
    max_dd_pips = float(np.max(dd_pips)) if len(dd_pips) > 0 else 0.0
    # Scaled to nominal equity (~10,000 pips account buffer)
    max_dd_pct = (max_dd_pips / 500.0) * 100.0

    # Multi-Objective Fitness Calculation
    dd_factor = max(0.01, 1.0 - (max_dd_pct / 100.0))

    if fitness_mode == "balanced":
        # Target healthy active trade frequency (~100 to 300 trades/year)
        # On 70k bars (In-Sample): target is ~150 to 400 trades
        target_min_trades = max(15, int(n * 0.002))
        volume_factor = min(1.0, trades / float(target_min_trades))

        # Reward positive accumulated pips heavily
        pip_score = max(0.0, total_pips) / 250.0

        # Quality: win rate scaled, capped profit factor, drawdown preservation
        quality_score = (win_rate / 10.0) * min(profit_factor, 8.0) * dd_factor

        fitness = pip_score * quality_score * volume_factor
        if trades < target_min_trades * 0.35 or profit_factor < 1.2 or total_pips <= 0:
            fitness = -500.0 + (trades * 0.1)
    else:
        # Sniper mode: Maximizes pure accuracy and PF with minimal trades
        expected_min_trades = max(8, int(n * 0.00025))
        trade_penalty = min(1.0, trades / float(expected_min_trades * 2))
        capped_pf = min(profit_factor, 10.0)
        fitness = capped_pf * (win_rate / 10.0) * dd_factor * trade_penalty
        if trades < expected_min_trades or profit_factor < 1.0:
            fitness = -100.0 + (trades * 0.1)

    return {
        "trades": trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "max_dd_pips": round(max_dd_pips, 1),
        "max_dd_pct": round(max_dd_pct, 2),
        "fitness": round(fitness, 3)
    }
