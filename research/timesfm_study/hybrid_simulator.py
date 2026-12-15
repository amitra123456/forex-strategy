"""
Hybrid Multi-Tier Simulator (ANT_FOREX Research Sandbox)
Implements:
1. System A: Original 3-Model Ecosystem (M15)
2. System B: Standalone TimesFM 3.0 Model (H1)
3. System C: Integrated 4-Tier Hybrid Model (M15 3-Tier + H1 TimesFM Macro Drift Gate)
Guarantees strict zero-lookahead timestamp alignment between M15 and H1 bars.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import (
    run_forex_simulation,
    compute_ml_probabilities,
    compute_meta_probabilities,
    compute_model3_probabilities
)
from models.hmm_detector import get_pair_model


def run_system_a_3model(
    df_m15: pd.DataFrame,
    symbol: str = "EURUSD",
    params: Optional[Dict[str, Any]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Runs the baseline 3-tier model simulation on M15."""
    if params is None:
        params = get_pair_parameters(symbol)

    sim_kwargs = dict(
        df=df_m15,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=float(params.get("sl_atr_mult", 3.5)),
        tp_atr_mult=float(params.get("tp_atr_mult", 5.0)),
        sl_pips=float(params.get("sl_pips", 15.0)),
        tp_pips=float(params.get("tp_pips", 30.0)),
        max_hold_bars=int(params.get("max_hold_bars", 22)),
        filter_chop=bool(params.get("filter_chop", True)),
        filter_smc=bool(params.get("filter_smc", False)),
        spread_pips=float(params.get("spread_pips", 1.0)),
        lot_size=0.20,
        capital=100000.0,
        engine_mode="LightGBM ML Conviction",
        long_thresh=float(params.get("long_thresh", 0.618)),
        short_thresh=float(params.get("short_thresh", 0.389)),
        enable_breakeven=bool(params.get("enable_breakeven", False)),
        breakeven_trigger_pips=float(params.get("breakeven_trigger_pips", 11.8)),
        use_meta_model=True,
        meta_threshold=float(params.get("meta_threshold", 0.205)),
        use_model3_gate=True,
        model3_threshold=float(params.get("model3_threshold", 0.485)),
        timeframe="M15"
    )
    return run_forex_simulation(**sim_kwargs)


def run_system_b_standalone_timesfm_h1(
    df_h1: pd.DataFrame,
    tfm_forecasts: pd.DataFrame,
    symbol: str = "EURUSD",
    sl_atr_mult: float = 3.5,
    tp_atr_mult: float = 5.0,
    max_hold_bars: int = 8,
    min_drift_pips: float = 0.5,
    spread_pips: float = 1.0,
    capital: float = 100000.0,
    lot_size: float = 0.20
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes a standalone trading simulation directly on H1 candles,
    driven strictly by TimesFM 4-Hour forward drift vectors.
    """
    pip_mult = 100.0 if "JPY" in symbol else 10000.0
    dollar_per_pip = 10.0 * lot_size

    # Merge H1 price bars with TimesFM forecasts
    df = pd.merge(df_h1, tfm_forecasts[["time", "tfm_drift_4h_pips", "tfm_vol_spread_4h_pips"]], on="time", how="inner")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if len(df) < 50:
        return pd.DataFrame(), pd.DataFrame(), {}

    # Calculate 14-period ATR on H1
    prev_close = df["close"].shift(1)
    tr = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())) * pip_mult
    atr_arr = tr.ewm(span=14).mean().fillna(15.0).values

    time_arr = df["time"].values
    open_arr = df["open"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    close_arr = df["close"].values
    drift_arr = df["tfm_drift_4h_pips"].values

    spread = spread_pips / pip_mult
    trades = []
    i = 20
    n = len(df)

    while i < n - max_hold_bars - 2:
        drift = drift_arr[i]
        if abs(drift) < min_drift_pips:
            i += 1
            continue

        direction = 1 if drift > 0 else -1

        # Execute at open of next H1 candle (i + 1)
        entry_idx = i + 1
        entry_price = open_arr[entry_idx]
        cur_atr = max(atr_arr[i], 5.0)
        sl_dist = (sl_atr_mult * cur_atr) / pip_mult
        tp_dist = (tp_atr_mult * cur_atr) / pip_mult

        if direction == 1:
            sl_price = entry_price - sl_dist - spread
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist + spread
            tp_price = entry_price - tp_dist

        held_bars = max_hold_bars
        exit_price = None
        exit_reason = "Max-Hold Time"

        for h in range(1, max_hold_bars + 1):
            bar = entry_idx + h
            h_p = high_arr[bar]
            l_p = low_arr[bar]

            if direction == 1:
                if l_p <= sl_price:
                    exit_price = sl_price
                    exit_reason = "Stop-Loss"
                    held_bars = h
                    break
                elif h_p >= tp_price:
                    exit_price = tp_price
                    exit_reason = "Take-Profit"
                    held_bars = h
                    break
            else:
                if h_p >= sl_price:
                    exit_price = sl_price
                    exit_reason = "Stop-Loss"
                    held_bars = h
                    break
                elif l_p <= tp_price:
                    exit_price = tp_price
                    exit_reason = "Take-Profit"
                    held_bars = h
                    break
        else:
            timeout_bar = entry_idx + max_hold_bars
            exit_price = close_arr[timeout_bar]

        if direction == 1:
            raw_pips = (exit_price - entry_price) * pip_mult
        else:
            raw_pips = (entry_price - exit_price) * pip_mult

        net_pips = raw_pips - spread_pips
        pnl = net_pips * dollar_per_pip
        ret_pct = pnl / capital

        trades.append({
            "entry_time": time_arr[entry_idx],
            "exit_time": time_arr[entry_idx + held_bars],
            "direction": "BUY" if direction == 1 else "SELL",
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pips": round(net_pips, 1),
            "pnl": round(pnl, 2),
            "return": ret_pct,
            "reason": exit_reason,
            "bars_held": held_bars,
            "tfm_drift_pips": drift
        })

        i = entry_idx + held_bars

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, pd.DataFrame(), {"trades": 0, "win_rate_pct": 0, "profit_factor": 0, "total_pips": 0}

    # Metrics
    n_t = len(trades_df)
    wins = (trades_df["pips"] > 0).sum()
    wr = (wins / n_t * 100.0) if n_t > 0 else 0.0
    gw = trades_df.loc[trades_df["pips"] > 0, "pips"].sum()
    gl = abs(trades_df.loc[trades_df["pips"] <= 0, "pips"].sum())
    pf = (gw / gl) if gl > 0 else (25.0 if gw > 0 else 0.0)
    total_pips = trades_df["pips"].sum()
    total_pnl = trades_df["pnl"].sum()

    cum_pips = trades_df["pips"].cumsum()
    peak = cum_pips.cummax()
    dd = peak - cum_pips
    max_dd_pips = float(dd.max()) if len(dd) > 0 else 0.0

    metrics = {
        "trades": n_t,
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 2),
        "total_pips": round(total_pips, 1),
        "net_pnl": round(total_pnl, 2),
        "max_dd_pips": round(max_dd_pips, 1)
    }
    return trades_df, pd.DataFrame(), metrics


def run_system_c_4tier_hybrid(
    df_m15: pd.DataFrame,
    tfm_forecasts: pd.DataFrame,
    symbol: str = "EURUSD",
    params: Optional[Dict[str, Any]] = None,
    drift_tolerance_pips: float = 0.0
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes the 4-Tier Hybrid Simulation on M15:
    Integrates Model 1 + Model 2 + Model 3 with TimesFM 3.0 H1 Macro Drift.
    
    Zero Lookahead Guarantee:
    Each M15 candle starting at time T is matched to the most recent H1 candle
    that CLOSED at or before T.
    """
    if params is None:
        params = get_pair_parameters(symbol)

    df_m = df_m15.copy()
    df_m["time"] = pd.to_datetime(df_m["time"], utc=True)
    df_m.sort_values("time", inplace=True)
    df_m.reset_index(drop=True, inplace=True)

    tfm_fc = tfm_forecasts.copy()
    tfm_fc["time"] = pd.to_datetime(tfm_fc["time"], utc=True)
    tfm_fc.sort_values("time", inplace=True)
    tfm_fc.reset_index(drop=True, inplace=True)

    # In MT5 H1 data, the candle at timestamp T (e.g. 13:00) represents 13:00–14:00.
    # It officially closes and becomes available for trading at T + 1 hour (14:00:00).
    tfm_fc["available_time"] = (tfm_fc["time"] + pd.Timedelta(hours=1)).astype(df_m["time"].dtype)

    # Precalculate Model 1, 2, 3 probabilities on clean M15 candles
    ml_probs = compute_ml_probabilities(df_m, symbol, timeframe="M15")
    hmm = get_pair_model(symbol)
    regimes = hmm.predict(df_m) if hmm else np.array(["London Trend"] * len(df_m))
    meta_probs = compute_meta_probabilities(df_m, symbol, ml_probs, regimes)
    m3_probs_long = compute_model3_probabilities(df_m, symbol, direction=1, timeframe="M15")
    m3_probs_short = compute_model3_probabilities(df_m, symbol, direction=-1, timeframe="M15")

    # As-of backward merge guarantees M15 candle at 14:15 sees the H1 candle closed at 14:00.
    merged = pd.merge_asof(
        df_m,
        tfm_fc[["available_time", "tfm_drift_4h_pips", "tfm_drift_8h_pips", "tfm_vol_spread_4h_pips"]],
        left_on="time",
        right_on="available_time",
        direction="backward"
    )
    tfm_drift = merged["tfm_drift_4h_pips"].fillna(0.0).values

    pip_mult = 100.0 if "JPY" in symbol else 10000.0
    spread_pips = float(params.get("spread_pips", 1.0))
    spread = spread_pips / pip_mult
    sl_atr_mult = float(params.get("sl_atr_mult", 3.5))
    tp_atr_mult = float(params.get("tp_atr_mult", 5.0))
    max_hold_bars = int(params.get("max_hold_bars", 22))
    long_thresh = float(params.get("long_thresh", 0.618))
    short_thresh = float(params.get("short_thresh", 0.389))
    meta_thresh = float(params.get("meta_threshold", 0.205))
    m3_thresh = float(params.get("model3_threshold", 0.485))
    filter_chop = bool(params.get("filter_chop", True))

    capital = 100000.0
    lot_size = 0.20
    dollar_per_pip = 10.0 * lot_size

    # ATR in pips
    prev_close = merged["close"].shift(1)
    tr = np.maximum(merged["high"] - merged["low"], np.maximum((merged["high"] - prev_close).abs(), (merged["low"] - prev_close).abs())) * pip_mult
    atr_arr = tr.ewm(span=14).mean().fillna(15.0).values

    time_arr = merged["time"].values
    open_arr = merged["open"].values
    high_arr = merged["high"].values
    low_arr = merged["low"].values
    close_arr = merged["close"].values
    tfm_drift = merged["tfm_drift_4h_pips"].fillna(0.0).values

    trades = []
    i = 50
    n = len(merged)

    while i < n - max_hold_bars - 2:
        curr_regime = regimes[i]
        if filter_chop and "chop" in str(curr_regime).lower():
            i += 1
            continue

        # Model 2 Quality Gate
        if meta_probs[i] < meta_thresh:
            i += 1
            continue

        # Model 1 Directional Trigger
        p1 = ml_probs[i]
        drift_h1 = tfm_drift[i]

        direction = 0
        if p1 >= long_thresh:
            # Model 3 Confluence Gate for Long
            if m3_probs_long[i] >= m3_thresh:
                # 4th Gate: TimesFM 3.0 H1 Macro Drift Confirmation
                if drift_h1 >= -drift_tolerance_pips:
                    direction = 1
        elif p1 <= short_thresh:
            # Model 3 Confluence Gate for Short
            if m3_probs_short[i] >= m3_thresh:
                # 4th Gate: TimesFM 3.0 H1 Macro Drift Confirmation
                if drift_h1 <= drift_tolerance_pips:
                    direction = -1

        if direction == 0:
            i += 1
            continue

        # Execute at Open of next candle
        entry_idx = i + 1
        entry_price = open_arr[entry_idx]
        cur_atr = max(atr_arr[i], 3.0)
        sl_dist = (sl_atr_mult * cur_atr) / pip_mult
        tp_dist = (tp_atr_mult * cur_atr) / pip_mult

        if direction == 1:
            sl_price = entry_price - sl_dist - spread
            tp_price = entry_price + tp_dist
        else:
            sl_price = entry_price + sl_dist + spread
            tp_price = entry_price - tp_dist

        held_bars = max_hold_bars
        exit_price = None
        exit_reason = "Max-Hold Time"

        for h in range(1, max_hold_bars + 1):
            bar = entry_idx + h
            h_p = high_arr[bar]
            l_p = low_arr[bar]

            if direction == 1:
                if l_p <= sl_price:
                    exit_price = sl_price
                    exit_reason = "Stop-Loss"
                    held_bars = h
                    break
                elif h_p >= tp_price:
                    exit_price = tp_price
                    exit_reason = "Take-Profit"
                    held_bars = h
                    break
            else:
                if h_p >= sl_price:
                    exit_price = sl_price
                    exit_reason = "Stop-Loss"
                    held_bars = h
                    break
                elif l_p <= tp_price:
                    exit_price = tp_price
                    exit_reason = "Take-Profit"
                    held_bars = h
                    break
        else:
            timeout_bar = entry_idx + max_hold_bars
            exit_price = close_arr[timeout_bar]

        if direction == 1:
            raw_pips = (exit_price - entry_price) * pip_mult
        else:
            raw_pips = (entry_price - exit_price) * pip_mult

        net_pips = raw_pips - spread_pips
        pnl = net_pips * dollar_per_pip
        ret_pct = pnl / capital

        trades.append({
            "entry_time": time_arr[entry_idx],
            "exit_time": time_arr[entry_idx + held_bars],
            "direction": "BUY" if direction == 1 else "SELL",
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pips": round(net_pips, 1),
            "pnl": round(pnl, 2),
            "return": ret_pct,
            "reason": exit_reason,
            "bars_held": held_bars,
            "m1_prob": round(float(p1), 3),
            "m2_prob": round(float(meta_probs[i]), 3),
            "m3_prob": round(float(m3_probs_long[i] if direction == 1 else m3_probs_short[i]), 3),
            "tfm_drift_pips": round(float(drift_h1), 2)
        })

        i = entry_idx + held_bars

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        return trades_df, pd.DataFrame(), {"trades": 0, "win_rate_pct": 0, "profit_factor": 0, "total_pips": 0}

    n_t = len(trades_df)
    wins = (trades_df["pips"] > 0).sum()
    wr = (wins / n_t * 100.0) if n_t > 0 else 0.0
    gw = trades_df.loc[trades_df["pips"] > 0, "pips"].sum()
    gl = abs(trades_df.loc[trades_df["pips"] <= 0, "pips"].sum())
    pf = (gw / gl) if gl > 0 else (25.0 if gw > 0 else 0.0)
    total_pips = trades_df["pips"].sum()
    total_pnl = trades_df["pnl"].sum()

    cum_pips = trades_df["pips"].cumsum()
    peak = cum_pips.cummax()
    dd = peak - cum_pips
    max_dd_pips = float(dd.max()) if len(dd) > 0 else 0.0

    metrics = {
        "trades": n_t,
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 2),
        "total_pips": round(total_pips, 1),
        "net_pnl": round(total_pnl, 2),
        "max_dd_pips": round(max_dd_pips, 1)
    }
    return trades_df, pd.DataFrame(), metrics
