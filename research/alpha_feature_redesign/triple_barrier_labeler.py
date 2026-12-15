"""
Triple Barrier Method (TBM) Labeler for Forex Models (ANT_FOREX Research)
Labels historical bars based on realistic execution: whether price attains Take Profit (TP)
before hitting Stop Loss (SL) within the max-hold horizon.
"""

from typing import Tuple
import numpy as np
import pandas as pd


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    symbol: str,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.8,
    max_hold_bars: int = 12
) -> pd.DataFrame:
    """
    Computes Triple Barrier outcomes for every bar:
    - target_long: 1 if TP reached before SL within max_hold, else 0
    - target_short: 1 if TP reached before SL within max_hold, else 0
    - target_directional: 1 if Long wins, 0 if Short wins (filtered for clear directional trades)
    """
    df_out = df.copy()
    n = len(df_out)
    
    close = df_out["close"].values
    high = df_out["high"].values
    low = df_out["low"].values
    
    # ATR 14
    prev_c = np.roll(close, 1)
    prev_c[0] = df_out["open"].iloc[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    target_long = np.zeros(n, dtype=int)
    target_short = np.zeros(n, dtype=int)
    target_dir = np.full(n, np.nan)

    for i in range(n - max_hold_bars - 1):
        cur_atr = max(atr[i], 1e-5)
        entry_price = close[i]
        
        tp_dist = tp_atr_mult * cur_atr
        sl_dist = sl_atr_mult * cur_atr
        
        tp_long = entry_price + tp_dist
        sl_long = entry_price - sl_dist
        
        tp_short = entry_price - tp_dist
        sl_short = entry_price + sl_dist

        # Check forward trajectory
        long_won = 0
        short_won = 0

        # Long simulation
        for h in range(1, max_hold_bars + 1):
            bar = i + h
            b_h, b_l = high[bar], low[bar]
            if b_l <= sl_long:
                long_won = 0
                break
            elif b_h >= tp_long:
                long_won = 1
                break

        # Short simulation
        for h in range(1, max_hold_bars + 1):
            bar = i + h
            b_h, b_l = high[bar], low[bar]
            if b_h >= sl_short:
                short_won = 0
                break
            elif b_l <= tp_short:
                short_won = 1
                break

        target_long[i] = long_won
        target_short[i] = short_won

        # Directional consensus: 1 = Clean Bullish Edge, 0 = Clean Bearish Edge
        if long_won == 1 and short_won == 0:
            target_dir[i] = 1.0
        elif short_won == 1 and long_won == 0:
            target_dir[i] = 0.0
        else:
            # Fallback to pure directional drift if neither or both hit barriers
            target_dir[i] = 1.0 if close[i + max_hold_bars] > entry_price else 0.0

    df_out["target_long"] = target_long
    df_out["target_short"] = target_short
    df_out["target_directional"] = target_dir
    return df_out
