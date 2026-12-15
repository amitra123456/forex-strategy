"""
Triple Barrier Method (TBM) Target Labeler for AUD/NZD (ANT_FOREX Research)
"""

from typing import Tuple
import numpy as np
import pandas as pd


def compute_tbm_targets(
    df: pd.DataFrame,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.8,
    max_hold_bars: int = 12
) -> pd.DataFrame:
    df_out = df.copy()
    n = len(df_out)
    
    close = df_out["close"].values
    high = df_out["high"].values
    low = df_out["low"].values
    open_p = df_out["open"].values
    
    prev_c = np.roll(close, 1)
    prev_c[0] = open_p[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    target_long = np.zeros(n, dtype=int)
    target_short = np.zeros(n, dtype=int)
    target_directional = np.full(n, np.nan)

    for i in range(n - max_hold_bars - 1):
        cur_atr = max(atr[i], 1e-5)
        entry_price = close[i]
        
        tp_dist = tp_atr_mult * cur_atr
        sl_dist = sl_atr_mult * cur_atr
        
        tp_l = entry_price + tp_dist
        sl_l = entry_price - sl_dist
        
        tp_s = entry_price - tp_dist
        sl_s = entry_price + sl_dist

        long_win = 0
        short_win = 0

        # Long simulation
        for h in range(1, max_hold_bars + 1):
            bar = i + h
            bh, bl = high[bar], low[bar]
            if bl <= sl_l:
                long_win = 0
                break
            elif bh >= tp_l:
                long_win = 1
                break

        # Short simulation
        for h in range(1, max_hold_bars + 1):
            bar = i + h
            bh, bl = high[bar], low[bar]
            if bh >= sl_s:
                short_win = 0
                break
            elif bl <= tp_s:
                short_win = 1
                break

        target_long[i] = long_win
        target_short[i] = short_win

        if long_win == 1 and short_win == 0:
            target_directional[i] = 1.0
        elif short_win == 1 and long_win == 0:
            target_directional[i] = 0.0
        else:
            target_directional[i] = 1.0 if close[i + max_hold_bars] > entry_price else 0.0

    df_out["target_long"] = target_long
    df_out["target_short"] = target_short
    df_out["target_directional"] = target_directional
    return df_out
