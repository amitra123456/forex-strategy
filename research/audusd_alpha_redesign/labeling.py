"""
High-Speed Vectorized Target Labeling Engine for AUD/USD (ANT_FOREX Research)
Supports:
1. Triple Barrier Method (TBM) with custom TP/SL ATR multipliers and horizons
2. Asymmetric Risk/Reward Barrier Labeling
3. Volatility-Normalized Forward Directional Filtering
"""

import numpy as np
import pandas as pd
from typing import Tuple


def compute_triple_barrier_labels(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    tp_mult: float = 1.8,
    sl_mult: float = 1.8,
    horizon: int = 12
) -> np.ndarray:
    """
    Vectorized/optimized Triple Barrier Method (TBM) labeling:
    For Long:
      Upper barrier = Close + tp_mult * ATR
      Lower barrier = Close - sl_mult * ATR
    Returns array of labels:
      1: Hit TP upper barrier first
      0: Hit SL lower barrier first or failed to hit TP within horizon
    """
    n = len(close)
    labels = np.full(n, np.nan, dtype=np.float32)

    for i in range(n - horizon):
        entry_p = close[i]
        cur_atr = max(atr[i], 0.0004)
        tp_price = entry_p + (tp_mult * cur_atr)
        sl_price = entry_p - (sl_mult * cur_atr)

        sub_high = high[i + 1 : i + 1 + horizon]
        sub_low = low[i + 1 : i + 1 + horizon]

        hit_tp_bars = np.where(sub_high >= tp_price)[0]
        hit_sl_bars = np.where(sub_low <= sl_price)[0]

        tp_idx = hit_tp_bars[0] if len(hit_tp_bars) > 0 else 999999
        sl_idx = hit_sl_bars[0] if len(hit_sl_bars) > 0 else 999999

        if tp_idx < sl_idx:
            labels[i] = 1.0  # Hit TP first
        elif sl_idx < tp_idx:
            labels[i] = 0.0  # Hit SL first
        else:
            # Neither hit: evaluate forward sign
            labels[i] = 1.0 if close[i + horizon] > entry_p else 0.0

    return labels


def compute_forward_direction_labels(
    close: np.ndarray,
    atr: np.ndarray,
    horizon: int = 12,
    vol_barrier: float = 0.20
) -> np.ndarray:
    """
    Forward return normalized by ATR:
    1 if (Close[t+horizon] - Close[t]) / ATR > vol_barrier
    0 if (Close[t+horizon] - Close[t]) / ATR < -vol_barrier
    NaN if within deadband
    """
    n = len(close)
    labels = np.full(n, np.nan, dtype=np.float32)
    fwd_ret = np.full(n, np.nan, dtype=np.float32)
    fwd_ret[: n - horizon] = close[horizon:] - close[: n - horizon]

    norm_ret = fwd_ret / (np.maximum(atr, 0.0004))
    labels[norm_ret >= vol_barrier] = 1.0
    labels[norm_ret <= -vol_barrier] = 0.0
    return labels
