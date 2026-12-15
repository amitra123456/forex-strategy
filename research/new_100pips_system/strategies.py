"""
Brand New Multi-Pair Trading Strategies
Designed from scratch with zero reliance on previous models or code.

Implements:
1. MSVRB: Multi-Scale Velocity & Session Range Breakout
2. CCBVA: Cross-Currency Basket Velocity Alignment
3. FCMI: Fractal Compression & Microstructure Impulse
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from research.new_100pips_system.indicators import (
    compute_msmv,
    compute_flcr,
    compute_adaptive_channels,
    compute_currency_basket_strengths,
)
from research.new_100pips_system.data_harness import PIP_MULTIPLIERS


def generate_msvrb_signals(
    df: pd.DataFrame,
    symbol: str,
    min_tokyo_range: float = 10.0,
    max_tokyo_range: float = 45.0,
    msmv_threshold: float = 0.35,
) -> np.ndarray:
    """
    Strategy 1: Multi-Scale Velocity & Session Range Breakout (MSVRB)
    Captures London open expansion (07:00 - 10:30 UTC) and NY session impulse (12:30 - 16:30 UTC).
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    msmv = compute_msmv(df, pip_mult).values
    
    dates = df["date"].values
    hours = df["hour"].values
    minutes = df["minute"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    opens = df["open"].values
    
    # 55-period EMA on M15 as local trend guide
    ema55 = pd.Series(closes).ewm(span=55, adjust=False).mean().values
    
    current_date = None
    tokyo_h = -1.0
    tokyo_l = 1e9
    traded_tokyo = False
    traded_ny = False
    
    for i in range(1, n):
        d = dates[i]
        h = hours[i]
        m = minutes[i]
        
        if d != current_date:
            current_date = d
            tokyo_h = -1.0
            tokyo_l = 1e9
            traded_tokyo = False
            traded_ny = False
            
        # 1. Asian Accumulation (00:00 to 06:45 UTC)
        if h < 7:
            if highs[i] > tokyo_h: tokyo_h = highs[i]
            if lows[i] < tokyo_l: tokyo_l = lows[i]
            
        # 2. London Morning Breakout (07:00 to 10:45 UTC)
        elif 7 <= h <= 10 and not traded_tokyo:
            tokyo_range = (tokyo_h - tokyo_l) * pip_mult
            if min_tokyo_range <= tokyo_range <= max_tokyo_range:
                # Bullish breakout with MSMV surge
                if closes[i] > tokyo_h and msmv[i] >= msmv_threshold and closes[i] > ema55[i]:
                    signals[i] = 1
                    traded_tokyo = True
                # Bearish breakout with MSMV surge
                elif closes[i] < tokyo_l and msmv[i] <= -msmv_threshold and closes[i] < ema55[i]:
                    signals[i] = -1
                    traded_tokyo = True
                    
        # 3. New York Overlap Expansion (12:30 to 16:30 UTC)
        elif (12 <= h <= 16) and not traded_ny:
            # 20-bar Donchian break with strong MSMV impulse
            recent_high = np.max(highs[max(0, i-20):i])
            recent_low = np.min(lows[max(0, i-20):i])
            
            if closes[i] > recent_high and msmv[i] >= (msmv_threshold * 1.2) and closes[i] > ema55[i]:
                signals[i] = 1
                traded_ny = True
            elif closes[i] < recent_low and msmv[i] <= (-msmv_threshold * 1.2) and closes[i] < ema55[i]:
                signals[i] = -1
                traded_ny = True
                
    return signals


def generate_fcmi_signals(
    df: pd.DataFrame,
    symbol: str,
    flcr_threshold: float = 0.32,
    displacement_min: float = 0.55,
) -> np.ndarray:
    """
    Strategy 3: Fractal Compression & Microstructure Impulse (FCMI)
    Fires when price breaks out of a compressed consolidation with high candle body displacement.
    """
    n = len(df)
    signals = np.zeros(n, dtype=int)
    pip_mult = PIP_MULTIPLIERS[symbol]
    
    flcr = compute_flcr(df, fast_period=4, slow_period=24).values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    opens = df["open"].values
    hours = df["hour"].values
    
    # 21 EMA
    ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().values
    
    for i in range(25, n):
        # Trade only during liquid market hours: 07:00 to 18:00 UTC
        if not (7 <= hours[i] <= 18):
            continue
            
        # Prior bar was in extreme compression
        if flcr[i-1] <= flcr_threshold or flcr[i-2] <= flcr_threshold:
            candle_range = max(highs[i] - lows[i], 1e-6)
            body = closes[i] - opens[i]
            disp = body / candle_range
            
            # Fast Donchian break of the 4-bar compression box
            fast_box_h = np.max(highs[i-4:i])
            fast_box_l = np.min(lows[i-4:i])
            
            if closes[i] > fast_box_h and disp >= displacement_min and closes[i] > ema21[i]:
                signals[i] = 1
            elif closes[i] < fast_box_l and disp <= -displacement_min and closes[i] < ema21[i]:
                signals[i] = -1
                
    return signals


def generate_hybrid_ensemble_signals(
    df: pd.DataFrame,
    symbol: str,
    min_tokyo_range: float = 10.0,
    max_tokyo_range: float = 45.0,
    msmv_threshold: float = 0.35,
    flcr_threshold: float = 0.32,
) -> np.ndarray:
    """
    Ensemble combining MSVRB and FCMI:
    Allows multiple orthogonal edges across sessions without duplicating signals on the same bar.
    """
    sig1 = generate_msvrb_signals(df, symbol, min_tokyo_range, max_tokyo_range, msmv_threshold)
    sig2 = generate_fcmi_signals(df, symbol, flcr_threshold)
    
    n = len(df)
    comb = np.zeros(n, dtype=int)
    for i in range(n):
        if sig1[i] != 0:
            comb[i] = sig1[i]
        elif sig2[i] != 0:
            comb[i] = sig2[i]
    return comb
