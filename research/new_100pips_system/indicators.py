"""
Novel Quantitative Indicators & Mathematical Transformations
Designed specifically for high-velocity Forex multi-pair trading.

Includes:
1. Multi-Scale Microstructure Velocity (MSMV)
2. Fractal Liquidity Compression Ratio (FLCR)
3. Cross-Currency Relative Strength Divergence (CCRSD)
4. Adaptive Volatility Channel (AVC)
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd


def compute_msmv(df: pd.DataFrame, pip_mult: float) -> pd.Series:
    """
    Multi-Scale Microstructure Velocity (MSMV):
    Combines intra-candle body displacement ratio and multi-scale momentum
    normalized by real-time ATR to identify high-probability institutional impulses.
    """
    close = df["close"].values
    open_p = df["open"].values
    high = df["high"].values
    low = df["low"].values
    atr = (df["atr_pips"].values / pip_mult)
    
    n = len(df)
    candle_range = np.maximum(high - low, 1e-6)
    displacement = (close - open_p) / candle_range  # Range: -1.0 to +1.0
    
    # 3 non-harmonic momentum horizons: 3 bars, 7 bars, 17 bars
    ret_3 = pd.Series(close).diff(3).fillna(0.0).values
    ret_7 = pd.Series(close).diff(7).fillna(0.0).values
    ret_17 = pd.Series(close).diff(17).fillna(0.0).values
    
    weighted_mom = (0.50 * (ret_3 / 3.0) + 0.30 * (ret_7 / 7.0) + 0.20 * (ret_17 / 17.0))
    normalized_vel = weighted_mom / np.maximum(atr, 1e-6)
    
    msmv = normalized_vel * np.abs(displacement) * np.sign(displacement)
    return pd.Series(msmv, index=df.index)


def compute_flcr(df: pd.DataFrame, fast_period: int = 4, slow_period: int = 20) -> pd.Series:
    """
    Fractal Liquidity Compression Ratio (FLCR):
    Measures the ratio of the fast consolidation range to the macro expansion range.
    Values < 0.28 indicate extreme volatility compression ready for directional breakout.
    """
    high = df["high"]
    low = df["low"]
    fast_range = high.rolling(fast_period).max() - low.rolling(fast_period).min()
    slow_range = high.rolling(slow_period).max() - low.rolling(slow_period).min()
    flcr = fast_range / np.maximum(slow_range, 1e-6)
    return flcr.fillna(0.5)


def compute_adaptive_channels(df: pd.DataFrame, period: int = 20, mult: float = 1.6) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Adaptive Volatility Channel (AVC):
    Uses exponential moving average with dynamic ATR envelope for trend identification and breakout triggers.
    """
    pip_mult = 10000.0 if "JPY" not in df.attrs.get("symbol", "") else 100.0
    close = df["close"]
    ema = close.ewm(span=period, adjust=False).mean()
    atr_val = df["atr_pips"] / pip_mult
    upper = ema + (mult * atr_val)
    lower = ema - (mult * atr_val)
    return upper, ema, lower


def compute_currency_basket_strengths(dfs: Dict[str, pd.DataFrame], lookback: int = 4) -> Dict[str, pd.Series]:
    """
    Cross-Currency Relative Strength Divergence (CCRSD):
    Deconstructs the 8 pairs into 7 core currencies (USD, EUR, GBP, JPY, AUD, CAD, NZD)
    and computes the instantaneous relative velocity of each currency against the basket.
    """
    # Compute log returns for each pair over lookback
    rets = {}
    common_index = None
    for sym, df in dfs.items():
        r = np.log(df["close"] / df["close"].shift(lookback)).fillna(0.0)
        rets[sym] = pd.Series(r.values, index=df["time"])
        if common_index is None:
            common_index = rets[sym].index
        else:
            common_index = common_index.intersection(rets[sym].index)
            
    aligned_rets = {sym: s.reindex(common_index).fillna(0.0) for sym, s in rets.items()}
    
    # Currency equations based on available pairs:
    # EURUSD (+EUR, -USD), GBPUSD (+GBP, -USD), USDJPY (+USD, -JPY)
    # AUDUSD (+AUD, -USD), USDCAD (+USD, -CAD), EURJPY (+EUR, -JPY)
    # GBPJPY (+GBP, -JPY), AUDNZD (+AUD, -NZD)
    strengths = {}
    strengths["EUR"] = (aligned_rets["EURUSD"] + aligned_rets["EURJPY"]) / 2.0
    strengths["GBP"] = (aligned_rets["GBPUSD"] + aligned_rets["GBPJPY"]) / 2.0
    strengths["USD"] = (-aligned_rets["EURUSD"] - aligned_rets["GBPUSD"] + aligned_rets["USDJPY"] - aligned_rets["AUDUSD"] + aligned_rets["USDCAD"]) / 5.0
    strengths["JPY"] = (-aligned_rets["USDJPY"] - aligned_rets["EURJPY"] - aligned_rets["GBPJPY"]) / 3.0
    strengths["AUD"] = (aligned_rets["AUDUSD"] + aligned_rets["AUDNZD"]) / 2.0
    strengths["CAD"] = (-aligned_rets["USDCAD"])
    strengths["NZD"] = (-aligned_rets["AUDNZD"])
    
    return strengths
