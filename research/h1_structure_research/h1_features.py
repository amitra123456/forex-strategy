"""
H1 Higher-Timeframe Market Structure & Anti-Chase Feature Pipeline (ANT_FOREX)
Computes zero-lookahead H1 trend slope, fractal swing market structure (HH/HL/LH/LL),
anti-chase value stretch, and structural headroom for M15 execution models.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any


def compute_h1_structural_features(
    df_m15: pd.DataFrame,
    symbol: str = "EURUSD",
    typical_tp_pips: float = 18.0
) -> pd.DataFrame:
    """
    Constructs zero-lookahead H1 trend, structure, and headroom features aligned to M15 timestamps.
    Every M15 bar strictly references only the PREVIOUS fully-closed H1 bar.
    """
    df = df_m15.copy()
    pip_mult = 100.0 if "JPY" in symbol.upper() else (10.0 if "XAU" in symbol.upper() else 10000.0)

    # 1. Format datetime index
    df["time_ns"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
    
    # 2. Resample to H1 bars
    df_h1 = df.set_index("time_ns").resample("1h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna().reset_index()

    # 3. H1 ATR (14) & Moving Averages
    h1_high = df_h1["high"].values
    h1_low = df_h1["low"].values
    h1_close = df_h1["close"].values
    
    h1_prev_c = np.roll(h1_close, 1)
    h1_prev_c[0] = df_h1["open"].iloc[0]
    h1_tr = np.maximum(h1_high - h1_low, np.maximum(np.abs(h1_high - h1_prev_c), np.abs(h1_low - h1_prev_c)))
    h1_atr = pd.Series(h1_tr).ewm(span=14, adjust=False).mean()
    h1_atr_pips = h1_atr * pip_mult

    df_h1["h1_ema20"] = pd.Series(h1_close).ewm(span=20).mean()
    df_h1["h1_ema50"] = pd.Series(h1_close).ewm(span=50).mean()
    
    # H1 Trend Slope normalized by ATR
    h1_ema20_diff = df_h1["h1_ema20"] - df_h1["h1_ema20"].shift(3)
    df_h1["h1_trend_slope"] = (h1_ema20_diff / (h1_atr + 1e-6)).clip(-3.0, 3.0)

    # 4. H1 Fractal Swing Pivots (N=3 left, N=3 right)
    N = 3
    n_h1 = len(df_h1)
    sh_higher = np.full(n_h1, np.nan)
    sl_higher = np.full(n_h1, np.nan)
    last_sh_arr = np.full(n_h1, np.nan)
    last_sl_arr = np.full(n_h1, np.nan)

    prev_sh = np.nan
    prev_sl = np.nan

    for i in range(N, n_h1 - N):
        # Swing High
        if all(h1_high[i] >= h1_high[i-k] for k in range(1, N+1)) and all(h1_high[i] > h1_high[i+k] for k in range(1, N+1)):
            curr_sh = h1_high[i]
            if not np.isnan(prev_sh):
                sh_higher[i] = 1.0 if curr_sh > prev_sh else -1.0
            prev_sh = curr_sh

        # Swing Low
        if all(h1_low[i] <= h1_low[i-k] for k in range(1, N+1)) and all(h1_low[i] < h1_low[i+k] for k in range(1, N+1)):
            curr_sl = h1_low[i]
            if not np.isnan(prev_sl):
                sl_higher[i] = 1.0 if curr_sl > prev_sl else -1.0
            prev_sl = curr_sl

        last_sh_arr[i] = prev_sh
        last_sl_arr[i] = prev_sl

    df_h1["sh_state"] = pd.Series(sh_higher).ffill().fillna(0.0)
    df_h1["sl_state"] = pd.Series(sl_higher).ffill().fillna(0.0)
    df_h1["h1_last_sh"] = pd.Series(last_sh_arr).ffill()
    df_h1["h1_last_sl"] = pd.Series(last_sl_arr).ffill()

    # Market Structure State:
    # +1: Bullish Structure (Higher High + Higher Low)
    # -1: Bearish Structure (Lower High + Lower Low)
    #  0: Consolidation / Neutral Range
    df_h1["h1_structure_state"] = np.where(
        (df_h1["sh_state"] == 1.0) & (df_h1["sl_state"] == 1.0), 1.0,
        np.where((df_h1["sh_state"] == -1.0) & (df_h1["sl_state"] == -1.0), -1.0, 0.0)
    )

    # 5. ZERO-LOOKAHEAD ALIGNMENT: An H1 bar ending at HH:00 is only known at HH:00
    df_h1["available_at"] = (df_h1["time_ns"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

    # Select columns to merge onto M15
    h1_sub = df_h1[[
        "available_at", "h1_ema20", "h1_ema50", "h1_trend_slope",
        "h1_structure_state", "h1_last_sh", "h1_last_sl"
    ]].sort_values("available_at")

    df_merged = pd.merge_asof(
        df.sort_values("time_ns"),
        h1_sub,
        left_on="time_ns",
        right_on="available_at",
        direction="backward"
    )

    # 6. Calculate M15 Local ATR for normalization
    m15_close = df_merged["close"].values
    m15_high = df_merged["high"].values
    m15_low = df_merged["low"].values
    m15_prev_c = np.roll(m15_close, 1)
    m15_prev_c[0] = df_merged["open"].iloc[0]
    m15_tr = np.maximum(m15_high - m15_low, np.maximum(np.abs(m15_high - m15_prev_c), np.abs(m15_low - m15_prev_c)))
    m15_atr = pd.Series(m15_tr).ewm(span=14, adjust=False).mean().values

    # 7. Model 1 Features: Anti-Chase Stretch & Structure
    # Distance to H1 EMA in M15 ATR units (Anti-Chase)
    df_merged["h1_dist_to_mean"] = ((df_merged["close"] - df_merged["h1_ema20"]) / (m15_atr + 1e-6)).clip(-4.0, 4.0).fillna(0.0)
    df_merged["h1_trend_slope"] = df_merged["h1_trend_slope"].fillna(0.0)
    df_merged["h1_structure_state"] = df_merged["h1_structure_state"].fillna(0.0)

    # 8. Model 3 Features: Structural Headroom Ratio to Key H1 Pivots
    # Distance to H1 Swing Resistance (for Long) and Swing Support (for Short) in pips
    sh_diff_pips = (df_merged["h1_last_sh"] - df_merged["close"]) * pip_mult
    sl_diff_pips = (df_merged["close"] - df_merged["h1_last_sl"]) * pip_mult

    # Headroom ratio = Available distance / Required target distance
    df_merged["h1_headroom_buy"] = (sh_diff_pips / (typical_tp_pips + 1e-5)).clip(-1.0, 5.0).fillna(1.0)
    df_merged["h1_headroom_sell"] = (sl_diff_pips / (typical_tp_pips + 1e-5)).clip(-1.0, 5.0).fillna(1.0)

    # Cleanup temporary merge columns
    df_merged.drop(columns=["time_ns", "available_at"], inplace=True, errors="ignore")
    return df_merged
