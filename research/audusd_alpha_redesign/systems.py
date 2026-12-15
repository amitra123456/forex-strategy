"""
Alternative Trading System Architectures for AUD/USD (ANT_FOREX Research)
Implements:
1. System A: Structural Asian Range Liquidity Sweep & London Expansion
2. System B: Carter Volatility Squeeze-to-Expansion Breakout
3. System C: Antipodean Cointegration & Cross-Currency Triangular Dislocation
4. System D: Dual-Regime Trend Pullback & Volatility Expansion Switcher
Generates discrete signals (+1 Long, -1 Short, 0 Neutral) across bars.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd


def generate_asian_range_signals(df: pd.DataFrame) -> np.ndarray:
    """
    System A: Structural Asian Range Liquidity Sweep & London Expansion.
    Identifies liquidity grabs of the Asian Session (22:00-06:00 UTC) during London/NY open:
    - Sweep & Reverse: Price pokes outside Asian Range and rejects back inside with high wick ratio.
    - Clean Breakout: Strong momentum expansion out of Asian Range with volume confirmation.
    """
    n = len(df)
    signals = np.zeros(n, dtype=np.int32)

    close = df["close"].values
    open_p = df["open"].values
    high = df["high"].values
    low = df["low"].values
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values

    # Microstructure features
    dist_high_atr = df["dist_asian_high_atr"].values if "dist_asian_high_atr" in df.columns else np.zeros(n)
    dist_low_atr = df["dist_asian_low_atr"].values if "dist_asian_low_atr" in df.columns else np.zeros(n)
    lower_wick = df["candle_lower_wick"].values if "candle_lower_wick" in df.columns else np.zeros(n)
    upper_wick = df["candle_upper_wick"].values if "candle_upper_wick" in df.columns else np.zeros(n)
    body_ratio = df["candle_body_ratio"].values if "candle_body_ratio" in df.columns else np.zeros(n)
    rsi2 = df["rsi_2"].values if "rsi_2" in df.columns else np.full(n, 50.0)
    ema_bull = df["ema_stack_bull"].values if "ema_stack_bull" in df.columns else np.zeros(n)
    ema_bear = df["ema_stack_bear"].values if "ema_stack_bear" in df.columns else np.zeros(n)

    # Active window for sweeps: London Open & NY Morning (07:00 to 14:00 UTC)
    sweep_window = (hours >= 7) & (hours < 14)

    for i in range(1, n):
        if not sweep_window[i]:
            continue

        # 1. Bullish Asian Low Sweep & Rejection:
        # Prior bar or current bar poked below Asian Low, but closed back above it, with large lower wick or oversold RSI2
        if dist_low_atr[i] > -0.1 and dist_low_atr[i - 1] < -0.2:
            if lower_wick[i] > 0.35 or rsi2[i] < 30:
                signals[i] = 1

        # 2. Bearish Asian High Sweep & Rejection:
        # Prior bar poked above Asian High, but closed back below it, with large upper wick or overbought RSI2
        elif dist_high_atr[i] < 0.1 and dist_high_atr[i - 1] > 0.2:
            if upper_wick[i] > 0.35 or rsi2[i] > 70:
                signals[i] = -1

        # 3. High-Conviction Trend Breakout (Expansion):
        # Clean candle expansion outside the range in the direction of the moving average stack
        elif dist_high_atr[i] > 0.25 and body_ratio[i] > 0.55 and ema_bull[i] > 0:
            signals[i] = 1
        elif dist_low_atr[i] < -0.25 and body_ratio[i] > 0.55 and ema_bear[i] > 0:
            signals[i] = -1

    return signals


def generate_volatility_squeeze_signals(df: pd.DataFrame) -> np.ndarray:
    """
    System B: John Carter Volatility Squeeze-to-Expansion Breakout.
    Enters when Bollinger Bands break out of Keltner Channels after a prolonged squeeze,
    with momentum histogram acceleration.
    """
    n = len(df)
    signals = np.zeros(n, dtype=np.int32)

    is_squeeze = df["is_squeeze"].values if "is_squeeze" in df.columns else np.zeros(n)
    squeeze_dur = df["squeeze_duration"].values if "squeeze_duration" in df.columns else np.zeros(n)
    macd_diff = df["macd_hist_diff"].values if "macd_hist_diff" in df.columns else np.zeros(n)
    macd_hist = df["macd_hist_atr"].values if "macd_hist_atr" in df.columns else np.zeros(n)
    vol_ratio = df["vol_ratio"].values if "vol_ratio" in df.columns else np.ones(n)
    close = df["close"].values
    open_p = df["open"].values

    for i in range(2, n):
        # Squeeze firing condition: Squeeze was active for at least 3 bars, and just fired off (is_squeeze == 0)
        was_in_squeeze = (is_squeeze[i - 1] == 1 and squeeze_dur[i - 1] >= 2) or (is_squeeze[i - 2] == 1 and squeeze_dur[i - 2] >= 3)
        just_fired = is_squeeze[i] == 0

        if was_in_squeeze and just_fired and vol_ratio[i] > 1.05:
            # Bullish expansion
            if macd_hist[i] > 0 and macd_diff[i] > 0 and close[i] > open_p[i]:
                signals[i] = 1
            # Bearish expansion
            elif macd_hist[i] < 0 and macd_diff[i] < 0 and close[i] < open_p[i]:
                signals[i] = -1

    return signals


def generate_antipodean_stat_arb_signals(df: pd.DataFrame) -> np.ndarray:
    """
    System C: Antipodean Cointegration & Cross-Currency Triangular Dislocation.
    Trades AUD/USD based on abnormal divergence from NZD/USD and commodity momentum.
    """
    n = len(df)
    signals = np.zeros(n, dtype=np.int32)

    aud_nzd_div = df["aud_nzd_divergence_12"].values if "aud_nzd_divergence_12" in df.columns else np.zeros(n)
    aud_gold_div = df["aud_gold_divergence_12"].values if "aud_gold_divergence_12" in df.columns else np.zeros(n)
    rsi14 = df["rsi_14"].values if "rsi_14" in df.columns else np.full(n, 50.0)
    stoch_k = df["stoch_k"].values if "stoch_k" in df.columns else np.full(n, 50.0)

    # Compute rolling z-score of the AUD-NZD divergence
    div_s = pd.Series(aud_nzd_div)
    roll_mean = div_s.rolling(96, min_periods=20).mean()
    roll_std = div_s.rolling(96, min_periods=20).std().replace(0, 1e-6)
    z_score = ((div_s - roll_mean) / roll_std).values

    for i in range(1, n):
        # Oversold dislocation: AUD has severely lagged NZD (Z < -1.8) and RSI indicates oversold pullback
        if z_score[i] < -1.8 and rsi14[i] < 42 and stoch_k[i] < 30:
            signals[i] = 1
        # Overbought dislocation: AUD has severely outpaced NZD (Z > 1.8) and RSI indicates overbought
        elif z_score[i] > 1.8 and rsi14[i] > 58 and stoch_k[i] > 70:
            signals[i] = -1

    return signals


def generate_hybrid_regime_signals(df: pd.DataFrame) -> np.ndarray:
    """
    System D: Hybrid Multi-Regime Switcher.
    - Asian Session: Mean-Reversion off Donchian & Bollinger Bands.
    - London & NY Session: Trend Pullback Continuation.
    """
    n = len(df)
    signals = np.zeros(n, dtype=np.int32)

    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    close = df["close"].values
    open_p = df["open"].values

    rsi2 = df["rsi_2"].values if "rsi_2" in df.columns else np.full(n, 50.0)
    bb_pct_b = df["bb_pct_b"].values if "bb_pct_b" in df.columns else np.full(n, 0.5)
    donch20 = df["donchian_pos_20"].values if "donchian_pos_20" in df.columns else np.full(n, 0.5)
    dist_ema20 = df["dist_ema20_atr"].values if "dist_ema20_atr" in df.columns else np.zeros(n)
    ema_bull = df["ema_stack_bull"].values if "ema_stack_bull" in df.columns else np.zeros(n)
    ema_bear = df["ema_stack_bear"].values if "ema_stack_bear" in df.columns else np.zeros(n)
    atr_exp = df["atr_expansion"].values if "atr_expansion" in df.columns else np.ones(n)

    for i in range(1, n):
        hr = hours[i]

        # 1. Asian Session (22:00 to 06:00 UTC) Mean Reversion
        if (hr >= 22) or (hr < 6):
            if atr_exp[i] < 1.15:  # Low volatility regime
                if bb_pct_b[i] < 0.05 and rsi2[i] < 15 and close[i] > open_p[i]:
                    signals[i] = 1  # Buy extreme oversold dip
                elif bb_pct_b[i] > 0.95 and rsi2[i] > 85 and close[i] < open_p[i]:
                    signals[i] = -1  # Sell extreme overbought peak

        # 2. London & NY Session (07:00 to 16:00 UTC) Trend Continuation Pullback
        elif (hr >= 7) and (hr < 17):
            # Bullish trend pullback into EMA20
            if ema_bull[i] > 0 and -0.4 < dist_ema20[i] < 0.2 and rsi2[i] < 40 and close[i] > open_p[i]:
                signals[i] = 1
            # Bearish trend pullback into EMA20
            elif ema_bear[i] > 0 and -0.2 < dist_ema20[i] < 0.4 and rsi2[i] > 60 and close[i] < open_p[i]:
                signals[i] = -1

    return signals
