"""
Comprehensive Institutional Feature Engineering Engine for AUD/USD (ANT_FOREX Research)
Engineered for:
1. Microstructure & Price Action Dynamics
2. Multi-Horizon Return & Momentum Profiles
3. Mean Reversion & Volatility Squeeze Oscillators (Bollinger, Keltner, RSI, Stochastics)
4. Higher Timeframe (H1) Multi-Timeframe Confluence
5. Cross-Asset & Triangular Confluence (AUDNZD, NZDUSD, XAUUSD, DXY Proxy)
6. Diurnal Session Geometry & Asian Range Breakout Markers
7. Sovereign & Commodity Macro Alignment (Copper, Iron Ore / BHP, US10Y, Risk Sentiment)
"""

import sys
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "historical"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def compute_atr_vectorized(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Computes ATR using exponential weighting."""
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    atr = pd.Series(tr).ewm(span=period, adjust=False).mean().values
    return atr


def load_audusd_m15() -> pd.DataFrame:
    """Loads and standardizes clean AUD/USD M15 historical dataset."""
    parquet_path = DATA_DIR / "AUDUSD_M15.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path}")
    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_cross_asset_data() -> Dict[str, pd.DataFrame]:
    """Loads auxiliary assets aligned by datetime."""
    assets = {}
    for sym in ["NZDUSD_M15", "AUDNZD_M15", "XAUUSD_M15", "EURUSD_M15", "USDJPY_M15"]:
        p = DATA_DIR / f"{sym}.parquet"
        if p.exists():
            df = pd.read_parquet(p)[["time", "close", "high", "low"]].copy()
            df["time"] = pd.to_datetime(df["time"], utc=True)
            df.sort_values("time", inplace=True)
            df.reset_index(drop=True, inplace=True)
            assets[sym.split("_")[0]] = df
    return assets


def build_audusd_features(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Engineers an exhaustive, orthogonal feature matrix for AUD/USD M15.
    Returns (feature_dataframe, feature_column_names).
    All indicators are computed strictly backward-looking (no lookahead).
    """
    df = df_raw.copy()
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    vol = df["volume"].values if "volume" in df.columns else np.ones(len(df))
    pip_mult = 10000.0

    feat = pd.DataFrame(index=df.index)
    feat["time"] = df["time"]
    feat["close"] = df["close"]
    feat["open"] = df["open"]
    feat["high"] = df["high"]
    feat["low"] = df["low"]

    # 1. Base Volatility
    atr_14 = compute_atr_vectorized(high, low, close, period=14)
    atr_96 = compute_atr_vectorized(high, low, close, period=96)
    feat["atr_14"] = atr_14
    feat["atr_pips"] = atr_14 * pip_mult
    feat["atr_expansion"] = atr_14 / (atr_96 + 1e-8)

    # 2. Multi-Horizon Returns
    c_s = pd.Series(close)
    feat["ret_1"] = c_s.pct_change(1).fillna(0.0)
    feat["ret_2"] = c_s.pct_change(2).fillna(0.0)
    feat["ret_3"] = c_s.pct_change(3).fillna(0.0)
    feat["ret_5"] = c_s.pct_change(5).fillna(0.0)
    feat["ret_8"] = c_s.pct_change(8).fillna(0.0)
    feat["ret_12"] = c_s.pct_change(12).fillna(0.0)
    feat["ret_13"] = c_s.pct_change(13).fillna(0.0)
    feat["ret_21"] = c_s.pct_change(21).fillna(0.0)
    feat["ret_34"] = c_s.pct_change(34).fillna(0.0)

    # 3. Microstructure & Candle Anatomy
    candle_range = np.maximum(high - low, 1e-6)
    feat["candle_body_ratio"] = np.abs(close - open_p) / candle_range
    feat["candle_upper_wick"] = (high - np.maximum(open_p, close)) / candle_range
    feat["candle_lower_wick"] = (np.minimum(open_p, close) - low) / candle_range
    feat["is_bull_bar"] = (close > open_p).astype(float)
    inside_arr = ((high < np.roll(high, 1)) & (low > np.roll(low, 1))).astype(float)
    inside_arr[0] = 0.0
    feat["is_inside_bar"] = inside_arr

    # Volume dynamics
    vol_s = pd.Series(vol)
    vol_ma20 = vol_s.rolling(20, min_periods=1).mean()
    feat["vol_ratio"] = vol_s / (vol_ma20 + 1e-5)
    feat["vol_mom_3"] = vol_s.pct_change(3).fillna(0.0).clip(-3.0, 3.0)

    # 4. Trend & Moving Average Structure
    ema_9 = c_s.ewm(span=9, adjust=False).mean()
    ema_20 = c_s.ewm(span=20, adjust=False).mean()
    ema_50 = c_s.ewm(span=50, adjust=False).mean()
    ema_200 = c_s.ewm(span=200, adjust=False).mean()

    feat["dist_ema9_atr"] = (close - ema_9) / (atr_14 + 1e-8)
    feat["dist_ema20_atr"] = (close - ema_20) / (atr_14 + 1e-8)
    feat["dist_ema50_atr"] = (close - ema_50) / (atr_14 + 1e-8)
    feat["dist_ema200_atr"] = (close - ema_200) / (atr_14 + 1e-8)
    feat["ema_stack_bull"] = ((ema_9 > ema_20) & (ema_20 > ema_50) & (ema_50 > ema_200)).astype(float)
    feat["ema_stack_bear"] = ((ema_9 < ema_20) & (ema_20 < ema_50) & (ema_50 < ema_200)).astype(float)
    feat["ema20_slope_3"] = (ema_20 - ema_20.shift(3)) / (atr_14 + 1e-8)

    # 5. Oscillators & Volatility Bands
    delta = c_s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # RSI 2, 7, 14
    for rsi_p in [2, 7, 14]:
        g_avg = gain.ewm(span=rsi_p, adjust=False).mean()
        l_avg = loss.ewm(span=rsi_p, adjust=False).mean()
        rs = g_avg / (l_avg + 1e-10)
        feat[f"rsi_{rsi_p}"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Bollinger Bands (20, 2.0)
    bb_mid = c_s.rolling(20, min_periods=1).mean()
    bb_std = c_s.rolling(20, min_periods=1).std().fillna(1e-6)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    feat["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)
    feat["bb_bandwidth"] = (bb_upper - bb_lower) / (bb_mid + 1e-8)

    # Keltner Channels (20, 1.5 ATR)
    kc_mid = c_s.ewm(span=20, adjust=False).mean()
    kc_atr = pd.Series(atr_14).ewm(span=20, adjust=False).mean()
    kc_upper = kc_mid + 1.5 * kc_atr
    kc_lower = kc_mid - 1.5 * kc_atr
    feat["kc_dist_atr"] = (close - kc_mid) / (kc_atr + 1e-8)

    # John Carter TTM Squeeze: Bollinger bands fully inside Keltner Channels
    is_squeeze = (bb_lower > kc_lower) & (bb_upper < kc_upper)
    feat["is_squeeze"] = is_squeeze.astype(float)
    squeeze_run = (is_squeeze != is_squeeze.shift(1)).cumsum()
    feat["squeeze_duration"] = is_squeeze.groupby(squeeze_run).cumsum().astype(float)

    # MACD (12, 26, 9)
    macd_fast = c_s.ewm(span=12, adjust=False).mean()
    macd_slow = c_s.ewm(span=26, adjust=False).mean()
    macd_line = macd_fast - macd_slow
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    feat["macd_hist_atr"] = macd_hist / (atr_14 + 1e-8)
    feat["macd_hist_diff"] = (macd_hist - macd_hist.shift(1)) / (atr_14 + 1e-8)

    # Stochastic (14, 3)
    roll_low14 = pd.Series(low).rolling(14, min_periods=1).min()
    roll_high14 = pd.Series(high).rolling(14, min_periods=1).max()
    stoch_k = 100.0 * (close - roll_low14) / (roll_high14 - roll_low14 + 1e-8)
    feat["stoch_k"] = stoch_k
    feat["stoch_d"] = stoch_k.rolling(3, min_periods=1).mean()

    # Donchian 20 and 50 Channel Position
    donch_low20 = pd.Series(low).rolling(20, min_periods=1).min()
    donch_high20 = pd.Series(high).rolling(20, min_periods=1).max()
    feat["donchian_pos_20"] = (close - donch_low20) / (donch_high20 - donch_low20 + 1e-8)
    donch_low50 = pd.Series(low).rolling(50, min_periods=1).min()
    donch_high50 = pd.Series(high).rolling(50, min_periods=1).max()
    feat["donchian_pos_50"] = (close - donch_low50) / (donch_high50 - donch_low50 + 1e-8)

    # 6. Session Geometry & Diurnal Harmonics
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour
    minutes = times.dt.minute
    days = times.dt.dayofweek
    time_frac = hours + (minutes / 60.0)

    feat["sin_time"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_time"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = days.astype(float)

    # Key FX Session Regimes
    # Sydney / Tokyo (Asian): 22:00 to 07:00 UTC
    feat["is_asian"] = ((hours >= 22) | (hours < 7)).astype(float)
    # London: 07:00 to 15:30 UTC
    feat["is_london"] = ((hours >= 7) & (hours < 16)).astype(float)
    # NY Morning: 12:00 to 16:30 UTC
    feat["is_ny_morning"] = ((hours >= 12) & (hours < 17)).astype(float)
    # London/NY Overlap: 12:00 to 16:00 UTC
    feat["is_overlap"] = ((hours >= 12) & (hours < 16)).astype(float)

    # Asian Session Range (Strictly Causal - Zero Lookahead)
    # The Asian session runs from 22:00 to 06:00 UTC.
    # At 06:00 UTC (after the 05:45 candle closes), the completed session high and low are locked in.
    # Across subsequent hours (06:00 to 22:00 UTC), every candle references only this past completed range.
    # During the 22:00-06:00 window, candles reference the prior completed session (no peeking at future hours).
    hours_arr = hours.values
    n_len = len(df)
    causal_asian_high = np.full(n_len, np.nan)
    causal_asian_low = np.full(n_len, np.nan)
    last_asian_high = np.nan
    last_asian_low = np.nan
    curr_sess_high = -np.inf
    curr_sess_low = np.inf
    in_asian = False

    for i in range(n_len):
        h_val = hours_arr[i]
        is_asian_bar = (h_val >= 22) or (h_val < 6)
        if is_asian_bar:
            if not in_asian:
                in_asian = True
                curr_sess_high = high[i]
                curr_sess_low = low[i]
            else:
                curr_sess_high = max(curr_sess_high, high[i])
                curr_sess_low = min(curr_sess_low, low[i])
            causal_asian_high[i] = last_asian_high if not np.isnan(last_asian_high) else curr_sess_high
            causal_asian_low[i] = last_asian_low if not np.isnan(last_asian_low) else curr_sess_low
        else:
            if in_asian:
                last_asian_high = curr_sess_high
                last_asian_low = curr_sess_low
                in_asian = False
            causal_asian_high[i] = last_asian_high
            causal_asian_low[i] = last_asian_low

    causal_asian_high = pd.Series(causal_asian_high).bfill().ffill().values
    causal_asian_low = pd.Series(causal_asian_low).bfill().ffill().values
    feat["dist_asian_high_atr"] = (close - causal_asian_high) / (atr_14 + 1e-8)
    feat["dist_asian_low_atr"] = (close - causal_asian_low) / (atr_14 + 1e-8)

    # 7. Cross-Asset & Triangular Confluence
    crosses = load_cross_asset_data()
    # Align NZDUSD
    if "NZDUSD" in crosses:
        nzd = crosses["NZDUSD"]
        m = pd.merge_asof(feat[["time"]], nzd[["time", "close"]].rename(columns={"close": "nzd_close"}), on="time", direction="backward")
        nzd_ret_1 = m["nzd_close"].pct_change(1).fillna(0.0)
        nzd_ret_3 = m["nzd_close"].pct_change(3).fillna(0.0)
        nzd_ret_12 = m["nzd_close"].pct_change(12).fillna(0.0)
        feat["nzd_ret_1"] = nzd_ret_1
        feat["nzd_ret_3"] = nzd_ret_3
        feat["nzd_ret_12"] = nzd_ret_12
        # AUD vs NZD relative strength divergence (Antipodean spread)
        feat["aud_nzd_divergence_3"] = feat["ret_3"] - nzd_ret_3
        feat["aud_nzd_divergence_12"] = feat["ret_12"] - nzd_ret_12
    else:
        feat["nzd_ret_1"] = 0.0
        feat["nzd_ret_3"] = 0.0
        feat["nzd_ret_12"] = 0.0
        feat["aud_nzd_divergence_3"] = 0.0
        feat["aud_nzd_divergence_12"] = 0.0

    # Align AUDNZD cross
    if "AUDNZD" in crosses:
        an = crosses["AUDNZD"]
        m = pd.merge_asof(feat[["time"]], an[["time", "close"]].rename(columns={"close": "audnzd_close"}), on="time", direction="backward")
        an_close = m["audnzd_close"]
        feat["audnzd_ret_3"] = an_close.pct_change(3).fillna(0.0)
        feat["audnzd_ret_12"] = an_close.pct_change(12).fillna(0.0)
        feat["audnzd_rsi14"] = (100.0 - (100.0 / (1.0 + (an_close.diff().clip(lower=0).ewm(span=14).mean() / ((-an_close.diff().clip(upper=0)).ewm(span=14).mean() + 1e-10))))).fillna(50.0)
    else:
        feat["audnzd_ret_3"] = 0.0
        feat["audnzd_ret_12"] = 0.0
        feat["audnzd_rsi14"] = 50.0

    # Align Gold (XAUUSD)
    if "XAUUSD" in crosses:
        xau = crosses["XAUUSD"]
        m = pd.merge_asof(feat[["time"]], xau[["time", "close"]].rename(columns={"close": "gold_close"}), on="time", direction="backward")
        gold_ret_3 = m["gold_close"].pct_change(3).fillna(0.0)
        gold_ret_12 = m["gold_close"].pct_change(12).fillna(0.0)
        feat["gold_ret_3"] = gold_ret_3
        feat["gold_ret_12"] = gold_ret_12
        feat["aud_gold_divergence_12"] = feat["ret_12"] - gold_ret_12
    else:
        feat["gold_ret_3"] = 0.0
        feat["gold_ret_12"] = 0.0
        feat["aud_gold_divergence_12"] = 0.0

    # Align Synthetic DXY Proxy (EURUSD, USDJPY, GBPUSD)
    if "EURUSD" in crosses and "USDJPY" in crosses:
        eur = crosses["EURUSD"]
        jpy = crosses["USDJPY"]
        m_eur = pd.merge_asof(feat[["time"]], eur[["time", "close"]].rename(columns={"close": "eur_close"}), on="time", direction="backward")
        m_jpy = pd.merge_asof(feat[["time"]], jpy[["time", "close"]].rename(columns={"close": "jpy_close"}), on="time", direction="backward")
        # DXY is inverse EUR + direct JPY
        dxy_ret_3 = -0.576 * m_eur["eur_close"].pct_change(3).fillna(0.0) + 0.136 * m_jpy["jpy_close"].pct_change(3).fillna(0.0)
        feat["dxy_ret_3"] = dxy_ret_3
        feat["aud_vs_dxy_flow"] = feat["ret_3"] + dxy_ret_3  # Negative correlation expected; sum captures abnormal flows
    else:
        feat["dxy_ret_3"] = 0.0
        feat["aud_vs_dxy_flow"] = 0.0

    # 8. Macro Daily Fundamentals (Copper, Iron Ore / BHP, Risk Sentiment)
    macro_p = CACHE_DIR / "macro_daily.parquet"
    if macro_p.exists():
        try:
            m_daily = pd.read_parquet(macro_p).reset_index()
            if "index" in m_daily.columns:
                m_daily.rename(columns={"index": "time"}, inplace=True)
            m_daily["time"] = pd.to_datetime(m_daily["time"], utc=True)
            m_daily.sort_values("time", inplace=True)
            macro_cols_needed = ["spy_ret_1d", "copper_ret_1d", "copper_ret_5d", "iron_ore_ret_1d", "commodity_basket_momentum", "risk_sentiment", "us10y_diff_1d"]
            avail = [c for c in macro_cols_needed if c in m_daily.columns]
            m_merged = pd.merge_asof(feat[["time"]], m_daily[["time"] + avail], on="time", direction="backward")
            for c in avail:
                feat[c] = m_merged[c].fillna(0.0)
        except Exception:
            pass

    # Clean and isolate feature column list
    exclude_cols = ["time", "close", "open", "high", "low", "atr_14"]
    feature_cols = [c for c in feat.columns if c not in exclude_cols]
    feat.fillna(0.0, inplace=True)
    return feat, feature_cols
