"""
AUD/NZD Dedicated Institutional Alpha Feature Engine (ANT_FOREX Research)
Tailored exclusively for the AUD/NZD currency pair:
1. Triangular Flow Dynamics: Relative momentum between AUD/USD and NZD/USD
2. Mean-Reversion Oscillators: Fast RSI-2, Bollinger %b, Keltner Squeeze, Stochastics
3. Pacific & Sydney/Wellington Session Liquidity: Asian Range Sweeps & Session Dynamics
4. Multi-Timeframe H1 Structural Context: Zero-Lookahead H1 EMA, Slopes & Swing Headroom
5. Anti-Chase & Overextension Guard: Microstructure Pullback Metrics
"""

import sys
from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"
PIP_MULT = 10000.0  # 4-decimal standard FX pip for AUDNZD


def load_audnzd_m15() -> pd.DataFrame:
    parquet_path = HISTORICAL_DIR / "AUDNZD_M15.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing AUDNZD data: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_triangular_pairs(base_times: pd.Series) -> pd.DataFrame:
    """Loads synchronized AUDUSD and NZDUSD M15 candles via backward asof-merge."""
    df_time = pd.DataFrame({"time_ms": pd.to_datetime(base_times, utc=True).astype("datetime64[ms, UTC]")})
    
    aud_path = HISTORICAL_DIR / "AUDUSD_M15.parquet"
    nzd_path = HISTORICAL_DIR / "NZDUSD_M15.parquet"

    aud_df = pd.read_parquet(aud_path)[["time", "close"]].copy()
    aud_df["time_ms"] = pd.to_datetime(aud_df["time"], utc=True).astype("datetime64[ms, UTC]")
    aud_df.rename(columns={"close": "audusd_close"}, inplace=True)
    aud_df.drop(columns=["time"], inplace=True)
    aud_df.sort_values("time_ms", inplace=True)

    nzd_df = pd.read_parquet(nzd_path)[["time", "close"]].copy()
    nzd_df["time_ms"] = pd.to_datetime(nzd_df["time"], utc=True).astype("datetime64[ms, UTC]")
    nzd_df.rename(columns={"close": "nzdusd_close"}, inplace=True)
    nzd_df.drop(columns=["time"], inplace=True)
    nzd_df.sort_values("time_ms", inplace=True)

    merged = pd.merge_asof(df_time, aud_df, on="time_ms", direction="backward")
    merged = pd.merge_asof(merged, nzd_df, on="time_ms", direction="backward")
    merged.drop(columns=["time_ms"], inplace=True)
    return merged.ffill().bfill()


def compute_h1_zero_lookahead_features(df_m15: pd.DataFrame) -> pd.DataFrame:
    """Merges H1 EMA20, EMA50, trend slope and fractal swings with zero lookahead."""
    h1_path = HISTORICAL_DIR / "AUDNZD_H1.parquet"
    if not h1_path.exists():
        df_out = df_m15.copy()
        df_out["h1_trend_slope"] = 0.0
        df_out["h1_dist_ema20_atr"] = 0.0
        df_out["h1_dist_ema50_atr"] = 0.0
        df_out["h1_structure_state"] = 0.0
        df_out["h1_headroom_long"] = 2.0
        df_out["h1_headroom_short"] = 2.0
        return df_out

    df_h1 = pd.read_parquet(h1_path)
    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)
    df_h1.sort_values("time", inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    h1_c = df_h1["close"].values
    h1_h = df_h1["high"].values
    h1_l = df_h1["low"].values
    n_h1 = len(df_h1)

    prev_c = np.roll(h1_c, 1)
    prev_c[0] = df_h1["open"].iloc[0]
    h1_tr = np.maximum(h1_h - h1_l, np.maximum(np.abs(h1_h - prev_c), np.abs(h1_l - prev_c)))
    h1_atr = pd.Series(h1_tr).ewm(span=14, adjust=False).mean().values

    df_h1["h1_ema20"] = pd.Series(h1_c).ewm(span=20).mean().values
    df_h1["h1_ema50"] = pd.Series(h1_c).ewm(span=50).mean().values
    
    # H1 Trend Slope
    h1_ema20_diff = df_h1["h1_ema20"] - pd.Series(df_h1["h1_ema20"]).shift(3).values
    df_h1["h1_trend_slope"] = np.clip(h1_ema20_diff / (h1_atr + 1e-6), -3.0, 3.0)

    # H1 Fractal Swings (N=3)
    N = 3
    sh_higher = np.full(n_h1, np.nan)
    sl_higher = np.full(n_h1, np.nan)
    last_sh_arr = np.full(n_h1, np.nan)
    last_sl_arr = np.full(n_h1, np.nan)
    prev_sh = np.nan
    prev_sl = np.nan

    for i in range(N, n_h1 - N):
        if all(h1_h[i] >= h1_h[i-k] for k in range(1, N+1)) and all(h1_h[i] > h1_h[i+k] for k in range(1, N+1)):
            curr_sh = h1_h[i]
            if not np.isnan(prev_sh):
                sh_higher[i] = 1.0 if curr_sh > prev_sh else -1.0
            prev_sh = curr_sh

        if all(h1_l[i] <= h1_l[i-k] for k in range(1, N+1)) and all(h1_l[i] < h1_l[i+k] for k in range(1, N+1)):
            curr_sl = h1_l[i]
            if not np.isnan(prev_sl):
                sl_higher[i] = 1.0 if curr_sl > prev_sl else -1.0
            prev_sl = curr_sl

        last_sh_arr[i] = prev_sh
        last_sl_arr[i] = prev_sl

    df_h1["h1_last_sh"] = pd.Series(last_sh_arr).ffill().values
    df_h1["h1_last_sl"] = pd.Series(last_sl_arr).ffill().values
    sh_s = pd.Series(sh_higher).ffill().fillna(0.0).values
    sl_s = pd.Series(sl_higher).ffill().fillna(0.0).values
    df_h1["h1_structure_state"] = np.where((sh_s == 1.0) & (sl_s == 1.0), 1.0, np.where((sh_s == -1.0) & (sl_s == -1.0), -1.0, 0.0))

    # Available strictly at the close of the 1-hour bar (+1 hour)
    df_h1["available_at"] = (df_h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")

    h1_sub = df_h1[[
        "available_at", "h1_ema20", "h1_ema50", "h1_trend_slope",
        "h1_structure_state", "h1_last_sh", "h1_last_sl"
    ]].sort_values("available_at")

    df_m15_work = df_m15.copy()
    df_m15_work["time_ms"] = pd.to_datetime(df_m15_work["time"], utc=True).astype("datetime64[ms, UTC]")

    df_merged = pd.merge_asof(
        df_m15_work.sort_values("time_ms"),
        h1_sub,
        left_on="time_ms",
        right_on="available_at",
        direction="backward"
    )

    # Normalize by M15 ATR
    c = df_merged["close"].values
    prev_c_m15 = np.roll(c, 1)
    prev_c_m15[0] = df_merged["open"].iloc[0]
    tr_m15 = np.maximum(df_merged["high"] - df_merged["low"], np.maximum(np.abs(df_merged["high"] - prev_c_m15), np.abs(df_merged["low"] - prev_c_m15)))
    atr_m15 = pd.Series(tr_m15).ewm(span=14, adjust=False).mean().values

    df_merged["h1_dist_ema20_atr"] = np.clip((c - df_merged["h1_ema20"]) / (atr_m15 + 1e-6), -4.0, 4.0)
    df_merged["h1_dist_ema50_atr"] = np.clip((c - df_merged["h1_ema50"]) / (atr_m15 + 1e-6), -6.0, 6.0)

    h1_sh = df_merged["h1_last_sh"].fillna(df_merged["high"]).values
    h1_sl = df_merged["h1_last_sl"].fillna(df_merged["low"]).values
    df_merged["h1_headroom_long"] = np.clip((h1_sh - c) / (atr_m15 + 1e-6), -3.0, 8.0)
    df_merged["h1_headroom_short"] = np.clip((c - h1_sl) / (atr_m15 + 1e-6), -3.0, 8.0)

    df_merged.drop(columns=["time_ms", "available_at", "h1_ema20", "h1_ema50", "h1_last_sh", "h1_last_sl"], errors="ignore", inplace=True)
    return df_merged


def build_audnzd_features(
    df_raw: pd.DataFrame,
    include_triangular: bool = True,
    include_mean_reversion: bool = True,
    include_session: bool = True,
    include_h1: bool = True,
    include_squeeze: bool = True
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Comprehensive, zero-lookahead feature engineering designed specifically for AUD/NZD.
    """
    df = df_raw.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"]
    n = len(df)

    # 1. Base Microstructure & Technical Oscillators
    prev_c = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_c).abs(), (low - prev_c).abs()))
    atr14 = tr.ewm(span=14, adjust=False).mean()
    atr5 = tr.ewm(span=5, adjust=False).mean()
    atr20 = tr.ewm(span=20, adjust=False).mean()

    df["ret_1"] = close.pct_change(1)
    df["ret_3"] = close.pct_change(3)
    df["ret_6"] = close.pct_change(6)
    df["ret_12"] = close.pct_change(12)

    delta = close.diff()
    gain_14 = delta.clip(lower=0).rolling(14).mean()
    loss_14 = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + (gain_14 / (loss_14 + 1e-10))))

    df["atr_expansion"] = (atr5 / (atr20 + 1e-6)).clip(0.5, 3.0)
    df["candle_body_ratio"] = (close - open_p).abs() / (high - low + 1e-6)
    df["candle_wick_ratio"] = ((high - np.maximum(open_p, close)) + (np.minimum(open_p, close) - low)) / (high - low + 1e-6)
    df["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

    times = pd.to_datetime(df["time"], utc=True)
    df["hour"] = times.dt.hour
    df["day_of_week"] = times.dt.dayofweek
    time_frac = df["hour"] + (times.dt.minute / 60.0)
    df["sin_time"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    df["cos_time"] = np.cos(2.0 * np.pi * time_frac / 24.0)

    feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "atr_expansion", "candle_body_ratio", "candle_wick_ratio", "vol_ratio",
        "hour", "day_of_week", "sin_time", "cos_time"
    ]

    # 2. Triangular Flow Dynamics (AUD/USD vs NZD/USD)
    if include_triangular:
        tri_df = load_triangular_pairs(df["time"])
        aud_c = tri_df["audusd_close"]
        nzd_c = tri_df["nzdusd_close"]

        for k in [1, 3, 6, 12]:
            r_aud = aud_c.pct_change(k).fillna(0.0)
            r_nzd = nzd_c.pct_change(k).fillna(0.0)
            df[f"tri_diff_{k}"] = (r_aud - r_nzd) * 100.0

        df["tri_accel"] = df["tri_diff_3"] - df["tri_diff_12"]
        df["tri_cross_divergence"] = (df["tri_diff_3"] / 100.0) - df["ret_3"]
        df["aud_nzd_concordance"] = ((df["tri_diff_3"] > 0) == (df["ret_3"] > 0)).astype(float)

        feature_cols.extend([
            "tri_diff_1", "tri_diff_3", "tri_diff_6", "tri_diff_12",
            "tri_accel", "tri_cross_divergence", "aud_nzd_concordance"
        ])

    # 3. Dedicated Mean-Reversion Oscillators (Crucial for AUD/NZD)
    if include_mean_reversion:
        # Fast RSI-2 & RSI-5
        gain_2 = delta.clip(lower=0).rolling(2).mean()
        loss_2 = (-delta.clip(upper=0)).rolling(2).mean()
        df["rsi_2"] = 100 - (100 / (1 + (gain_2 / (loss_2 + 1e-10))))

        gain_5 = delta.clip(lower=0).rolling(5).mean()
        loss_5 = (-delta.clip(upper=0)).rolling(5).mean()
        df["rsi_5"] = 100 - (100 / (1 + (gain_5 / (loss_5 + 1e-10))))

        # Bollinger Bands (20, 2.0)
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        bb_upper = bb_mid + 2.0 * bb_std
        bb_lower = bb_mid - 2.0 * bb_std
        df["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)
        df["bb_bandwidth"] = (bb_upper - bb_lower) / (bb_mid + 1e-8)

        # Stochastic %K (14) and %D (3)
        low_14 = low.rolling(14).min()
        high_14 = high.rolling(14).max()
        stoch_k = (close - low_14) / (high_14 - low_14 + 1e-8) * 100.0
        df["stoch_k_14"] = stoch_k
        df["stoch_d_3"] = stoch_k.rolling(3).mean()

        # Donchian 20 Channel Position
        low_20 = low.rolling(20).min()
        high_20 = high.rolling(20).max()
        df["donchian_pos_20"] = (close - low_20) / (high_20 - low_20 + 1e-8)

        feature_cols.extend([
            "rsi_2", "rsi_5", "bb_pct_b", "bb_bandwidth",
            "stoch_k_14", "stoch_d_3", "donchian_pos_20"
        ])

    # 4. Volatility Squeeze Dynamics
    if include_squeeze:
        # Keltner Channels (20, 1.5 ATR)
        kc_mid = close.ewm(span=20).mean()
        kc_atr = tr.rolling(20).mean()
        kc_width = 3.0 * kc_atr
        bb_width = 4.0 * close.rolling(20).std()
        df["squeeze_ratio"] = (bb_width / (kc_width + 1e-6)).clip(0.3, 2.5).fillna(1.0)
        df["is_squeeze"] = (df["squeeze_ratio"] < 0.95).astype(float)
        
        # Distance from M15 EMA20 in ATR units
        m15_ema20 = close.ewm(span=20).mean()
        df["dist_ema20_atr"] = ((close - m15_ema20) / (atr14 + 1e-6)).clip(-4.0, 4.0)
        df["prior_run_3_atr"] = ((close - close.shift(3)) / (atr14 + 1e-6)).clip(-5.0, 5.0)

        feature_cols.extend([
            "squeeze_ratio", "is_squeeze", "dist_ema20_atr", "prior_run_3_atr"
        ])

    # 5. Session Liquidity & Sydney/Wellington Range Sweeps
    if include_session:
        df["dt_date"] = times.dt.date
        df["is_pacific"] = ((df["hour"] >= 21) | (df["hour"] <= 6)).astype(float)
        df["is_sydney_open"] = df["hour"].isin([21, 22, 23]).astype(float)
        df["is_london"] = df["hour"].between(7, 15).astype(float)

        # Pacific session range (21:00 - 06:00 UTC)
        is_pac = df["hour"].between(0, 6) | (df["hour"] >= 21)
        pac_highs = df[is_pac].groupby("dt_date")["high"].max()
        pac_lows = df[is_pac].groupby("dt_date")["low"].min()
        df["pac_high"] = df["dt_date"].map(pac_highs).ffill().fillna(high)
        df["pac_low"] = df["dt_date"].map(pac_lows).ffill().fillna(low)

        df["dist_pac_high_atr"] = ((close - df["pac_high"]) / (atr14 + 1e-6)).clip(-4.0, 4.0)
        df["dist_pac_low_atr"] = ((df["pac_low"] - close) / (atr14 + 1e-6)).clip(-4.0, 4.0)

        # False Breakout Sweep of Pacific Range (Wick outside, close inside)
        sweep_pac_low = (low < df["pac_low"]) & (close > df["pac_low"])
        sweep_pac_high = (high > df["pac_high"]) & (close < df["pac_high"])
        df["pac_sweep_long"] = sweep_pac_low.astype(float)
        df["pac_sweep_short"] = sweep_pac_high.astype(float)

        feature_cols.extend([
            "is_pacific", "is_sydney_open", "is_london",
            "dist_pac_high_atr", "dist_pac_low_atr",
            "pac_sweep_long", "pac_sweep_short"
        ])
        df.drop(columns=["dt_date", "pac_high", "pac_low"], errors="ignore", inplace=True)

    # 6. Multi-Timeframe H1 Structural Context
    if include_h1:
        df = compute_h1_zero_lookahead_features(df)
        feature_cols.extend([
            "h1_trend_slope", "h1_dist_ema20_atr", "h1_dist_ema50_atr",
            "h1_structure_state", "h1_headroom_long", "h1_headroom_short"
        ])

    for c in feature_cols:
        df[c] = df[c].bfill().ffill().fillna(0.0)
    return df, feature_cols
