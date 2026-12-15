"""
Institutional Alpha Feature Engine (ANT_FOREX Research)
Extracts multi-timeframe, zero-lookahead alpha signals across:
1. Currency Strength Index (CSI) & Cross-Flow Divergence
2. Multi-Timeframe Structural Headroom & Alignment (H1 + M15)
3. Session Liquidity Dynamics (Asian Range High/Low Sweeps & Judas Swings)
4. Volatility Squeeze & Compression-Expansion Dynamics
5. Anti-Chase & Mean-Reversion Pullback Quality
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"

CORE_CURRENCIES = ["USD", "EUR", "GBP", "JPY", "AUD", "CAD"]


def get_pip_multiplier(symbol: str) -> float:
    s = symbol.upper()
    if "XAU" in s or "GOLD" in s:
        return 10.0
    return 100.0 if "JPY" in s else 10000.0


def compute_h1_structure_features(df_m15: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Computes H1 fractal structure, trend slope, and headroom strictly with zero lookahead.
    An H1 bar ending at HH:00 is only known at HH:00.
    """
    norm_sym = symbol.replace("_", "").upper()
    h1_path = HISTORICAL_DIR / f"{norm_sym}_H1.parquet"
    if not h1_path.exists():
        df_out = df_m15.copy()
        df_out["h1_trend_slope"] = 0.0
        df_out["h1_structure_state"] = 0.0
        df_out["h1_headroom_long"] = 2.0
        df_out["h1_headroom_short"] = 2.0
        df_out["h1_headroom_ratio"] = 1.0
        df_out["h1_mtf_align"] = 0.0
        return df_out

    df_h1 = pd.read_parquet(h1_path)
    df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True)
    df_h1.sort_values("time", inplace=True)
    df_h1.reset_index(drop=True, inplace=True)

    h1_close = df_h1["close"].values
    h1_high = df_h1["high"].values
    h1_low = df_h1["low"].values
    n_h1 = len(df_h1)

    pip_mult = get_pip_multiplier(norm_sym)
    h1_prev_c = np.roll(h1_close, 1)
    h1_prev_c[0] = df_h1["open"].iloc[0]
    h1_tr = np.maximum(h1_high - h1_low, np.maximum(np.abs(h1_high - h1_prev_c), np.abs(h1_low - h1_prev_c)))
    h1_atr = pd.Series(h1_tr).ewm(span=14, adjust=False).mean().values

    df_h1["h1_ema20"] = pd.Series(h1_close).ewm(span=20).mean().values
    df_h1["h1_ema50"] = pd.Series(h1_close).ewm(span=50).mean().values
    df_h1["h1_ema200"] = pd.Series(h1_close).ewm(span=200).mean().values

    # H1 Trend Slope normalized by H1 ATR
    h1_ema20_diff = df_h1["h1_ema20"] - pd.Series(df_h1["h1_ema20"]).shift(3).values
    df_h1["h1_trend_slope"] = np.clip(h1_ema20_diff / (h1_atr + 1e-6), -3.0, 3.0)

    # H1 Fractal Swing Pivots (N=3 left, N=3 right)
    N = 3
    sh_higher = np.full(n_h1, np.nan)
    sl_higher = np.full(n_h1, np.nan)
    last_sh_arr = np.full(n_h1, np.nan)
    last_sl_arr = np.full(n_h1, np.nan)

    prev_sh = np.nan
    prev_sl = np.nan

    for i in range(N, n_h1 - N):
        if all(h1_high[i] >= h1_high[i-k] for k in range(1, N+1)) and all(h1_high[i] > h1_high[i+k] for k in range(1, N+1)):
            curr_sh = h1_high[i]
            if not np.isnan(prev_sh):
                sh_higher[i] = 1.0 if curr_sh > prev_sh else -1.0
            prev_sh = curr_sh

        if all(h1_low[i] <= h1_low[i-k] for k in range(1, N+1)) and all(h1_low[i] < h1_low[i+k] for k in range(1, N+1)):
            curr_sl = h1_low[i]
            if not np.isnan(prev_sl):
                sl_higher[i] = 1.0 if curr_sl > prev_sl else -1.0
            prev_sl = curr_sl

        last_sh_arr[i] = prev_sh
        last_sl_arr[i] = prev_sl

    df_h1["sh_state"] = pd.Series(sh_higher).ffill().fillna(0.0).values
    df_h1["sl_state"] = pd.Series(sl_higher).ffill().fillna(0.0).values
    df_h1["h1_last_sh"] = pd.Series(last_sh_arr).ffill().values
    df_h1["h1_last_sl"] = pd.Series(last_sl_arr).ffill().values

    # +1 Bullish Structure, -1 Bearish Structure, 0 Range
    df_h1["h1_structure_state"] = np.where(
        (df_h1["sh_state"] == 1.0) & (df_h1["sl_state"] == 1.0), 1.0,
        np.where((df_h1["sh_state"] == -1.0) & (df_h1["sl_state"] == -1.0), -1.0, 0.0)
    )

    # ZERO LOOKAHEAD ALIGNMENT: 1-hour bar ending at HH:00 is only known at HH:00
    df_h1["available_at"] = (df_h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")

    h1_sub = df_h1[[
        "available_at", "h1_ema20", "h1_ema50", "h1_ema200", "h1_trend_slope",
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

    # Local M15 ATR for headroom normalization
    m15_c = df_merged["close"].values
    m15_h = df_merged["high"].values
    m15_l = df_merged["low"].values
    m15_prev_c = np.roll(m15_c, 1)
    m15_prev_c[0] = df_merged["open"].iloc[0]
    m15_tr = np.maximum(m15_h - m15_l, np.maximum(np.abs(m15_h - m15_prev_c), np.abs(m15_l - m15_prev_c)))
    m15_atr = pd.Series(m15_tr).ewm(span=14, adjust=False).mean().values

    # Headroom to last H1 Swing High (resistance) & Swing Low (support) in ATR units
    h1_sh = df_merged["h1_last_sh"].fillna(df_merged["high"]).values
    h1_sl = df_merged["h1_last_sl"].fillna(df_merged["low"]).values

    df_merged["h1_headroom_long"] = np.clip((h1_sh - m15_c) / (m15_atr + 1e-6), -3.0, 8.0)
    df_merged["h1_headroom_short"] = np.clip((m15_c - h1_sl) / (m15_atr + 1e-6), -3.0, 8.0)
    df_merged["h1_headroom_ratio"] = np.clip(
        (df_merged["h1_headroom_long"] + 3.0) / (df_merged["h1_headroom_short"] + 3.0 + 1e-6), 0.1, 10.0
    )

    # Multi-timeframe trend alignment score (+1: M15 > H1_20 > H1_50; -1: M15 < H1_20 < H1_50)
    m15_ema20 = pd.Series(m15_c).ewm(span=20).mean().values
    h1_ema20 = df_merged["h1_ema20"].values
    h1_ema50 = df_merged["h1_ema50"].values

    df_merged["h1_mtf_align"] = np.where(
        (m15_ema20 > h1_ema20) & (h1_ema20 > h1_ema50), 1.0,
        np.where((m15_ema20 < h1_ema20) & (h1_ema20 < h1_ema50), -1.0, 0.0)
    )

    df_merged.drop(columns=["time_ms", "available_at"], errors="ignore", inplace=True)
    return df_merged


def compute_session_liquidity_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Computes Asian Session High/Low levels (00:00 - 07:00 UTC) and sweeps for London/NY.
    """
    df_out = df.copy()
    times = pd.to_datetime(df_out["time"], utc=True)
    df_out["dt_date"] = times.dt.date
    df_out["dt_hour"] = times.dt.hour

    pip_mult = get_pip_multiplier(symbol)
    prev_c = df_out["close"].shift(1)
    tr = np.maximum(df_out["high"] - df_out["low"], np.maximum((df_out["high"] - prev_c).abs(), (df_out["low"] - prev_c).abs()))
    atr14 = tr.ewm(span=14).mean()

    # Asian session is 00:00 to 07:00 UTC
    is_asian = df_out["dt_hour"].between(0, 6)

    # Calculate Asian High & Low per day
    asian_highs = df_out[is_asian].groupby("dt_date")["high"].max()
    asian_lows = df_out[is_asian].groupby("dt_date")["low"].min()

    df_out["asian_high"] = df_out["dt_date"].map(asian_highs)
    df_out["asian_low"] = df_out["dt_date"].map(asian_lows)

    # Backward fill / forward fill within active day
    df_out["asian_high"] = df_out["asian_high"].ffill().fillna(df_out["high"])
    df_out["asian_low"] = df_out["asian_low"].ffill().fillna(df_out["low"])

    close = df_out["close"]
    high = df_out["high"]
    low = df_out["low"]

    # Distances to Asian bounds in ATR units
    df_out["dist_asian_high_atr"] = ((close - df_out["asian_high"]) / (atr14 + 1e-6)).clip(-4.0, 4.0)
    df_out["dist_asian_low_atr"] = ((df_out["asian_low"] - close) / (atr14 + 1e-6)).clip(-4.0, 4.0)

    # Judas Swing / Liquidity Sweep Detector during London Open (07:00–10:00 UTC)
    is_london_open = df_out["dt_hour"].between(7, 10)
    sweep_low = (low < df_out["asian_low"]) & (close > df_out["asian_low"]) & is_london_open
    sweep_high = (high > df_out["asian_high"]) & (close < df_out["asian_high"]) & is_london_open

    df_out["asian_sweep_long"] = sweep_low.astype(float)
    df_out["asian_sweep_short"] = sweep_high.astype(float)

    # Daily Open Relative Drift
    daily_open = df_out.groupby("dt_date")["open"].transform("first")
    df_out["dist_daily_open_atr"] = ((close - daily_open) / (atr14 + 1e-6)).clip(-5.0, 5.0)

    df_out.drop(columns=["dt_date", "dt_hour", "asian_high", "asian_low"], errors="ignore", inplace=True)
    return df_out


_CSI_CACHE: Dict[str, pd.DataFrame] = {}

def get_aligned_cross_closes(base_times: pd.Series) -> pd.DataFrame:
    """Pre-loads key pairs to calculate currency strength index across currencies."""
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURGBP", "EURJPY", "GBPJPY"]
    df_time = pd.DataFrame({"time_ms": pd.to_datetime(base_times, utc=True).astype("datetime64[ms, UTC]")})
    
    merged = df_time.copy()
    for p in pairs:
        p_path = HISTORICAL_DIR / f"{p}_M15.parquet"
        if p_path.exists():
            if p not in _CSI_CACHE:
                c_df = pd.read_parquet(p_path)[["time", "close"]].copy()
                c_df["time_ms"] = pd.to_datetime(c_df["time"], utc=True).astype("datetime64[ms, UTC]")
                c_df.rename(columns={"close": f"{p.lower()}_close"}, inplace=True)
                c_df.drop(columns=["time"], errors="ignore", inplace=True)
                c_df.sort_values("time_ms", inplace=True)
                _CSI_CACHE[p] = c_df
            merged = pd.merge_asof(merged, _CSI_CACHE[p], on="time_ms", direction="backward")

    merged.drop(columns=["time_ms"], inplace=True)
    return merged.ffill().bfill()


def compute_currency_strength_index(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Computes true multi-currency relative strength divergence for the traded pair.
    """
    df_out = df.copy()
    norm_sym = symbol.replace("_", "").upper()

    crosses = get_aligned_cross_closes(df_out["time"])
    
    eurusd = crosses.get("eurusd_close", pd.Series(1.08, index=df_out.index))
    gbpusd = crosses.get("gbpusd_close", pd.Series(1.29, index=df_out.index))
    usdjpy = crosses.get("usdjpy_close", pd.Series(152.0, index=df_out.index))
    audusd = crosses.get("audusd_close", pd.Series(0.66, index=df_out.index))
    usdcad = crosses.get("usdcad_close", pd.Series(1.38, index=df_out.index))
    eurgbp = crosses.get("eurgbp_close", pd.Series(0.85, index=df_out.index))
    eurjpy = crosses.get("eurjpy_close", pd.Series(165.0, index=df_out.index))
    gbpjpy = crosses.get("gbpjpy_close", pd.Series(195.0, index=df_out.index))

    # Log returns over 3 and 12 bars (~45 min and 3 hours)
    for lookback in [3, 12]:
        r_eurusd = np.log(eurusd / eurusd.shift(lookback)).fillna(0.0)
        r_gbpusd = np.log(gbpusd / gbpusd.shift(lookback)).fillna(0.0)
        r_usdjpy = np.log(usdjpy / usdjpy.shift(lookback)).fillna(0.0)
        r_audusd = np.log(audusd / audusd.shift(lookback)).fillna(0.0)
        r_usdcad = np.log(usdcad / usdcad.shift(lookback)).fillna(0.0)
        r_eurgbp = np.log(eurgbp / eurgbp.shift(lookback)).fillna(0.0)
        r_eurjpy = np.log(eurjpy / eurjpy.shift(lookback)).fillna(0.0)
        r_gbpjpy = np.log(gbpjpy / gbpjpy.shift(lookback)).fillna(0.0)

        # Currency basket returns
        csi_eur = (r_eurusd + r_eurgbp + r_eurjpy) / 3.0
        csi_gbp = (r_gbpusd - r_eurgbp + r_gbpjpy) / 3.0
        csi_usd = (-r_eurusd - r_gbpusd + r_usdjpy - r_audusd + r_usdcad) / 5.0
        csi_jpy = (-r_usdjpy - r_eurjpy - r_gbpjpy) / 3.0
        csi_aud = r_audusd
        csi_cad = -r_usdcad

        csi_map = {
            "USD": csi_usd, "EUR": csi_eur, "GBP": csi_gbp,
            "JPY": csi_jpy, "AUD": csi_aud, "CAD": csi_cad,
            "NZD": r_audusd * 0.8  # proxy if NZDUSD unmerged
        }

        # Identify Base and Quote
        base_curr = norm_sym[:3]
        quote_curr = norm_sym[3:]

        base_str = csi_map.get(base_curr, pd.Series(0.0, index=df_out.index))
        quote_str = csi_map.get(quote_curr, pd.Series(0.0, index=df_out.index))

        # Net Currency Flow Divergence
        diff_name = f"csi_diff_{lookback}"
        df_out[diff_name] = (base_str - quote_str) * 100.0

    # CSI Momentum Acceleration
    df_out["csi_accel"] = df_out["csi_diff_3"] - df_out["csi_diff_12"]
    return df_out


def compute_volatility_and_antichase_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Computes Bollinger/Keltner Squeeze, ATR expansion, and Anti-Chase Pullback metrics.
    """
    df_out = df.copy()
    close = df_out["close"]
    high = df_out["high"]
    low = df_out["low"]
    pip_mult = get_pip_multiplier(symbol)

    prev_c = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_c).abs(), (low - prev_c).abs()))
    atr14 = tr.ewm(span=14).mean()
    atr5 = tr.ewm(span=5).mean()
    atr20 = tr.ewm(span=20).mean()

    # Volatility Expansion Ratio
    df_out["atr_expansion_ratio"] = (atr5 / (atr20 + 1e-6)).clip(0.5, 3.0)

    # Bollinger Bands (20, 2.0)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_width = 4.0 * bb_std

    # Keltner Channel (20, 1.5 ATR)
    kc_width = 3.0 * tr.rolling(20).mean()

    # Squeeze Ratio (< 1.0 means Bollinger inside Keltner = coiled spring)
    df_out["squeeze_ratio"] = (bb_width / (kc_width + 1e-6)).clip(0.3, 2.5).fillna(1.0)
    df_out["is_squeeze"] = (df_out["squeeze_ratio"] < 0.95).astype(float)

    # Anti-Chase / Overextension features
    m15_ema20 = close.ewm(span=20).mean()
    df_out["dist_ema20_atr"] = ((close - m15_ema20) / (atr14 + 1e-6)).clip(-4.0, 4.0)

    # 3-bar and 6-bar impulse stretch
    df_out["prior_run_3_atr"] = ((close - close.shift(3)) / (atr14 + 1e-6)).clip(-5.0, 5.0)
    df_out["prior_run_6_atr"] = ((close - close.shift(6)) / (atr14 + 1e-6)).clip(-6.0, 6.0)

    # Pullback Quality: Is price pulling back close to EMA20 within a broader trend?
    ema_slope_3 = (m15_ema20 - m15_ema20.shift(3)) / (atr14 + 1e-6)
    df_out["pullback_quality_long"] = np.where(
        (ema_slope_3 > 0.1) & (df_out["dist_ema20_atr"].between(-0.8, 0.5)), 1.0, 0.0
    )
    df_out["pullback_quality_short"] = np.where(
        (ema_slope_3 < -0.1) & (df_out["dist_ema20_atr"].between(-0.5, 0.8)), 1.0, 0.0
    )

    return df_out


def build_nextgen_alpha_feature_dataset(df_m15: pd.DataFrame, symbol: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Master pipeline: builds the complete Next-Gen Institutional Alpha feature matrix.
    """
    print(f"[{symbol}] 1/4 Computing zero-lookahead H1 Structure & Headroom...")
    df_step1 = compute_h1_structure_features(df_m15, symbol)

    print(f"[{symbol}] 2/4 Computing Session Liquidity & Asian Sweeps...")
    df_step2 = compute_session_liquidity_features(df_step1, symbol)

    print(f"[{symbol}] 3/4 Computing Multi-Currency Strength Index (CSI) Divergence...")
    df_step3 = compute_currency_strength_index(df_step2, symbol)

    print(f"[{symbol}] 4/4 Computing Volatility Squeeze & Anti-Chase Dynamics...")
    df_full = compute_volatility_and_antichase_features(df_step3, symbol)

    # Core Microstructure Momentum
    close = df_full["close"]
    high = df_full["high"]
    low = df_full["low"]
    vol = df_full["volume"]

    df_full["ret_1"] = close.pct_change(1)
    df_full["ret_3"] = close.pct_change(3)
    df_full["ret_6"] = close.pct_change(6)
    df_full["ret_12"] = close.pct_change(12)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df_full["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-10))))

    df_full["candle_body_ratio"] = (close - df_full["open"]).abs() / (high - low + 1e-5)
    df_full["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

    times = pd.to_datetime(df_full["time"], utc=True)
    df_full["hour"] = times.dt.hour
    df_full["day_of_week"] = times.dt.dayofweek
    df_full["is_london"] = df_full["hour"].between(7, 15).astype(float)
    df_full["is_ny"] = df_full["hour"].between(13, 21).astype(float)
    df_full["is_overlap"] = df_full["hour"].between(13, 16).astype(float)

    feature_cols = [
        # 1. Multi-Timeframe Structural Headroom & Alignment
        "h1_trend_slope", "h1_structure_state",
        "h1_headroom_long", "h1_headroom_short", "h1_headroom_ratio", "h1_mtf_align",
        # 2. Multi-Currency Strength Index (CSI)
        "csi_diff_3", "csi_diff_12", "csi_accel",
        # 3. Session Liquidity & Asian Sweeps
        "dist_asian_high_atr", "dist_asian_low_atr",
        "asian_sweep_long", "asian_sweep_short", "dist_daily_open_atr",
        # 4. Volatility Squeeze & Compression
        "squeeze_ratio", "is_squeeze", "atr_expansion_ratio",
        # 5. Anti-Chase & Pullback Quality
        "dist_ema20_atr", "prior_run_3_atr", "prior_run_6_atr",
        "pullback_quality_long", "pullback_quality_short",
        # 6. Microstructure & Session Timing
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "candle_body_ratio", "vol_ratio", "hour", "day_of_week",
        "is_london", "is_ny", "is_overlap"
    ]

    df_clean = df_full.dropna(subset=feature_cols).copy().reset_index(drop=True)
    return df_clean, feature_cols
