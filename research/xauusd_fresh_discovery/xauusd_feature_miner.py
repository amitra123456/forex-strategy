"""
XAUUSD Deep Feature & Archetype Mining Engine (Zero-Lookahead)
Systematically mines 5 orthogonal families of market behavior on XAUUSD M15:
1. Microstructure & Order Flow (Exhaustion wicks, absorption, tick volume surges, session sweeps)
2. SMC / Fair Value Gaps (FVG) & Liquidity Pools (Swing 20/48/96 sweeps, FVG impulse & mitigation, BOS)
3. Support / Resistance & Classical Daily Pivots (P, R1, S1, R2, S2, Prev Day High/Low/Close, Asian High/Low)
4. Multi-Timeframe Indicators & Regimes (M15/H1/H4/D1 EMA stacks, Kalman/hurst/variance ratio, RSI-2/14, BBands, Keltner squeeze)
5. Cross-Asset Real-Time Dollar & Safe-Haven Flow (EURUSD, USDJPY, GBPUSD, AUDUSD synthetic DXY & Gold-vs-FX divergence)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HIST_DIR = PROJECT_ROOT / "data" / "historical"
HIST_12Y_DIR = PROJECT_ROOT / "data" / "historical_12y"


def build_comprehensive_xau_dataset(start_year: int = 2020) -> pd.DataFrame:
    p_12y = HIST_12Y_DIR / "XAUUSD_M15_12Y_2014_2026.parquet"
    p_m15 = HIST_DIR / "XAUUSD_M15.parquet"
    df = pd.read_parquet(p_12y if p_12y.exists() else p_m15)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df = df[df["time"].dt.year >= start_year].copy().reset_index(drop=True)

    # Merge cross-assets (strictly causal backward merge_asof on M15 close timestamps)
    for sym in ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD"]:
        c_p = HIST_12Y_DIR / f"{sym}_M15_12Y_2014_2026.parquet"
        if not c_p.exists():
            c_p = HIST_DIR / f"{sym}_M15.parquet"
        if c_p.exists():
            cdf = pd.read_parquet(c_p)[["time", "close", "high", "low"]].copy()
            cdf["time"] = pd.to_datetime(cdf["time"], utc=True)
            cdf = cdf.sort_values("time").drop_duplicates("time")
            cdf.rename(columns={
                "close": f"{sym.lower()}_c",
                "high": f"{sym.lower()}_h",
                "low": f"{sym.lower()}_l"
            }, inplace=True)
            df = pd.merge_asof(df, cdf, on="time", direction="backward")

    return df


def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly causal features at bar index t (using only data up to and including bar t).
    When simulating entry at bar i's OPEN, we only read features at bar i-1!
    """
    df = df.copy()
    pip_mult = 10.0
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]
    v = df["volume"].astype(float) if "volume" in df.columns else pd.Series(100.0, index=df.index)

    # True Range & ATR (in price units and pips)
    prev_c = c.shift(1).fillna(o)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.ewm(span=14, adjust=False).mean().clip(lower=0.10)
    atr50 = tr.ewm(span=50, adjust=False).mean().clip(lower=0.10)
    df["atr14"] = atr14
    df["atr14_pips"] = atr14 * pip_mult
    df["atr_ratio_14_50"] = atr14 / atr50

    # Time & Session Coordinates
    dt_utc = pd.to_datetime(df["time"], utc=True)
    dt_ny = dt_utc.dt.tz_convert("America/New_York")
    df["hour_utc"] = dt_utc.dt.hour
    df["min_utc"] = dt_utc.dt.minute
    df["dow_utc"] = dt_utc.dt.dayofweek
    df["hour_ny"] = dt_ny.dt.hour
    df["min_ny"] = dt_ny.dt.minute
    df["dow_ny"] = dt_ny.dt.dayofweek
    df["date_utc"] = dt_utc.dt.date

    # =========================================================================
    # 1. MICROSTRUCTURE & CANDLE ANATOMY
    # =========================================================================
    rng = (h - l).clip(lower=1e-4)
    body = c - o
    abs_body = body.abs()
    upper_wick = h - np.maximum(c, o)
    lower_wick = np.minimum(c, o) - l

    df["bar_range_atr"] = rng / atr14
    df["body_atr"] = body / atr14
    df["body_ratio"] = abs_body / rng
    df["upper_wick_ratio"] = upper_wick / rng
    df["lower_wick_ratio"] = lower_wick / rng
    df["upper_wick_atr"] = upper_wick / atr14
    df["lower_wick_atr"] = lower_wick / atr14
    df["close_loc"] = (c - l) / rng  # 1.0 = closed at high, 0.0 = closed at low

    # Tick Volume Microstructure
    vol_ma20 = v.rolling(20, min_periods=5).mean().clip(lower=1.0)
    vol_std20 = v.rolling(20, min_periods=5).std().clip(lower=1.0)
    df["vol_rel_20"] = v / vol_ma20
    df["vol_z_20"] = (v - vol_ma20) / vol_std20
    # Absorption: High volume but small body or big rejection wick
    df["bull_absorption"] = df["vol_rel_20"] * df["lower_wick_atr"]
    df["bear_absorption"] = df["vol_rel_20"] * df["upper_wick_atr"]
    # Climax / Exhaustion: 3 consecutive bars in one direction + huge range
    df["consec_up"] = (c > o).rolling(3).sum()
    df["consec_dn"] = (c < o).rolling(3).sum()

    # =========================================================================
    # 2. MULTI-SCALE RETURNS, TREND & INDICATORS
    # =========================================================================
    for n in [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 96]:
        df[f"ret_{n}_atr"] = (c - c.shift(n)) / atr14

    # EMAs on M15 (20, 50, 100, 200, 800 = D1 EMA20 equivalent)
    for span in [8, 20, 50, 100, 200, 800]:
        ema = c.ewm(span=span, adjust=False).mean()
        df[f"ema_{span}"] = ema
        df[f"dist_ema{span}_atr"] = (c - ema) / atr14
        df[f"slope_ema{span}_atr"] = (ema - ema.shift(4)) / atr14

    # Trend Alignment Score (-3 to +3)
    df["ema_stack_bull"] = (
        (df["ema_20"] > df["ema_50"]).astype(int)
        + (df["ema_50"] > df["ema_200"]).astype(int)
        + (df["ema_200"] > df["ema_800"]).astype(int)
    )
    df["ema_stack_bear"] = (
        (df["ema_20"] < df["ema_50"]).astype(int)
        + (df["ema_50"] < df["ema_200"]).astype(int)
        + (df["ema_200"] < df["ema_800"]).astype(int)
    )

    # RSI (2, 5, 14)
    delta = c.diff()
    for r_len in [2, 5, 14]:
        gain = delta.clip(lower=0).ewm(alpha=1.0 / r_len, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / r_len, adjust=False).mean()
        rs = gain / (loss + 1e-10)
        df[f"rsi_{r_len}"] = 100.0 - (100.0 / (1.0 + rs))

    # Bollinger Bands (20, 96) & Keltner Squeeze
    for w in [20, 96]:
        sma = c.rolling(w, min_periods=5).mean()
        std = c.rolling(w, min_periods=5).std().clip(lower=1e-4)
        df[f"bb_z_{w}"] = (c - sma) / std
        df[f"bb_width_{w}_atr"] = (4.0 * std) / atr14

    # ADX / Directional Movement (14)
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(span=14, adjust=False).mean() / atr14
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(span=14, adjust=False).mean() / atr14
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-6)
    df["adx_14"] = dx.ewm(span=14, adjust=False).mean()
    df["di_diff"] = plus_di - minus_di

    # Variance Ratio (Mean-Reversion vs Trend Persistence)
    log_c = np.log(c)
    var_1 = log_c.diff(1).rolling(64, min_periods=16).var()
    var_4 = log_c.diff(4).rolling(64, min_periods=16).var()
    var_16 = log_c.diff(16).rolling(96, min_periods=24).var()
    df["vr_4_1"] = var_4 / (4.0 * var_1 + 1e-10)
    df["vr_16_1"] = var_16 / (16.0 * var_1 + 1e-10)

    # =========================================================================
    # 3. SMC / FAIR VALUE GAPS (FVG) / LIQUIDITY SWEEPS / BOS
    # =========================================================================
    # Bullish FVG: Low[t] > High[t-2]
    fvg_bull_size = (l - h.shift(2)).clip(lower=0.0) / atr14
    fvg_bear_size = (l.shift(2) - h).clip(lower=0.0) / atr14
    df["fvg_bull_atr"] = fvg_bull_size
    df["fvg_bear_atr"] = fvg_bear_size
    df["fvg_bull_recent3"] = fvg_bull_size.rolling(3).max()
    df["fvg_bear_recent3"] = fvg_bear_size.rolling(3).max()

    # Active Unmitigated Bullish FVG Zone (created 2 to 16 bars ago, price now pulling back into it)
    # Specifically: a strong Bullish FVG was created in [t-12, t-1], and current bar low tests near it and bounces
    for lb in [12, 20, 48, 96]:
        # Prior swing high/low excluding current bar (strictly causal: .shift(1))
        sw_h = h.shift(1).rolling(lb, min_periods=5).max()
        sw_l = l.shift(1).rolling(lb, min_periods=5).min()
        df[f"dist_sw_h_{lb}_atr"] = (c - sw_h) / atr14
        df[f"dist_sw_l_{lb}_atr"] = (c - sw_l) / atr14
        df[f"range_pos_{lb}"] = (c - sw_l) / (sw_h - sw_l + 1e-4)

        # Liquidity Sweep & Reclaim (Turtle Soup / Stop Hunt):
        # Bar pierces below prior N-bar low, but closes BACK ABOVE prior N-bar low!
        df[f"sweep_low_{lb}"] = ((l < sw_l) & (c > sw_l)).astype(int)
        df[f"sweep_high_{lb}"] = ((h > sw_h) & (c < sw_h)).astype(int)

        # Breakout of Structure (BOS):
        # Bar closes decisively above prior N-bar high
        df[f"bos_bull_{lb}"] = ((c > sw_h) & (c > o)).astype(int)
        df[f"bos_bear_{lb}"] = ((c < sw_l) & (c < o)).astype(int)

    # =========================================================================
    # 4. SUPPORT / RESISTANCE, DAILY PIVOTS & ASIAN SESSION BOX
    # =========================================================================
    # Compute Daily OHLC strictly by UTC Date, then shift by 1 day so Day D only sees Day D-1 completed stats!
    daily_stats = df.groupby("date_utc").agg(
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
        d_open=("open", "first")
    ).reset_index()

    # Shift daily high/low/close by 1 day for strictly causal prior-day pivots!
    daily_stats["pdh"] = daily_stats["d_high"].shift(1)
    daily_stats["pdl"] = daily_stats["d_low"].shift(1)
    daily_stats["pdc"] = daily_stats["d_close"].shift(1)
    daily_stats["pivot_p"] = (daily_stats["pdh"] + daily_stats["pdl"] + daily_stats["pdc"]) / 3.0
    daily_stats["pivot_r1"] = 2.0 * daily_stats["pivot_p"] - daily_stats["pdl"]
    daily_stats["pivot_s1"] = 2.0 * daily_stats["pivot_p"] - daily_stats["pdh"]
    daily_stats["pivot_r2"] = daily_stats["pivot_p"] + (daily_stats["pdh"] - daily_stats["pdl"])
    daily_stats["pivot_s2"] = daily_stats["pivot_p"] - (daily_stats["pdh"] - daily_stats["pdl"])

    df = df.merge(
        daily_stats[["date_utc", "d_open", "pdh", "pdl", "pdc", "pivot_p", "pivot_r1", "pivot_s1", "pivot_r2", "pivot_s2"]],
        on="date_utc",
        how="left"
    )

    df["dist_day_open_atr"] = (c - df["d_open"]) / atr14
    df["dist_pdh_atr"] = (c - df["pdh"]) / atr14
    df["dist_pdl_atr"] = (c - df["pdl"]) / atr14
    df["dist_pivot_p_atr"] = (c - df["pivot_p"]) / atr14
    df["dist_r1_atr"] = (c - df["pivot_r1"]) / atr14
    df["dist_s1_atr"] = (c - df["pivot_s1"]) / atr14
    df["dist_r2_atr"] = (c - df["pivot_r2"]) / atr14
    df["dist_s2_atr"] = (c - df["pivot_s2"]) / atr14

    # Sweeps of Prior Day High / Low or Pivot S1 / R1
    df["sweep_pdl"] = ((l < df["pdl"]) & (c > df["pdl"])).astype(int)
    df["sweep_pdh"] = ((h > df["pdh"]) & (c < df["pdh"])).astype(int)
    df["sweep_s1"] = ((l < df["pivot_s1"]) & (c > df["pivot_s1"])).astype(int)
    df["sweep_r1"] = ((h > df["pivot_r1"]) & (c < df["pivot_r1"])).astype(int)

    # Asian Session Box (00:00 to 06:45 UTC): usable strictly from 07:00 UTC onwards!
    asian_mask = df["hour_utc"] < 7
    asian_daily = df[asian_mask].groupby("date_utc").agg(
        asian_h=("high", "max"),
        asian_l=("low", "min")
    ).reset_index()
    df = df.merge(asian_daily, on="date_utc", how="left")
    # Mask out Asian high/low before 07:00 UTC so there is zero lookahead during Asia!
    valid_asian = df["hour_utc"] >= 7
    df["dist_asian_h_atr"] = np.where(valid_asian, (c - df["asian_h"]) / atr14, 0.0)
    df["dist_asian_l_atr"] = np.where(valid_asian, (c - df["asian_l"]) / atr14, 0.0)
    df["asian_range_atr"] = np.where(valid_asian, (df["asian_h"] - df["asian_l"]) / atr14, 0.0)
    df["sweep_asian_l"] = np.where(valid_asian, ((l < df["asian_l"]) & (c > df["asian_l"])).astype(int), 0)
    df["sweep_asian_h"] = np.where(valid_asian, ((h > df["asian_h"]) & (c < df["asian_h"])).astype(int), 0)
    df["bos_asian_h"] = np.where(valid_asian, ((c > df["asian_h"]) & (c.shift(1) <= df["asian_h"])).astype(int), 0)
    df["bos_asian_l"] = np.where(valid_asian, ((c < df["asian_l"]) & (c.shift(1) >= df["asian_l"])).astype(int), 0)

    # =========================================================================
    # 5. CROSS-ASSET DOLLAR & SAFE-HAVEN FLOW (EURUSD, USDJPY, GBPUSD, AUDUSD)
    # =========================================================================
    if "eurusd_c" in df.columns and "usdjpy_c" in df.columns:
        eur_c = df["eurusd_c"].ffill()
        jpy_c = df["usdjpy_c"].ffill()
        gbp_c = df["gbpusd_c"].ffill() if "gbpusd_c" in df.columns else eur_c
        aud_c = df["audusd_c"].ffill() if "audusd_c" in df.columns else eur_c

        for n in [1, 4, 16]:
            eur_r = eur_c.pct_change(n)
            gbp_r = gbp_c.pct_change(n)
            aud_r = aud_c.pct_change(n)
            jpy_r = -jpy_c.pct_change(n)  # Rising JPY (falling USDJPY) = weaker USD / lower yields = bullish Gold!

            # Synthetic USD Weakness Index (Bullish for XAUUSD when > 0)
            usd_weakness = (eur_r + gbp_r + aud_r + jpy_r) / 4.0
            df[f"usd_weakness_{n}b"] = usd_weakness * 1000.0
            df[f"jpy_strength_{n}b"] = jpy_r * 1000.0  # Real-yield proxy!

            # Gold vs FX Divergence (Gold outperforming or lagging Dollar move)
            xau_r = c.pct_change(n)
            df[f"xau_vs_usd_div_{n}b"] = (xau_r - usd_weakness) * 1000.0

    return df


if __name__ == "__main__":
    df = build_comprehensive_xau_dataset(start_year=2022)
    df = engineer_all_features(df)
    print(f"Engineered {len(df.columns)} columns across {len(df):,} bars.")
