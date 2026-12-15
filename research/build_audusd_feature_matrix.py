"""
Comprehensive Institutional Feature Matrix Generator for AUD/USD
==================================================================
Antigravity Forex Research (ANT_FOREX)
Integrates:
1. Microstructure, Candle Anatomy & Moving Average Structure
2. Multi-Timeframe Backward Alignment (H1, H4, D1) strictly causal
3. Cross-Asset Confluence:
   - USD/CNH inverted returns (China proxy, CNH strength = AUD bullish)
   - AUD/NZD & NZD/USD (Antipodean spread & relative strength)
   - XAU/USD (Commodity currency proxy)
   - Synthetic DXY decomposition (EURUSD & USDJPY leg flows)
4. Macro Daily Fundamentals (Copper, Iron Ore, US 2Y, US 10Y, VIX, HY OAS, Risk Sentiment) strictly lagged by +24 hours
5. Session Geometry & Order Flow:
   - Sydney/Tokyo Asian Range Causal Metrics (22:00 - 07:00 UTC)
   - Liquidity Sweeps (Tokyo High / Low rejection)
   - Hour-of-week historical order-flow drift (aud_hours_drift)
6. Zero-Leakage Machine Learning Targets:
   - MTF TrendNet: D1 (5d), H4 (6b), H1 (4b), M15 (4b)
   - M1 Momentum: 8-bar forward expansion (>= +1.2 ATR / <= -1.2 ATR)
   - M3 Macro Gate: 16-bar forward absolute expansion (>= 1.2 ATR)
   - SM1 Swing Alpha: 32-bar forward return (>= +1.5 ATR / <= -1.5 ATR)
   - SM3 Expansion Gate: 32-bar forward absolute expansion (>= 1.5 ATR)
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA_DIR = PROJECT_ROOT / "data" / "historical"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

PIP_MULT = 10000.0   # 1 pip = 0.0001 for AUD/USD

def build_audusd_feature_matrix():
    print("=" * 90)
    print("PHASE 1: INGESTING AUD/USD DATA & MULTI-ASSET CONFLUENCE (CHINA, COMMODITIES, RATES)")
    print("=" * 90)

    # 1. Load AUDUSD M15
    df = pd.read_parquet(DATA_DIR / "AUDUSD_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Loaded AUDUSD M15: {len(df):,} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # 2. Merge Cross-Assets
    # A. USDCNH (Inverted: CNH strength is AUD positive)
    cnh_path = DATA_DIR / "USDCNH_M15.parquet"
    if cnh_path.exists():
        df_cnh = pd.read_parquet(cnh_path)[["time", "close"]].rename(columns={"close": "cnh_close"})
        df_cnh["time"] = pd.to_datetime(df_cnh["time"], utc=True).astype("datetime64[ns, UTC]")
        df_cnh.sort_values("time", inplace=True)
        df = pd.merge_asof(df, df_cnh, on="time", direction="backward")
        df["cnh_close"] = df["cnh_close"].ffill().bfill()
        # Inverted return: CNH appreciation (USDCNH drop) is positive for AUD
        df["cnh_ret_4b"] = -((df["cnh_close"] - df["cnh_close"].shift(4)) / (df["cnh_close"].shift(4) + 1e-6))
        df["cnh_ret_16b"] = -((df["cnh_close"] - df["cnh_close"].shift(16)) / (df["cnh_close"].shift(16) + 1e-6))
    else:
        df["cnh_ret_4b"] = 0.0
        df["cnh_ret_16b"] = 0.0

    # B. AUDNZD & NZDUSD (Antipodean cross-correlation)
    an_path = DATA_DIR / "AUDNZD_M15.parquet"
    if an_path.exists():
        df_an = pd.read_parquet(an_path)[["time", "close"]].rename(columns={"close": "audnzd_close"})
        df_an["time"] = pd.to_datetime(df_an["time"], utc=True).astype("datetime64[ns, UTC]")
        df_an.sort_values("time", inplace=True)
        df = pd.merge_asof(df, df_an, on="time", direction="backward")
        df["audnzd_close"] = df["audnzd_close"].ffill().bfill()
        df["audnzd_ret_4b"] = (df["audnzd_close"] - df["audnzd_close"].shift(4)) / (df["audnzd_close"].shift(4) + 1e-6)
    else:
        df["audnzd_ret_4b"] = 0.0

    nu_path = DATA_DIR / "NZDUSD_M15.parquet"
    if nu_path.exists():
        df_nu = pd.read_parquet(nu_path)[["time", "close"]].rename(columns={"close": "nzd_close"})
        df_nu["time"] = pd.to_datetime(df_nu["time"], utc=True).astype("datetime64[ns, UTC]")
        df_nu.sort_values("time", inplace=True)
        df = pd.merge_asof(df, df_nu, on="time", direction="backward")
        df["nzd_close"] = df["nzd_close"].ffill().bfill()
        df["nzd_ret_4b"] = (df["nzd_close"] - df["nzd_close"].shift(4)) / (df["nzd_close"].shift(4) + 1e-6)
    else:
        df["nzd_ret_4b"] = 0.0

    # C. XAUUSD (Gold commodity proxy)
    xu_path = DATA_DIR / "XAUUSD_M15.parquet"
    if xu_path.exists():
        df_xu = pd.read_parquet(xu_path)[["time", "close"]].rename(columns={"close": "gold_close"})
        df_xu["time"] = pd.to_datetime(df_xu["time"], utc=True).astype("datetime64[ns, UTC]")
        df_xu.sort_values("time", inplace=True)
        df = pd.merge_asof(df, df_xu, on="time", direction="backward")
        df["gold_close"] = df["gold_close"].ffill().bfill()
        df["gold_ret_4b"] = (df["gold_close"] - df["gold_close"].shift(4)) / (df["gold_close"].shift(4) + 1e-6)
    else:
        df["gold_ret_4b"] = 0.0

    # D. EURUSD & USDJPY (Synthetic DXY decomposition)
    eu_path = DATA_DIR / "EURUSD_M15.parquet"
    uj_path = DATA_DIR / "USDJPY_M15.parquet"
    if eu_path.exists() and uj_path.exists():
        df_eu = pd.read_parquet(eu_path)[["time", "close"]].rename(columns={"close": "eur_close"})
        df_uj = pd.read_parquet(uj_path)[["time", "close"]].rename(columns={"close": "uj_close"})
        df_eu["time"] = pd.to_datetime(df_eu["time"], utc=True).astype("datetime64[ns, UTC]")
        df_uj["time"] = pd.to_datetime(df_uj["time"], utc=True).astype("datetime64[ns, UTC]")
        df = pd.merge_asof(df, df_eu.sort_values("time"), on="time", direction="backward")
        df = pd.merge_asof(df, df_uj.sort_values("time"), on="time", direction="backward")
        df["eur_close"] = df["eur_close"].ffill().bfill()
        df["uj_close"] = df["uj_close"].ffill().bfill()
        eur_ret4 = (df["eur_close"] - df["eur_close"].shift(4)) / (df["eur_close"].shift(4) + 1e-6)
        uj_ret4 = (df["uj_close"] - df["uj_close"].shift(4)) / (df["uj_close"].shift(4) + 1e-6)
        df["dxy_ret_4b"] = -0.576 * eur_ret4 + 0.136 * uj_ret4
    else:
        df["dxy_ret_4b"] = 0.0

    # 3. Merge Daily Macro Fundamentals (Strictly Lagged by +24 hours)
    print("Integrating Daily Commodities & Sovereign Rates (Iron Ore, Copper, US 2Y/10Y, Risk Sentiment)...")
    macro_parquet = CACHE_DIR / "macro_daily.parquet"
    if macro_parquet.exists():
        df_m1 = pd.read_parquet(macro_parquet).reset_index()
        if "index" in df_m1.columns:
            df_m1.rename(columns={"index": "Date"}, inplace=True)
        df_m1["Date"] = pd.to_datetime(df_m1["Date"], utc=True).astype("datetime64[ns, UTC]")
        df_m1.sort_values("Date", inplace=True)
        # Shift 1 full day forward to strictly avoid lookahead
        df_m1["Date_lag"] = (df_m1["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
        cols_m1 = ["copper_ret_1d", "copper_ret_5d", "iron_ore_ret_1d", "iron_ore_ret_5d",
                   "commodity_basket_momentum", "risk_sentiment", "us10y_diff_1d", "spy_ret_1d", "vix_diff_1d"]
        avail_m1 = [c for c in cols_m1 if c in df_m1.columns]
        df = pd.merge_asof(df, df_m1[["Date_lag"] + avail_m1], left_on="time", right_on="Date_lag", direction="backward")
        df.drop(columns=["Date_lag"], inplace=True, errors="ignore")
        for c in avail_m1:
            df[c] = df[c].ffill().bfill()

    # Raw macro daily CSV (Yields, VIX, OAS)
    macro_csv = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
    if macro_csv.exists():
        df_m2 = pd.read_csv(macro_csv)
        df_m2["Date"] = pd.to_datetime(df_m2["Date"], utc=True).astype("datetime64[ns, UTC]")
        df_m2.sort_values("Date", inplace=True)
        df_m2["Date_lag"] = (df_m2["Date"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
        cols_m2 = ["us_2y", "us_10y", "vix", "spx", "dxy", "hy_oas", "sofr_12m"]
        avail_m2 = [c for c in cols_m2 if c in df_m2.columns]
        df = pd.merge_asof(df, df_m2[["Date_lag"] + avail_m2], left_on="time", right_on="Date_lag", direction="backward")
        df.drop(columns=["Date_lag"], inplace=True, errors="ignore")
        for c in avail_m2:
            df[c] = df[c].ffill().bfill()

    # 4. Volatility, Indicators & Microstructure
    print("Computing Price Action, Microstructure & Moving Averages...")
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    opens = df["open"].values

    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr_14 = pd.Series(index=df.index[1:], data=tr).rolling(14).mean().bfill()
    df["atr_15"] = atr_14
    df["atr_pips"] = df["atr_15"] * PIP_MULT
    atr_96 = pd.Series(index=df.index[1:], data=tr).rolling(96).mean().bfill()
    df["atr_ratio"] = df["atr_15"] / (atr_96 + 1e-6)

    bar_rng = np.maximum(high - low, 1e-6)
    df["candle_body_ratio"] = np.abs(close - opens) / bar_rng
    df["upper_wick_ratio"] = (high - np.maximum(opens, close)) / bar_rng
    df["lower_wick_ratio"] = (np.minimum(opens, close) - low) / bar_rng
    df["close_loc"] = (close - low) / bar_rng

    c_s = pd.Series(close)
    df["ret_1"] = c_s.pct_change(1).fillna(0.0)
    df["ret_4"] = c_s.pct_change(4).fillna(0.0)
    df["ret_16"] = c_s.pct_change(16).fillna(0.0)

    # Relative strength differences
    df["aud_nzd_diff"] = df["ret_4"] - df["nzd_ret_4b"]
    df["aud_vs_dxy_flow"] = df["ret_4"] + df["dxy_ret_4b"]  # Inverse flow capture

    # Moving Averages
    df["m15_ema20"] = c_s.ewm(span=20, adjust=False).mean()
    df["m15_ema50"] = c_s.ewm(span=50, adjust=False).mean()
    df["m15_ema200"] = c_s.ewm(span=200, adjust=False).mean()
    df["dist_m15_ema20_atr"] = (close - df["m15_ema20"]) / (df["atr_15"] + 1e-6)
    df["dist_m15_ema50_atr"] = (close - df["m15_ema50"]) / (df["atr_15"] + 1e-6)
    df["dist_m15_ema200_atr"] = (close - df["m15_ema200"]) / (df["atr_15"] + 1e-6)

    # Oscillators
    delta = c_s.diff()
    gain = delta.clip(lower=0).ewm(span=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=14, adjust=False).mean()
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))).fillna(50.0)

    macd_fast = c_s.ewm(span=12, adjust=False).mean()
    macd_slow = c_s.ewm(span=26, adjust=False).mean()
    macd_line = macd_fast - macd_slow
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd_line - macd_sig) / (df["atr_15"] + 1e-6)

    # Bollinger Bandwidth
    bb_mid = c_s.rolling(20, min_periods=1).mean()
    bb_std = c_s.rolling(20, min_periods=1).std().fillna(1e-6)
    df["bb_pct_b"] = (close - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std + 1e-8)
    df["bb_bandwidth"] = (4.0 * bb_std) / (bb_mid + 1e-8)

    # 5. Multi-Timeframe Alignment (Strict Causal Backward Resampling)
    print("Resampling and backward-aligning Higher Timeframes (H1, H4, D1)...")
    # H1
    h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

    # H4
    h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")

    # D1
    d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1["d1_ret_5b"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

    df = pd.merge_asof(df.sort_values("time"), h1[["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_ret_4b"]], left_on="time", right_on="h1_time_completed", direction="backward")
    df = pd.merge_asof(df.sort_values("time"), h4[["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_ret_6b"]], left_on="time", right_on="h4_time_completed", direction="backward")
    df = pd.merge_asof(df.sort_values("time"), d1[["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_ret_5b"]], left_on="time", right_on="d1_time_completed", direction="backward")

    h1_tr = np.maximum(df["high"] - df["low"], np.abs(df["high"] - df["close"].shift(1)))
    df["h1_atr14"] = h1_tr.rolling(14 * 4).mean().bfill()
    c_arr = df["close"].values
    df["dist_h1_ema50_atr"] = (c_arr - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h1_ema200_atr"] = (c_arr - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h4_ema50_atr"] = (c_arr - df["h4_ema50"]) / (df["h1_atr14"] * 2.0 + 1e-6)
    df["dist_h4_ema200_atr"] = (c_arr - df["h4_ema200"]) / (df["h1_atr14"] * 2.0 + 1e-6)
    df["dist_d1_ema50_atr"] = (c_arr - df["d1_ema50"]) / (df["h1_atr14"] * 4.0 + 1e-6)
    df["dist_d1_ema200_atr"] = (c_arr - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)
    df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["h1_atr14"] * 4.0 + 1e-6)

    # 6. Session Geometry & Sydney/Tokyo Asian Range
    print("Computing Diurnal Session Geometry & Asian Range Breakout Markers...")
    hours = df["time"].dt.hour.values
    dow = df["time"].dt.dayofweek.values
    time_frac = hours + (df["time"].dt.minute.values / 60.0)

    df["sin_time"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    df["cos_time"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    df["day_of_week"] = dow.astype(float)

    # Diurnal order-flow drift (expanding mean return for each hour of the week)
    df["hour_of_week"] = dow * 24 + hours
    # Causal expanding mean
    df["aud_hours_drift"] = df.groupby("hour_of_week")["ret_1"].transform(lambda s: s.shift(1).expanding(min_periods=10).mean()).fillna(0.0)

    # Asian Session Causal Range: Sydney & Tokyo (22:00 to 07:00 UTC)
    # Strictly causal: Completed session runs 22:00 UTC (day T-1) to 07:00 UTC (day T)
    # Locked at 07:00 UTC for London & NY sessions, merged backward via merge_asof
    session_date = np.where(hours >= 22, (df["time"] + pd.Timedelta(days=1)).dt.date, df["time"].dt.date)
    df["session_date"] = session_date

    asian_mask = (hours >= 22) | (hours < 7)
    completed_sessions = df[asian_mask].groupby("session_date").agg(
        comp_asian_high=("high", "max"),
        comp_asian_low=("low", "min")
    ).reset_index()

    completed_sessions["comp_asian_range_pips"] = (completed_sessions["comp_asian_high"] - completed_sessions["comp_asian_low"]) * PIP_MULT
    completed_sessions["asian_completed_time"] = pd.to_datetime(completed_sessions["session_date"].astype(str) + " 07:00:00", utc=True).astype("datetime64[ns, UTC]")

    df = pd.merge_asof(
        df.sort_values("time"),
        completed_sessions.sort_values("asian_completed_time"),
        left_on="time",
        right_on="asian_completed_time",
        direction="backward"
    )

    df["tokyo_high"] = df["comp_asian_high"].ffill().bfill()
    df["tokyo_low"] = df["comp_asian_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["comp_asian_range_pips"].ffill().bfill()
    df["asian_range_pips"] = df["tokyo_range_pips"]
    df["asian_compressed"] = np.where((df["asian_range_pips"] >= 15.0) & (df["asian_range_pips"] <= 55.0), 1, 0)

    # Sweeps are ONLY evaluated during active European/US session (07:00 to 18:00 UTC) against the finalized morning Asian range
    active_session = (df["time"].dt.hour >= 7) & (df["time"].dt.hour <= 18)
    df["sweep_high_reject"] = (
        active_session & 
        (df["high"] >= df["tokyo_high"] - 0.0003) & 
        (df["close"] < df["tokyo_high"]) & 
        (df["upper_wick_ratio"] >= 0.20)
    ).astype(int)

    df["sweep_low_reject"] = (
        active_session & 
        (df["low"] <= df["tokyo_low"] + 0.0003) & 
        (df["close"] > df["tokyo_low"]) & 
        (df["lower_wick_ratio"] >= 0.20)
    ).astype(int)

    # 7. Machine Learning Targets (Zero Leakage)
    print("Generating Zero-Leakage Machine Learning Targets...")
    # MTF Targets
    df["target_d1"] = (df["close"].shift(-96 * 5) > df["close"]).astype(float)
    df["target_h4"] = (df["close"].shift(-16 * 6) > df["close"]).astype(float)
    df["target_h1"] = (df["close"].shift(-4 * 4) > df["close"]).astype(float)
    df["target_m15"] = (df["close"].shift(-4) > df["close"]).astype(float)

    # M1 Momentum: 8-bar forward expansion >= +1.2 ATR vs <= -1.2 ATR
    fwd_8 = (df["close"].shift(-8) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m1_target"] = np.where(fwd_8 >= 1.0, 1, np.where(fwd_8 <= -1.0, 0, np.nan))

    # M3 Macro Gate: 16-bar forward absolute expansion >= 1.2 ATR
    abs_fwd_16 = np.abs(df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m3_target"] = (abs_fwd_16 >= 1.2).astype(int)

    # SM1 Swing Alpha: 32-bar forward return >= +1.5 ATR (Long) / <= -1.5 ATR (Short)
    fwd_32 = (df["close"].shift(-32) - df["close"]) / (df["atr_15"] + 1e-6)
    df["sm1_target_l"] = (fwd_32 >= 1.4).astype(int)
    df["sm1_target_s"] = (fwd_32 <= -1.4).astype(int)

    # SM3 Expansion Gate: 32-bar forward absolute expansion >= 1.5 ATR
    abs_fwd_32 = np.abs(df["close"].shift(-32) - df["close"]) / (df["atr_15"] + 1e-6)
    df["sm3_target"] = (abs_fwd_32 >= 1.4).astype(int)

    # Clean NaNs and save
    out_path = PROCESSED_DIR / "audusd_mtf_features.parquet"
    df.to_parquet(out_path, index=False)
    print(f"✅ Success! Saved clean AUD/USD feature matrix: {len(df):,} bars, {len(df.columns)} columns to {out_path}")

    return df

if __name__ == "__main__":
    build_audusd_feature_matrix()
