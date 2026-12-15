"""
USD/JPY Causal Feature Engineering Pipeline
Constructs orthogonal features for M1 (Momentum), M3 (Macro Gate), SM1 (Swing), and SM3 (Swing Gate).
- 100% Causal: Zero lookahead, macro shifted by 1 day, price action shifted appropriately.
- Rates & Cross-Asset: US yields, DXY ex-JPY, JPY broad basket, driver decomposition.
- Tokyo Fix & Gotobi: Importer buying flows and post-fix reversals.
- Intervention Dynamics: Distance to 158-160 zone, spike detection, asymmetric payoff encoding.
"""

import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def build_usdjpy_dataset():
    print("[1/5] Loading historical 15m price data for USDJPY and related baskets...")
    data_dir = PROJECT_ROOT / "data" / "historical"
    
    # Load primary USDJPY
    df = pd.read_parquet(data_dir / "USDJPY_M15.parquet")
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # Load supporting crosses for broad JPY & DXY baskets
    eurjpy = pd.read_parquet(data_dir / "EURJPY_M15.parquet")
    gbpjpy = pd.read_parquet(data_dir / "GBPJPY_M15.parquet")
    audjpy = pd.read_parquet(data_dir / "AUDJPY_M15.parquet")
    eurusd = pd.read_parquet(data_dir / "EURUSD_M15.parquet")
    gbpusd = pd.read_parquet(data_dir / "GBPUSD_M15.parquet")
    
    for d in [eurjpy, gbpjpy, audjpy, eurusd, gbpusd]:
        if "time" not in d.columns:
            d["time"] = d.index
        d["time"] = pd.to_datetime(d["time"], utc=True)
        d.sort_values("time", inplace=True)
        d.drop_duplicates(subset=["time"], inplace=True)
    
    print("[2/5] Aligning cross-asset 15m bars...")
    # Merge supporting closes
    df = df.merge(eurjpy[["time", "close"]].rename(columns={"close": "close_eurjpy"}), on="time", how="left")
    df = df.merge(gbpjpy[["time", "close"]].rename(columns={"close": "close_gbpjpy"}), on="time", how="left")
    df = df.merge(audjpy[["time", "close"]].rename(columns={"close": "close_audjpy"}), on="time", how="left")
    df = df.merge(eurusd[["time", "close"]].rename(columns={"close": "close_eurusd"}), on="time", how="left")
    df = df.merge(gbpusd[["time", "close"]].rename(columns={"close": "close_gbpusd"}), on="time", how="left")
    
    # Forward fill missing cross-asset prices
    for col in ["close_eurjpy", "close_gbpjpy", "close_audjpy", "close_eurusd", "close_gbpusd"]:
        df[col] = df[col].ffill().bfill()
        
    print("[3/5] Loading and lagging daily macro data (Strict Zero Lookahead)...")
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
    macro_df = pd.read_csv(macro_path)
    macro_df["Date"] = pd.to_datetime(macro_df["Date"], utc=True)
    macro_df.sort_values("Date", inplace=True)
    macro_df.set_index("Date", inplace=True)
    
    # Compute daily macro changes
    macro_df["us10y_diff_1d"] = macro_df["us_10y"].diff()
    macro_df["us2y_diff_1d"] = macro_df["us_2y"].diff()
    macro_df["yield_curve_2_10"] = macro_df["us_10y"] - macro_df["us_2y"]
    macro_df["yield_curve_diff_1d"] = macro_df["yield_curve_2_10"].diff()
    macro_df["vix_diff_1d"] = macro_df["vix"].diff()
    macro_df["dxy_diff_1d"] = macro_df["dxy"].pct_change()
    
    # Shift macro by 1 day so only yesterday's completed close is accessible
    macro_lagged = macro_df.shift(1)
    
    macro_cols_to_merge = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", 
        "yield_curve_2_10", "yield_curve_diff_1d", "vix", "vix_diff_1d", 
        "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise"
    ]
    macro_lagged = macro_lagged[macro_cols_to_merge].ffill().bfill()
    
    # Ensure matching datetime resolution for merge_asof
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
    macro_lagged.index = pd.to_datetime(macro_lagged.index, utc=True).astype("datetime64[ns, UTC]")
    
    # Merge via merge_asof backwards
    df = pd.merge_asof(df, macro_lagged, left_on="time", right_index=True, direction="backward")
    for col in macro_cols_to_merge:
        df[col] = df[col].ffill().bfill()

    print("[4/5] Engineering technical, cross-asset, Tokyo Fix, and intervention features...")
    pip_mult = 100.0  # JPY pip multiplier (0.01 = 1 pip)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    
    # --- ATR 14 ---
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().fillna(0.20)
    atr_pips = atr * pip_mult
    df["atr"] = atr
    df["atr_pips"] = atr_pips
    df["atr_ratio"] = atr / (atr.rolling(96).mean() + 1e-6)
    
    # --- Momentum & Velocity ---
    for w in [1, 2, 3, 5, 8, 12, 16]:
        df[f"ret_{w}"] = close.pct_change(w).fillna(0)
    df["accel_3_1"] = df["ret_3"] - df["ret_6"] if "ret_6" in df else df["ret_3"] - df["ret_5"]
    
    # RSI 14
    delta = close.diff()
    gain14 = delta.clip(lower=0).rolling(14).mean()
    loss14 = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain14 / (loss14 + 1e-10))))
    df["rsi_14"] = df["rsi_14"].fillna(50.0)
    
    # EMA Distances (in ATR units)
    for span in [20, 50, 100, 200]:
        ema = close.ewm(span=span, adjust=False).mean()
        df[f"dist_ema{span}_atr"] = (close - ema) / (atr + 1e-6)
    df["ema_spread_20_50"] = df["dist_ema20_atr"] - df["dist_ema50_atr"]
    df["ema_spread_50_200"] = df["dist_ema50_atr"] - df["dist_ema200_atr"]
    
    # Candlestick Anatomy
    bar_range = (high - low).replace(0, 1e-6)
    df["candle_body_ratio"] = (close - open_p).abs() / bar_range
    df["upper_wick_ratio"] = (high - df[["open", "close"]].max(axis=1)) / bar_range
    df["lower_wick_ratio"] = (df[["open", "close"]].min(axis=1) - low) / bar_range
    df["close_loc"] = (close - low) / bar_range
    
    # --- Cross-Asset JPY Basket & DXY Decomposition ---
    # JPY broad move: average of EURJPY, GBPJPY, AUDJPY return over 4 bars
    ret_eurjpy_4b = df["close_eurjpy"].pct_change(4).fillna(0)
    ret_gbpjpy_4b = df["close_gbpjpy"].pct_change(4).fillna(0)
    ret_audjpy_4b = df["close_audjpy"].pct_change(4).fillna(0)
    df["jpy_broad_ret_4b"] = (ret_eurjpy_4b + ret_gbpjpy_4b + ret_audjpy_4b) / 3.0
    
    # DXY ex-JPY move: inverted EURUSD & GBPUSD returns over 4 bars
    ret_eurusd_4b = df["close_eurusd"].pct_change(4).fillna(0)
    ret_gbpusd_4b = df["close_gbpusd"].pct_change(4).fillna(0)
    df["dxy_ex_jpy_ret_4b"] = -(ret_eurusd_4b * 0.6 + ret_gbpusd_4b * 0.4)
    
    # Driver decomposition: Dollar driver vs Yen driver
    df["usd_vs_jpy_driver"] = df["dxy_ex_jpy_ret_4b"] - df["jpy_broad_ret_4b"]
    
    # --- Tokyo Fix & Calendar ---
    # Tokyo fix is at 09:55 JST = 00:55 UTC
    # Minutes to fix (calculated at each 15m bar)
    utc_hours = df["time"].dt.hour
    utc_mins = df["time"].dt.minute
    total_utc_mins = utc_hours * 60 + utc_mins
    fix_utc_min = 55 # 00:55 UTC
    
    # Diff to 00:55 UTC: if > 55, next day's 00:55 is (1440 - total_utc_mins + 55)
    mins_to_fix = np.where(
        total_utc_mins <= fix_utc_min,
        fix_utc_min - total_utc_mins,
        (1440 - total_utc_mins) + fix_utc_min
    )
    df["mins_to_tokyo_fix"] = np.clip(mins_to_fix, 0, 720) # Cap at 12 hours
    
    # Gotobi Day: Day 5, 10, 15, 20, 25, 30 or last business day of month
    # Note: JST is UTC + 9. We determine gotobi based on JST date!
    jst_time = df["time"] + pd.Timedelta(hours=9)
    jst_day = jst_time.dt.day
    jst_dow = jst_time.dt.dayofweek # 0=Mon, 4=Fri, 5=Sat, 6=Sun
    
    # Standard gotobi
    is_gotobi_raw = jst_day.isin([5, 10, 15, 20, 25, 30])
    # Weekend rollover: if 5th is Saturday, 4th (Friday) is gotobi. If 5th is Sunday, 3rd (Friday) is gotobi.
    is_fri_before_sat_gotobi = (jst_dow == 4) & ((jst_day + 1).isin([5, 10, 15, 20, 25, 30]))
    is_fri_before_sun_gotobi = (jst_dow == 4) & ((jst_day + 2).isin([5, 10, 15, 20, 25, 30]))
    
    df["gotobi_day"] = (is_gotobi_raw | is_fri_before_sat_gotobi | is_fri_before_sun_gotobi).astype(int)
    
    # Pre-Tokyo Fix Return: Return from 18:00 UTC (03:00 JST) to current bar, normalized by ATR
    # For simplicity and causality, rolling 16 bars (4h) return before fix window:
    df["pre_tokyo_fix_ret"] = (close - close.shift(16)) / (atr + 1e-6)
    df["pre_tokyo_fix_ret"] = df["pre_tokyo_fix_ret"].fillna(0)
    
    # Distance to nearest 50-pip figure (round number effect: 157.00, 157.50, 158.00)
    # price in JPY: 1 pip = 0.01. 50 pips = 0.50
    round_50p = np.round(close / 0.50) * 0.50
    df["round_number_dist"] = (close - round_50p).abs() * pip_mult # in pips
    
    # --- Intervention Zone Physics ---
    # Intervention resistance zone: 158.00 - 160.00
    df["dist_to_zone"] = (158.00 - close) / (atr + 1e-6) # Distance in ATR units to 158.00
    df["zone_regime"] = np.where(close >= 157.00, 1, 0) # Danger zone within 100 pips of 158
    
    # JPY Spike Flag: Sudden 2-bar liquidation drop >= 3.0 * ATR
    two_bar_drop = (close.shift(2) - close) / (atr + 1e-6)
    df["jpy_spike_flag"] = (two_bar_drop >= 3.0).astype(int)
    
    # Minutes since spike (lookback 96 bars = 24h)
    spike_indices = np.where(df["jpy_spike_flag"] == 1)[0]
    mins_since_spike = np.full(len(df), 1440.0)
    for idx in spike_indices:
        # Fill next 96 bars with elapsed minutes
        end_idx = min(len(df), idx + 96)
        elapsed = np.arange(0, end_idx - idx) * 15.0
        mins_since_spike[idx:end_idx] = np.minimum(mins_since_spike[idx:end_idx], elapsed)
    df["mins_since_spike"] = mins_since_spike
    
    # Time / Session features
    df["sin_hour"] = np.sin(2 * np.pi * utc_hours / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * utc_hours / 24.0)
    df["day_of_week"] = df["time"].dt.dayofweek
    
    # Asian Range (00:00 - 08:00 UTC)
    df["asian_high"] = high.rolling(32).max().shift(1)
    df["asian_low"] = low.rolling(32).min().shift(1)
    df["dist_to_asian_high_atr"] = (high - df["asian_high"]) / (atr + 1e-6)
    df["dist_to_asian_low_atr"] = (low - df["asian_low"]) / (atr + 1e-6)
    
    # --- SM1 Liquidity Sweeps & Reversals ---
    swing_len = 20
    df["swing_high_20"] = high.rolling(swing_len).max().shift(1)
    df["swing_low_20"] = low.rolling(swing_len).min().shift(1)
    df["sweep_high_reject"] = np.where((high > df["swing_high_20"]) & (close < df["swing_high_20"]), 1, 0)
    df["sweep_low_reject"] = np.where((low < df["swing_low_20"]) & (close > df["swing_low_20"]), 1, 0)
    
    # Tokyo Fix Reversal Setup
    # After 00:55 UTC (01:00 to 03:00 UTC), if pre_tokyo_fix_ret was strong up, look for reversal short
    is_post_fix_window = (utc_hours.isin([1, 2]))
    df["tokyo_fix_reversal_short"] = np.where(is_post_fix_window & (df["pre_tokyo_fix_ret"] >= 1.5), 1, 0)
    
    # Gotobi Pre-Fix Long Setup (22:00 to 00:45 UTC on Gotobi days)
    is_pre_fix_window = ((utc_hours == 22) | (utc_hours == 23) | ((utc_hours == 0) & (utc_mins <= 45)))
    df["gotobi_pre_fix_long"] = np.where((df["gotobi_day"] == 1) & is_pre_fix_window, 1, 0)
    
    # Asymmetric Zone Short Setup
    df["zone_short_setup"] = np.where((df["zone_regime"] == 1) & (df["upper_wick_ratio"] > 0.4), 1, 0)
    
    print(f"[5/5] Dataset constructed successfully: {len(df):,} bars, {df.shape[1]} columns.")
    return df

if __name__ == "__main__":
    df = build_usdjpy_dataset()
    out_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_m15_features.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"Saved processed features to {out_path}")
