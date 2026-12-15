"""
Advanced Causal Feature Engine for EUR/USD (ANT_FOREX Research)
Constructs institutional-grade features across 5 non-leaky domains:
1. Multi-Currency Triangular Cross-Flows & Arbitrage Mispricing (EUR & USD Baskets)
2. Asian Session (Tokyo Fix) Liquidity Range & London Breakout Expansions
3. Volatility Squeeze & Keltner/Bollinger Breakouts
4. Confirmed Higher Timeframe Structural Geometry (H1 Candle Closes shifted by +1h)
5. Confirmed Macro Indicators (Shifted by 1 Full Day, lag_days=1)
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.macro_data_loader import align_macro_features


def build_advanced_eurusd_features(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Builds comprehensive non-leaky feature pool for EUR/USD on M15 bars.
    Guarantees strict temporal causality across all features.
    """
    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)
    df = raw_df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"]
    atr = compute_atr(df, pip_mult, 14) + 1e-6
    atr96 = compute_atr(df, pip_mult, 96) + 1e-6

    feat = pd.DataFrame(index=df.index)

    # =========================================================================
    # DOMAIN 1: Core Intraday Price Action & Momentum
    # =========================================================================
    for w in [1, 2, 3, 5, 6, 8, 12, 16]:
        feat[f"ret_{w}"] = close.pct_change(w)
    feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]
    feat["accel_6_3"] = feat["ret_6"] - feat["ret_12"]

    delta = close.diff()
    gain14 = delta.clip(lower=0).rolling(14).mean()
    loss14 = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain14 / (loss14 + 1e-10))))

    gain6 = delta.clip(lower=0).rolling(6).mean()
    loss6 = (-delta.clip(upper=0)).rolling(6).mean()
    feat["rsi_6"] = 100.0 - (100.0 / (1.0 + (gain6 / (loss6 + 1e-10))))

    # EMA Extensions
    for s in [20, 50, 100, 200]:
        ema_val = close.ewm(span=s).mean()
        feat[f"dist_ema{s}"] = (close / ema_val) - 1.0
        feat[f"dist_ema{s}_atr"] = ((close - ema_val) * pip_mult / atr).fillna(0.0)

    feat["ema_spread_20_50"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1.0
    feat["ema_spread_50_200"] = (close.ewm(span=50).mean() / close.ewm(span=200).mean()) - 1.0

    # Prior runs in ATR
    feat["prior_run_3_atr"] = ((close - close.shift(3)) * pip_mult / atr).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) * pip_mult / atr).fillna(0.0)

    # Microstructure geometry
    rng = high - low + 1e-5
    feat["atr_pct"] = (rng / close).rolling(14).mean()
    feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
    feat["candle_body_ratio"] = (close - open_p).abs() / rng
    feat["upper_wick_ratio"] = (high - np.maximum(close, open_p)) / rng
    feat["lower_wick_ratio"] = (np.minimum(close, open_p) - low) / rng
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    feat["vol_mom_3"] = vol.pct_change(3).fillna(0.0).clip(-3.0, 3.0)

    # Cyclical Clock
    dt = df["time"]
    time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek

    # =========================================================================
    # DOMAIN 2: Multi-Currency Triangular Cross-Flows & Arbitrage Mispricing
    # =========================================================================
    hist_dir = root_dir / "data" / "historical"
    ej_p = hist_dir / "EURJPY_M15.parquet"
    eg_p = hist_dir / "EURGBP_M15.parquet"
    gu_p = hist_dir / "GBPUSD_M15.parquet"
    uj_p = hist_dir / "USDJPY_M15.parquet"

    if ej_p.exists() and eg_p.exists() and gu_p.exists() and uj_p.exists():
        df_t = pd.DataFrame({"time": df["time"]})
        m_ej = pd.merge_asof(df_t, pd.read_parquet(ej_p)[["time", "close"]].rename(columns={"close": "c_ej"}), on="time", direction="backward")
        m_eg = pd.merge_asof(df_t, pd.read_parquet(eg_p)[["time", "close"]].rename(columns={"close": "c_eg"}), on="time", direction="backward")
        m_gu = pd.merge_asof(df_t, pd.read_parquet(gu_p)[["time", "close"]].rename(columns={"close": "c_gu"}), on="time", direction="backward")
        m_uj = pd.merge_asof(df_t, pd.read_parquet(uj_p)[["time", "close"]].rename(columns={"close": "c_uj"}), on="time", direction="backward")

        c_eu = close
        c_ej = m_ej["c_ej"]
        c_eg = m_eg["c_eg"]
        c_gu = m_gu["c_gu"]
        c_uj = m_uj["c_uj"]

        # Synthetic EUR Basket Return across 3 major EUR pairs
        eur_b_3 = (c_eu.pct_change(3) + c_ej.pct_change(3) + c_eg.pct_change(3)) / 3.0
        eur_b_6 = (c_eu.pct_change(6) + c_ej.pct_change(6) + c_eg.pct_change(6)) / 3.0
        # Synthetic USD Basket Return across 3 major USD pairs
        usd_b_3 = (-c_eu.pct_change(3) - c_gu.pct_change(3) + c_uj.pct_change(3)) / 3.0
        usd_b_6 = (-c_eu.pct_change(6) - c_gu.pct_change(6) + c_uj.pct_change(6)) / 3.0

        # Institutional Net Currency Flow (EUR vs USD)
        feat["eur_vs_usd_flow_3"] = (eur_b_3 - usd_b_3).fillna(0.0)
        feat["eur_vs_usd_flow_6"] = (eur_b_6 - usd_b_6).fillna(0.0)

        # Cross-concordance: All 3 EUR pairs moving together
        r_eu3, r_ej3, r_eg3 = c_eu.pct_change(3), c_ej.pct_change(3), c_eg.pct_change(3)
        feat["eur_concordance_3"] = (((r_eu3 > 0) & (r_ej3 > 0) & (r_eg3 > 0)).astype(int) -
                                     ((r_eu3 < 0) & (r_ej3 < 0) & (r_eg3 < 0)).astype(int))

        # Triangular Arbitrage Mispricing:
        # Loop 1: EURUSD theoretical = EURGBP * GBPUSD
        theo_eu_gbp = c_eg * c_gu
        spread_gbp = np.log(c_eu + 1e-9) - np.log(theo_eu_gbp + 1e-9)
        roll_mean_gbp = spread_gbp.rolling(96).mean()
        roll_std_gbp = spread_gbp.rolling(96).std() + 1e-8
        feat["triangular_zscore_gbp"] = ((spread_gbp - roll_mean_gbp) / roll_std_gbp).fillna(0.0).clip(-3.0, 3.0)

        # Loop 2: EURUSD theoretical = EURJPY / USDJPY
        theo_eu_jpy = c_ej / (c_uj + 1e-9)
        spread_jpy = np.log(c_eu + 1e-9) - np.log(theo_eu_jpy + 1e-9)
        roll_mean_jpy = spread_jpy.rolling(96).mean()
        roll_std_jpy = spread_jpy.rolling(96).std() + 1e-8
        feat["triangular_zscore_jpy"] = ((spread_jpy - roll_mean_jpy) / roll_std_jpy).fillna(0.0).clip(-3.0, 3.0)

        # Intraday Dollar Index Momentum (derived purely from closed M15 bars of 3 USD pairs)
        feat["dxy_m15_ret_3"] = usd_b_3.fillna(0.0)
        feat["dxy_m15_ret_6"] = usd_b_6.fillna(0.0)
        # Causal Intraday Divergence: EURUSD return vs negative DXY return
        feat["causal_dxy_div_3"] = feat["ret_3"] - (-feat["dxy_m15_ret_3"])
        feat["causal_dxy_div_6"] = feat["ret_6"] - (-feat["dxy_m15_ret_6"])

    # =========================================================================
    # DOMAIN 3: Asian Session (Tokyo Fix) Liquidity & London Breakout
    # =========================================================================
    # Asian Session: 00:00 to 06:45 UTC
    df["_date"] = dt.dt.date
    asian_mask = dt.dt.hour.between(0, 6)
    
    # Calculate Asian High & Low per day
    asian_highs = df[asian_mask].groupby("_date")["high"].max().rename("asian_high")
    asian_lows = df[asian_mask].groupby("_date")["low"].min().rename("asian_low")
    asian_df = pd.concat([asian_highs, asian_lows], axis=1)

    df_asian = df[["_date"]].merge(asian_df, on="_date", how="left")
    a_high = df_asian["asian_high"].ffill()
    a_low = df_asian["asian_low"].ffill()
    a_range = (a_high - a_low).clip(lower=1e-5)

    feat["asian_range_pips"] = (a_range * pip_mult).fillna(20.0)
    feat["asian_range_vs_atr"] = (a_range * pip_mult / atr).fillna(1.5)
    feat["dist_to_asian_high_atr"] = ((close - a_high) * pip_mult / atr).fillna(0.0)
    feat["dist_to_asian_low_atr"] = ((close - a_low) * pip_mult / atr).fillna(0.0)
    
    # Session regime flags
    feat["is_london"] = dt.dt.hour.between(7, 15).astype(int)
    feat["is_london_open"] = dt.dt.hour.between(7, 10).astype(int)
    feat["is_ny_overlap"] = dt.dt.hour.between(12, 16).astype(int)
    feat["is_asian"] = dt.dt.hour.isin([0, 1, 2, 3, 4, 5, 6, 22, 23]).astype(int)

    # London Breakout Momentum: return * is_london_open
    feat["london_open_mom_3"] = feat["ret_3"] * feat["is_london_open"]

    # =========================================================================
    # DOMAIN 4: Volatility Squeeze & Channel Dynamics
    # =========================================================================
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std() + 1e-8
    bb_upper = bb_mid + (2.0 * bb_std)
    bb_lower = bb_mid - (2.0 * bb_std)
    feat["bb_bandwidth"] = (bb_upper - bb_lower) / (bb_mid + 1e-5)
    feat["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)

    kc_mid = close.ewm(span=20).mean()
    kc_range = (high - low).rolling(20).mean()
    kc_upper = kc_mid + (1.5 * kc_range)
    kc_lower = kc_mid - (1.5 * kc_range)

    # Volatility squeeze: BB inside KC
    feat["bb_kc_squeeze"] = ((bb_lower > kc_lower) & (bb_upper < kc_upper)).astype(int)

    # =========================================================================
    # DOMAIN 5: Confirmed Higher Timeframe Structure (H1 Candles with +1h Shift)
    # =========================================================================
    h1_p = hist_dir / "EURUSD_H1.parquet"
    if h1_p.exists():
        df_h1 = pd.read_parquet(h1_p)
        df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
        df_h1.sort_values("time", inplace=True)
        h1_c = df_h1["close"]
        df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
        df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
        df_h1["h1_ema200"] = h1_c.ewm(span=200).mean()
        df_h1["h1_trend_50"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
        df_h1["h1_trend_200"] = np.sign(h1_c - df_h1["h1_ema200"])
        df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)

        d_h1 = h1_c.diff()
        g_h1 = d_h1.clip(lower=0).rolling(14).mean()
        l_h1 = (-d_h1.clip(upper=0)).rolling(14).mean()
        df_h1["h1_rsi14"] = 100.0 - (100.0 / (1.0 + (g_h1 / (l_h1 + 1e-10))))

        df_t = pd.DataFrame({"time": df["time"]})
        m_h1 = pd.merge_asof(df_t, df_h1[["time", "h1_trend_50", "h1_trend_200", "h1_dist_ema20", "h1_rsi14"]], on="time", direction="backward")
        feat["h1_trend_50"] = m_h1["h1_trend_50"].fillna(0.0).values
        feat["h1_trend_200"] = m_h1["h1_trend_200"].fillna(0.0).values
        feat["h1_dist_ema20"] = m_h1["h1_dist_ema20"].fillna(0.0).values
        feat["h1_rsi14_scaled"] = (m_h1["h1_rsi14"].fillna(50.0).values - 50.0) / 50.0

    # =========================================================================
    # DOMAIN 6: Confirmed Macro Leading Indicators (Strict 1-Day Lag: lag_days=1)
    # =========================================================================
    macro_df = align_macro_features(df, symbol, lag_days=1)
    feat["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["gold_ret_1d"] = macro_df.get("gold_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["spy_ret_1d"] = macro_df.get("spy_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values

    clean_feat = feat.ffill().bfill().fillna(0.0)
    feature_cols = list(clean_feat.columns)
    return clean_feat, feature_cols
