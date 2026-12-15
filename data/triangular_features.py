"""
Cross-Asset & Triangular Confluence Feature Engine (ANT_FOREX)
Extracts strictly orthogonal features for Model 3 (Adverse Selection & Execution Arbiter):
Supports EURUSD, USDJPY, AUDUSD, GBPUSD, and EURGBP.
- Synthetic Crosses: EURGBP, EURJPY, GBPJPY, EURAUD, AUDJPY
- Intraday ICE-Style Dollar Index (DXY Proxy)
- Triangular Currency Flow Concordance & Divergence
- Sovereign Carry / Macro Sentiment Alignment
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORICAL_DIR = PROJECT_ROOT / "data" / "historical"

MODEL3_UNIVERSAL_COLS = [
    # DXY Dollar Index Proxy Dynamics
    "dxy_ret_1", "dxy_ret_3", "dxy_ret_6", "dxy_ret_12",
    "dxy_dist_ema20", "dxy_dist_ema50", "dxy_breakout_20", "dxy_rsi14",
    # Primary Cross & Basket Dynamics
    "cross_ret_1", "cross_ret_3", "cross_ret_6", "cross_ret_12",
    "cross_dist_ema20", "cross_dist_ema50", "cross_rsi14",
    # Triangular Concordance & Multi-Currency Flow
    "triangular_concordance_1", "triangular_concordance_3",
    "currency_relative_strength_3", "basket_flow_divergence_3"
]

MODEL3_FEATURE_COLS = MODEL3_UNIVERSAL_COLS


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


_AUX_CACHE: Dict[str, pd.DataFrame] = {}

def get_aux_pair_data(ap: str, tf_upper: str) -> Optional[pd.DataFrame]:
    cache_key = f"{ap}_{tf_upper}"
    if cache_key in _AUX_CACHE:
        return _AUX_CACHE[cache_key]
    p_path = HISTORICAL_DIR / f"{ap}_{tf_upper}.parquet"
    if p_path.exists():
        try:
            adf = pd.read_parquet(p_path)[["time", "close"]].copy()
            adf["time"] = pd.to_datetime(adf["time"], utc=True).astype("datetime64[ms, UTC]")
            adf.rename(columns={"close": f"{ap.lower()}_close"}, inplace=True)
            adf.sort_values("time", inplace=True)
            _AUX_CACHE[cache_key] = adf
            return adf
        except Exception:
            pass
    return None


def build_triangular_features(
    base_df: pd.DataFrame,
    symbol: str = "EURUSD",
    timeframe: str = "M15"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Builds strictly orthogonal cross-asset & triangular features aligned to the base DataFrame.
    Guarantees zero overlap with single-pair momentum/volatility features used by Model 1 and Model 2.
    """
    if base_df.empty:
        empty_feat = pd.DataFrame(columns=MODEL3_UNIVERSAL_COLS, index=base_df.index)
        return empty_feat, MODEL3_UNIVERSAL_COLS

    df = base_df.copy()
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)

    norm_sym = symbol.replace("_", "").upper()
    tf_upper = timeframe.upper()

    # Load synchronized auxiliary historical pairs if available
    aux_candidates = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "EURGBP", "EURJPY", "NZDUSD"]
    aux_pairs = [p for p in aux_candidates if p != norm_sym]

    # Merge auxiliary pairs via asof merge to ensure exact time alignment
    merged = df.copy()
    merged["time"] = pd.to_datetime(merged["time"], utc=True).astype("datetime64[ms, UTC]")
    for ap in aux_pairs:
        adf = get_aux_pair_data(ap, tf_upper)
        if adf is not None:
            merged = pd.merge_asof(
                merged,
                adf,
                on="time",
                direction="backward"
            )

    # Resolve close price series
    c_base = merged["close"]
    eurusd_c = c_base if norm_sym == "EURUSD" else merged.get("eurusd_close", pd.Series(1.0850, index=merged.index)).ffill().bfill()
    gbpusd_c = c_base if norm_sym == "GBPUSD" else merged.get("gbpusd_close", pd.Series(1.2950, index=merged.index)).ffill().bfill()
    usdjpy_c = c_base if norm_sym == "USDJPY" else merged.get("usdjpy_close", pd.Series(152.00, index=merged.index)).ffill().bfill()
    audusd_c = c_base if norm_sym == "AUDUSD" else merged.get("audusd_close", pd.Series(0.6550, index=merged.index)).ffill().bfill()
    nzdusd_c = c_base if norm_sym == "NZDUSD" else merged.get("nzdusd_close", pd.Series(0.6000, index=merged.index)).ffill().bfill()
    eurgbp_c = c_base if norm_sym == "EURGBP" else merged.get("eurgbp_close", (eurusd_c / gbpusd_c)).ffill().bfill()
    eurjpy_c = c_base if norm_sym == "EURJPY" else merged.get("eurjpy_close", (eurusd_c * usdjpy_c)).ffill().bfill()

    feat_df = pd.DataFrame(index=merged.index)

    # 1. Intraday ICE-Style Dollar Index (DXY Proxy)
    dxy_raw = (eurusd_c ** -0.576) * (usdjpy_c ** 0.136) * (gbpusd_c ** -0.119) * (audusd_c ** -0.05)
    dxy_baseline = dxy_raw.iloc[:100].mean() if len(dxy_raw) >= 100 else dxy_raw.mean()
    dxy = (dxy_raw / (dxy_baseline + 1e-8)) * 100.0

    feat_df["dxy_ret_1"] = dxy.pct_change(1)
    feat_df["dxy_ret_3"] = dxy.pct_change(3)
    feat_df["dxy_ret_6"] = dxy.pct_change(6)
    feat_df["dxy_ret_12"] = dxy.pct_change(12)

    dxy_ema20 = dxy.ewm(span=20).mean()
    dxy_ema50 = dxy.ewm(span=50).mean()
    feat_df["dxy_dist_ema20"] = (dxy / dxy_ema20) - 1.0
    feat_df["dxy_dist_ema50"] = (dxy / dxy_ema50) - 1.0

    dxy_h20 = dxy.rolling(20).max().shift(1)
    dxy_l20 = dxy.rolling(20).min().shift(1)
    feat_df["dxy_breakout_20"] = np.where(dxy > dxy_h20, 1.0, np.where(dxy < dxy_l20, -1.0, 0.0))
    feat_df["dxy_rsi14"] = _compute_rsi(dxy, 14)

    # 2. Pair-Specific Key Cross Rate Selection
    if norm_sym == "USDJPY":
        # Key cross: EURJPY = EURUSD * USDJPY (Global Yen carry trade indicator)
        cross_series = eurusd_c * usdjpy_c
        primary_curr_ret = usdjpy_c.pct_change(3)
        secondary_curr_ret = (gbpusd_c * usdjpy_c).pct_change(3) # GBPJPY
        basket_ret_3 = (cross_series.pct_change(3) + secondary_curr_ret) / 2.0
    elif norm_sym in ("GBPJPY", "EURJPY"):
        # Key cross for Yen crosses: Synthetic cross vs complementary Yen cross
        cross_series = (gbpusd_c * usdjpy_c) if norm_sym == "GBPJPY" else (eurusd_c * usdjpy_c)
        primary_curr_ret = cross_series.pct_change(3)
        secondary_curr_ret = (eurusd_c * usdjpy_c).pct_change(3) if norm_sym == "GBPJPY" else (gbpusd_c * usdjpy_c).pct_change(3)
        basket_ret_3 = (primary_curr_ret + secondary_curr_ret) / 2.0
    elif norm_sym == "USDCAD":
        # Key cross: Direct DXY Dollar momentum vs commodity basket
        cross_series = dxy
        primary_curr_ret = c_base.pct_change(3)
        secondary_curr_ret = audusd_c.pct_change(3)
        basket_ret_3 = (eurusd_c.pct_change(3) + gbpusd_c.pct_change(3)) / 2.0
    elif norm_sym in ("XAUUSD", "GOLD"):
        # Key cross: Real dollar debasement momentum (Inverse DXY)
        cross_series = (100.0 / (dxy + 1e-5)) * 100.0
        primary_curr_ret = c_base.pct_change(3)
        secondary_curr_ret = audusd_c.pct_change(3)
        basket_ret_3 = (eurusd_c.pct_change(3) + usdjpy_c.pct_change(3)) / 2.0
    elif norm_sym == "AUDUSD":
        # Key cross: EURAUD = EURUSD / AUDUSD (Risk sentiment / European vs Commodity flow)
        cross_series = eurusd_c / audusd_c
        primary_curr_ret = audusd_c.pct_change(3)
        secondary_curr_ret = (audusd_c * usdjpy_c).pct_change(3) # AUDJPY
        basket_ret_3 = (eurusd_c.pct_change(3) + gbpusd_c.pct_change(3)) / 2.0
    elif norm_sym == "EURGBP":
        # Key cross: EURUSD vs GBPUSD triangular alignment
        cross_series = eurusd_c / (gbpusd_c + 1e-8)
        primary_curr_ret = eurusd_c.pct_change(3)
        secondary_curr_ret = gbpusd_c.pct_change(3)
        basket_ret_3 = (primary_curr_ret - secondary_curr_ret)
    elif norm_sym == "AUDNZD":
        # Key cross: Triangular flow between AUDUSD and NZDUSD
        cross_series = audusd_c / (nzdusd_c + 1e-8)
        primary_curr_ret = audusd_c.pct_change(3)
        secondary_curr_ret = nzdusd_c.pct_change(3)
        basket_ret_3 = (primary_curr_ret - secondary_curr_ret)
    elif norm_sym == "GBPUSD":
        # Key cross: EURGBP = EURUSD / GBPUSD and GBPJPY = GBPUSD * USDJPY
        cross_series = eurgbp_c
        primary_curr_ret = gbpusd_c.pct_change(3)
        secondary_curr_ret = (gbpusd_c * usdjpy_c).pct_change(3) # GBPJPY momentum
        basket_ret_3 = (eurusd_c.pct_change(3) + audusd_c.pct_change(3)) / 2.0
    else:  # EURUSD or default
        # Key cross: EURGBP = EURUSD / GBPUSD
        cross_series = eurgbp_c
        primary_curr_ret = eurusd_c.pct_change(3)
        secondary_curr_ret = gbpusd_c.pct_change(3)
        basket_ret_3 = (eurusd_c.pct_change(3) + gbpusd_c.pct_change(3) + audusd_c.pct_change(3)) / 3.0

    # Cross dynamics
    feat_df["cross_ret_1"] = cross_series.pct_change(1)
    feat_df["cross_ret_3"] = cross_series.pct_change(3)
    feat_df["cross_ret_6"] = cross_series.pct_change(6)
    feat_df["cross_ret_12"] = cross_series.pct_change(12)

    c_ema20 = cross_series.ewm(span=20).mean()
    c_ema50 = cross_series.ewm(span=50).mean()
    feat_df["cross_dist_ema20"] = (cross_series / c_ema20) - 1.0
    feat_df["cross_dist_ema50"] = (cross_series / c_ema50) - 1.0
    feat_df["cross_rsi14"] = _compute_rsi(cross_series, 14)

    # 3. Triangular Flow Concordance & Divergence
    if norm_sym in ("USDJPY", "GBPJPY", "EURJPY"):
        # For Yen pairs, Bullish confluence: Base strengthening AND JPY weakening (Yen basket down)
        feat_df["triangular_concordance_1"] = np.sign(feat_df["cross_ret_1"]) + np.sign(usdjpy_c.pct_change(1))
        feat_df["triangular_concordance_3"] = np.sign(feat_df["cross_ret_3"]) + np.sign(usdjpy_c.pct_change(3))
        feat_df["currency_relative_strength_3"] = primary_curr_ret - secondary_curr_ret
        feat_df["basket_flow_divergence_3"] = primary_curr_ret - basket_ret_3
    elif norm_sym == "USDCAD":
        # Bullish USDCAD: DXY strengthening AND commodity currencies weakening
        feat_df["triangular_concordance_1"] = np.sign(feat_df["dxy_ret_1"]) - np.sign(audusd_c.pct_change(1))
        feat_df["triangular_concordance_3"] = np.sign(feat_df["dxy_ret_3"]) - np.sign(audusd_c.pct_change(3))
        feat_df["currency_relative_strength_3"] = primary_curr_ret - feat_df["dxy_ret_3"]
        feat_df["basket_flow_divergence_3"] = primary_curr_ret - basket_ret_3

        # USDCAD-Specific Specialized Feature Suite
        pip_mult = 10000.0
        prev_c = np.roll(c_base.values, 1)
        prev_c[0] = merged["open"].iloc[0] if "open" in merged.columns else c_base.iloc[0]
        high_vals = merged["high"].values if "high" in merged.columns else c_base.values
        low_vals = merged["low"].values if "low" in merged.columns else c_base.values
        tr = np.maximum(high_vals - low_vals, np.maximum(np.abs(high_vals - prev_c), np.abs(low_vals - prev_c))) * pip_mult
        atr_14 = pd.Series(tr, index=merged.index).ewm(span=14, adjust=False).mean()
        feat_df["atr_relative"] = atr_14 / atr_14.rolling(96).mean().fillna(atr_14)

        # Anti-Exhaustion & Anti-Chase Features
        ema20 = c_base.ewm(span=20, adjust=False).mean()
        ema50 = c_base.ewm(span=50, adjust=False).mean()
        ema200 = c_base.ewm(span=200, adjust=False).mean()

        feat_df["dist_ema20_atr"] = ((c_base - ema20) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema50_atr"] = ((c_base - ema50) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema200_atr"] = ((c_base - ema200) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_3_atr"] = ((c_base - c_base.shift(3)) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_6_atr"] = ((c_base - c_base.shift(6)) * pip_mult) / atr_14.replace(0, 1.0)

        # Bar Geometry / Rejection Wicks
        if "high" in merged.columns and "low" in merged.columns and "open" in merged.columns:
            open_vals = merged["open"]
            candle_range = (merged["high"] - merged["low"]).replace(0, 0.0001)
            body_top = np.maximum(open_vals, c_base)
            body_bottom = np.minimum(open_vals, c_base)
            feat_df["upper_wick_ratio"] = (merged["high"] - body_top) / candle_range
            feat_df["lower_wick_ratio"] = (body_bottom - merged["low"]) / candle_range
            feat_df["bar_range_vs_atr"] = ((merged["high"] - merged["low"]) * pip_mult) / atr_14.replace(0, 1.0)
        else:
            feat_df["upper_wick_ratio"] = 0.0
            feat_df["lower_wick_ratio"] = 0.0
            feat_df["bar_range_vs_atr"] = 1.0

        # Macro Yield, Volatility & WTI Crude Drivers
        try:
            from data.macro_data_loader import align_macro_features
            macro_df = align_macro_features(merged, "USDCAD")
            feat_df["dxy_ret_1d"] = macro_df.get("dxy_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=merged.index))
            feat_df["crude_ret_1d"] = macro_df.get("crude_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["crude_ret_5d"] = macro_df.get("crude_ret_5d", pd.Series(0.0, index=merged.index))
            feat_df["usdcad_vs_crude_divergence"] = macro_df.get("usdcad_vs_crude_divergence", pd.Series(0.0, index=merged.index))
        except Exception:
            feat_df["dxy_ret_1d"] = 0.0
            feat_df["us10y_diff_1d"] = 0.0
            feat_df["vix_diff_1d"] = 0.0
            feat_df["risk_sentiment"] = 0.0
            feat_df["crude_ret_1d"] = 0.0
            feat_df["crude_ret_5d"] = 0.0
            feat_df["usdcad_vs_crude_divergence"] = 0.0

        # Pure Trade-Relative Macro & Commodity Interactions (Orthogonal Model 3)
        trade_dir = feat_df.get("trade_direction", 1)
        feat_df["crude_tailwind_1d"] = trade_dir * (-feat_df["crude_ret_1d"])
        feat_df["crude_tailwind_5d"] = trade_dir * (-feat_df["crude_ret_5d"])
        feat_df["dxy_tailwind"] = trade_dir * feat_df["dxy_ret_1d"]
        feat_df["yield_tailwind"] = trade_dir * feat_df["us10y_diff_1d"]
        feat_df["sentiment_alignment"] = trade_dir * (-feat_df["risk_sentiment"])
        feat_df["vix_shock_magnitude"] = feat_df["vix_diff_1d"].abs()

        # North American Institutional Macro Clocks
        time_series = pd.to_datetime(merged["time"], utc=True)
        utc_hours = time_series.dt.hour
        day_of_week = time_series.dt.dayofweek
        feat_df["hour"] = utc_hours
        feat_df["is_na_macro_release"] = (utc_hours == 13).astype(float)
        feat_df["is_boc_rate_window"] = ((utc_hours == 14) & (day_of_week == 2)).astype(float)
        feat_df["is_eia_inventory_window"] = ((utc_hours == 14) & (day_of_week == 2)).astype(float)
        feat_df["is_ny_lunch_chop"] = (utc_hours == 18).astype(float)
    elif norm_sym in ("XAUUSD", "GOLD"):
        # Bullish Gold: DXY weakening AND safe-haven / real yield expansion
        feat_df["triangular_concordance_1"] = -np.sign(feat_df["dxy_ret_1"]) + np.sign(feat_df["cross_ret_1"])
        feat_df["triangular_concordance_3"] = -np.sign(feat_df["dxy_ret_3"]) + np.sign(feat_df["cross_ret_3"])
        feat_df["currency_relative_strength_3"] = primary_curr_ret - (-feat_df["dxy_ret_3"])
        feat_df["basket_flow_divergence_3"] = primary_curr_ret - basket_ret_3

        # Gold-Specific Specialized Feature Suite
        pip_mult = 10.0
        prev_c = np.roll(c_base.values, 1)
        prev_c[0] = merged["open"].iloc[0] if "open" in merged.columns else c_base.iloc[0]
        high_vals = merged["high"].values if "high" in merged.columns else c_base.values
        low_vals = merged["low"].values if "low" in merged.columns else c_base.values
        tr = np.maximum(high_vals - low_vals, np.maximum(np.abs(high_vals - prev_c), np.abs(low_vals - prev_c))) * pip_mult
        atr_14 = pd.Series(tr, index=merged.index).ewm(span=14, adjust=False).mean()
        feat_df["atr_relative"] = atr_14 / atr_14.rolling(96).mean().fillna(atr_14)

        # Anti-Exhaustion & Anti-Chase Features
        ema20 = c_base.ewm(span=20, adjust=False).mean()
        ema50 = c_base.ewm(span=50, adjust=False).mean()
        ema200 = c_base.ewm(span=200, adjust=False).mean()

        feat_df["dist_ema20_atr"] = ((c_base - ema20) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema50_atr"] = ((c_base - ema50) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema200_atr"] = ((c_base - ema200) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_3_atr"] = ((c_base - c_base.shift(3)) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_6_atr"] = ((c_base - c_base.shift(6)) * pip_mult) / atr_14.replace(0, 1.0)

        # Bar Geometry / Rejection Wicks
        if "high" in merged.columns and "low" in merged.columns and "open" in merged.columns:
            open_vals = merged["open"]
            candle_range = (merged["high"] - merged["low"]).replace(0, 0.01)
            body_top = np.maximum(open_vals, c_base)
            body_bottom = np.minimum(open_vals, c_base)
            feat_df["upper_wick_ratio"] = (merged["high"] - body_top) / candle_range
            feat_df["lower_wick_ratio"] = (body_bottom - merged["low"]) / candle_range
            feat_df["bar_range_vs_atr"] = ((merged["high"] - merged["low"]) * pip_mult) / atr_14.replace(0, 1.0)
        else:
            feat_df["upper_wick_ratio"] = 0.0
            feat_df["lower_wick_ratio"] = 0.0
            feat_df["bar_range_vs_atr"] = 1.0

        # Macro Yield & Volatility Shifts
        try:
            from data.macro_data_loader import align_macro_features
            macro_df = align_macro_features(merged, "XAUUSD")
            feat_df["dxy_ret_1d"] = macro_df.get("dxy_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=merged.index))
        except Exception:
            feat_df["dxy_ret_1d"] = 0.0
            feat_df["us10y_diff_1d"] = 0.0
            feat_df["vix_diff_1d"] = 0.0
            feat_df["risk_sentiment"] = 0.0

        # DXY inverse concordance
        gold_ret_3 = (c_base - c_base.shift(3)) * pip_mult
        feat_df["dxy_inverse_concordance"] = -1.0 * np.sign(gold_ret_3) * np.sign(feat_df["dxy_ret_1d"])

        # Pure Trade-Relative Macro Interactions (Orthogonal Model 3)
        trade_dir = feat_df.get("trade_direction", 1)
        feat_df["dxy_tailwind"] = trade_dir * (-feat_df["dxy_ret_1d"])
        feat_df["yield_tailwind"] = trade_dir * (-feat_df["us10y_diff_1d"])
        feat_df["vix_shock_magnitude"] = feat_df["vix_diff_1d"].abs()
        feat_df["sentiment_alignment"] = trade_dir * feat_df["risk_sentiment"]

        # Bullion Institutional Fixing Clocks
        utc_hours = pd.to_datetime(merged["time"], utc=True).dt.hour
        feat_df["hour"] = utc_hours
        feat_df["is_london_close_whipsaw"] = utc_hours.isin([16, 17]).astype(float)
        feat_df["is_comex_open"] = (utc_hours == 13).astype(float)
        feat_df["is_london_pm_fix"] = (utc_hours == 15).astype(float)
        feat_df["is_london_am_fix"] = (utc_hours == 10).astype(float)
    elif norm_sym == "EURJPY":
        # EUR/JPY Dedicated Cross-Asset & Triangular Confluence Engine
        pip_mult = 100.0
        prev_c = np.roll(c_base.values, 1)
        prev_c[0] = merged["open"].iloc[0] if "open" in merged.columns else c_base.iloc[0]
        high_vals = merged["high"].values if "high" in merged.columns else c_base.values
        low_vals = merged["low"].values if "low" in merged.columns else c_base.values
        tr = np.maximum(high_vals - low_vals, np.maximum(np.abs(high_vals - prev_c), np.abs(low_vals - prev_c))) * pip_mult
        atr_14 = pd.Series(tr, index=merged.index).ewm(span=14, adjust=False).mean()
        feat_df["atr_relative"] = atr_14 / atr_14.rolling(96).mean().fillna(atr_14)

        # Anti-Exhaustion & Anti-Chase Features
        ema20 = c_base.ewm(span=20, adjust=False).mean()
        ema50 = c_base.ewm(span=50, adjust=False).mean()
        ema200 = c_base.ewm(span=200, adjust=False).mean()

        feat_df["dist_ema20_atr"] = ((c_base - ema20) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema50_atr"] = ((c_base - ema50) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema200_atr"] = ((c_base - ema200) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_3_atr"] = ((c_base - c_base.shift(3)) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_6_atr"] = ((c_base - c_base.shift(6)) * pip_mult) / atr_14.replace(0, 1.0)

        # Bar Geometry / Rejection Wicks
        if "high" in merged.columns and "low" in merged.columns and "open" in merged.columns:
            open_vals = merged["open"]
            candle_range = (merged["high"] - merged["low"]).replace(0, 0.01)
            body_top = np.maximum(open_vals, c_base)
            body_bottom = np.minimum(open_vals, c_base)
            feat_df["upper_wick_ratio"] = (merged["high"] - body_top) / candle_range
            feat_df["lower_wick_ratio"] = (body_bottom - merged["low"]) / candle_range
            feat_df["bar_range_vs_atr"] = ((merged["high"] - merged["low"]) * pip_mult) / atr_14.replace(0, 1.0)
        else:
            feat_df["upper_wick_ratio"] = 0.0
            feat_df["lower_wick_ratio"] = 0.0
            feat_df["bar_range_vs_atr"] = 1.0

        # Dedicated Triangular Cross Flows
        feat_df["eurusd_ret_1"] = eurusd_c.pct_change(1)
        feat_df["eurusd_ret_3"] = eurusd_c.pct_change(3)
        feat_df["eurusd_ret_6"] = eurusd_c.pct_change(6)
        feat_df["usdjpy_ret_1"] = usdjpy_c.pct_change(1)
        feat_df["usdjpy_ret_3"] = usdjpy_c.pct_change(3)
        feat_df["usdjpy_ret_6"] = usdjpy_c.pct_change(6)
        feat_df["gbpjpy_ret_3"] = (gbpusd_c * usdjpy_c).pct_change(3)

        feat_df["triangular_concordance_1"] = np.sign(feat_df["eurusd_ret_1"]) + np.sign(feat_df["usdjpy_ret_1"])
        feat_df["triangular_concordance_3"] = np.sign(feat_df["eurusd_ret_3"]) + np.sign(feat_df["usdjpy_ret_3"])
        feat_df["dual_tailwind_aligned"] = ((feat_df["eurusd_ret_3"] > 0) == (feat_df["usdjpy_ret_3"] > 0)).astype(float)
        feat_df["currency_relative_strength_3"] = feat_df["eurusd_ret_3"] + feat_df["usdjpy_ret_3"]
        feat_df["basket_flow_divergence_3"] = c_base.pct_change(3) - feat_df["gbpjpy_ret_3"]

        synthetic_eurjpy = eurusd_c * usdjpy_c
        feat_df["triangular_mispricing"] = ((c_base - synthetic_eurjpy) / (c_base + 1e-6)) * 100.0

        # Institutional Clocks
        utc_hours = pd.to_datetime(merged["time"], utc=True).dt.hour
        feat_df["hour"] = utc_hours
        feat_df["is_tokyo_fix"] = utc_hours.isin([0, 1]).astype(float)
        feat_df["is_tokyo_open"] = utc_hours.isin([22, 23]).astype(float)
        feat_df["is_london_open"] = utc_hours.between(7, 10).astype(float)
        feat_df["is_european_close"] = utc_hours.isin([16, 17]).astype(float)

        # Macro Yield & Sentiment
        try:
            from data.macro_data_loader import align_macro_features
            macro_df = align_macro_features(merged, "EURJPY")
            feat_df["dxy_ret_1d"] = macro_df.get("dxy_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=merged.index))
            feat_df["usdjpy_carry_divergence"] = macro_df.get("usdjpy_carry_divergence", pd.Series(0.0, index=merged.index))
        except Exception:
            feat_df["dxy_ret_1d"] = 0.0
            feat_df["us10y_diff_1d"] = 0.0
            feat_df["vix_diff_1d"] = 0.0
            feat_df["risk_sentiment"] = 0.0
            feat_df["usdjpy_carry_divergence"] = 0.0

        # Pure Trade-Relative Interactions (Orthogonal Model 3)
        trade_dir = feat_df.get("trade_direction", 1)
        feat_df["synthetic_cross_tailwind"] = trade_dir * (feat_df["eurusd_ret_3"] + feat_df["usdjpy_ret_3"])
        feat_df["carry_tailwind"] = trade_dir * feat_df["us10y_diff_1d"]
        feat_df["dxy_tailwind"] = trade_dir * (-feat_df["dxy_ret_1d"])
        feat_df["sentiment_alignment"] = trade_dir * feat_df["risk_sentiment"]
        feat_df["vix_shock_magnitude"] = feat_df["vix_diff_1d"].abs()
    elif norm_sym == "GBPJPY":
        # GBP/JPY Dedicated Confluence Engine
        pip_mult = 100.0
        prev_c = np.roll(c_base.values, 1)
        prev_c[0] = merged["open"].iloc[0] if "open" in merged.columns else c_base.iloc[0]
        high_vals = merged["high"].values if "high" in merged.columns else c_base.values
        low_vals = merged["low"].values if "low" in merged.columns else c_base.values
        tr = np.maximum(high_vals - low_vals, np.maximum(np.abs(high_vals - prev_c), np.abs(low_vals - prev_c))) * pip_mult
        atr_14 = pd.Series(tr, index=merged.index).ewm(span=14, adjust=False).mean()
        feat_df["atr_relative"] = atr_14 / atr_14.rolling(96).mean().fillna(atr_14)

        # Anti-Exhaustion & Anti-Chase Features
        ema20 = c_base.ewm(span=20, adjust=False).mean()
        ema50 = c_base.ewm(span=50, adjust=False).mean()
        ema200 = c_base.ewm(span=200, adjust=False).mean()

        feat_df["dist_ema20_atr"] = ((c_base - ema20) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema50_atr"] = ((c_base - ema50) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema200_atr"] = ((c_base - ema200) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_3_atr"] = ((c_base - c_base.shift(3)) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_6_atr"] = ((c_base - c_base.shift(6)) * pip_mult) / atr_14.replace(0, 1.0)

        # Bar Geometry / Rejection Wicks
        if "high" in merged.columns and "low" in merged.columns and "open" in merged.columns:
            open_vals = merged["open"]
            candle_range = (merged["high"] - merged["low"]).replace(0, 0.01)
            body_top = np.maximum(open_vals, c_base)
            body_bottom = np.minimum(open_vals, c_base)
            feat_df["upper_wick_ratio"] = (merged["high"] - body_top) / candle_range
            feat_df["lower_wick_ratio"] = (body_bottom - merged["low"]) / candle_range
            feat_df["bar_range_vs_atr"] = ((merged["high"] - merged["low"]) * pip_mult) / atr_14.replace(0, 1.0)
        else:
            feat_df["upper_wick_ratio"] = 0.0
            feat_df["lower_wick_ratio"] = 0.0
            feat_df["bar_range_vs_atr"] = 1.0

        # Dedicated Synthetic Flow Concordance
        gbpusd_r3 = gbpusd_c.pct_change(3).fillna(0.0)
        usdjpy_r3 = usdjpy_c.pct_change(3).fillna(0.0)
        gbpjpy_r3 = (gbpusd_c * usdjpy_c).pct_change(3).fillna(0.0)
        eurjpy_r3 = eurjpy_c.pct_change(3).fillna(0.0)

        trade_dir = feat_df.get("trade_direction", 1)
        feat_df["synthetic_cross_momentum"] = trade_dir * (gbpusd_r3 + usdjpy_r3)
        feat_df["dual_cross_concordance"] = trade_dir * (np.sign(gbpusd_r3) + np.sign(usdjpy_r3))
        feat_df["cross_divergence_eurjpy"] = trade_dir * (gbpjpy_r3 - eurjpy_r3)
        feat_df["dual_tailwind_aligned"] = ((gbpusd_r3 > 0) == (usdjpy_r3 > 0)).astype(float)

        # Macro Alignments
        try:
            from data.macro_data_loader import align_macro_features
            macro_df = align_macro_features(merged, "GBPJPY")
            feat_df["dxy_ret_1d"] = macro_df.get("dxy_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=merged.index))
        except Exception:
            feat_df["dxy_ret_1d"] = 0.0
            feat_df["us10y_diff_1d"] = 0.0
            feat_df["vix_diff_1d"] = 0.0
            feat_df["risk_sentiment"] = 0.0

        feat_df["carry_tailwind"] = trade_dir * feat_df["us10y_diff_1d"]
        feat_df["dxy_tailwind"] = trade_dir * (-feat_df["dxy_ret_1d"])
        feat_df["sentiment_alignment"] = trade_dir * feat_df["risk_sentiment"]
        feat_df["vix_shock_magnitude"] = feat_df["vix_diff_1d"].abs()

        # Clocks
        utc_hours = pd.to_datetime(merged["time"], utc=True).dt.hour
        feat_df["hour"] = utc_hours
        feat_df["is_tokyo_fix"] = utc_hours.isin([0, 1]).astype(float)
        feat_df["is_tokyo_open"] = utc_hours.isin([22, 23]).astype(float)
        feat_df["is_london_open"] = utc_hours.between(7, 10).astype(float)
        feat_df["is_european_close"] = utc_hours.isin([16, 17]).astype(float)
    elif norm_sym == "AUDUSD":
        # AUD/USD Dedicated Commodity Confluence Engine
        pip_mult = 10000.0
        prev_c = np.roll(c_base.values, 1)
        prev_c[0] = merged["open"].iloc[0] if "open" in merged.columns else c_base.iloc[0]
        high_vals = merged["high"].values if "high" in merged.columns else c_base.values
        low_vals = merged["low"].values if "low" in merged.columns else c_base.values
        tr = np.maximum(high_vals - low_vals, np.maximum(np.abs(high_vals - prev_c), np.abs(low_vals - prev_c))) * pip_mult
        atr_14 = pd.Series(tr, index=merged.index).ewm(span=14, adjust=False).mean()
        feat_df["atr_relative"] = atr_14 / atr_14.rolling(96).mean().fillna(atr_14)

        # Anti-Exhaustion & Anti-Chase Features
        ema20 = c_base.ewm(span=20, adjust=False).mean()
        ema50 = c_base.ewm(span=50, adjust=False).mean()
        ema200 = c_base.ewm(span=200, adjust=False).mean()

        feat_df["dist_ema20_atr"] = ((c_base - ema20) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema50_atr"] = ((c_base - ema50) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["dist_ema200_atr"] = ((c_base - ema200) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_3_atr"] = ((c_base - c_base.shift(3)) * pip_mult) / atr_14.replace(0, 1.0)
        feat_df["prior_run_6_atr"] = ((c_base - c_base.shift(6)) * pip_mult) / atr_14.replace(0, 1.0)

        # Bar Geometry / Rejection Wicks
        if "high" in merged.columns and "low" in merged.columns and "open" in merged.columns:
            open_vals = merged["open"]
            candle_range = (merged["high"] - merged["low"]).replace(0, 0.0001)
            body_top = np.maximum(open_vals, c_base)
            body_bottom = np.minimum(open_vals, c_base)
            feat_df["upper_wick_ratio"] = (merged["high"] - body_top) / candle_range
            feat_df["lower_wick_ratio"] = (body_bottom - merged["low"]) / candle_range
            feat_df["bar_range_vs_atr"] = ((merged["high"] - merged["low"]) * pip_mult) / atr_14.replace(0, 1.0)
        else:
            feat_df["upper_wick_ratio"] = 0.0
            feat_df["lower_wick_ratio"] = 0.0
            feat_df["bar_range_vs_atr"] = 1.0

        # Commodity Basket & Cross Drivers
        try:
            from data.macro_data_loader import align_macro_features
            macro_df = align_macro_features(merged, "AUDUSD")
            feat_df["dxy_ret_1d"] = macro_df.get("dxy_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=merged.index))
            feat_df["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=merged.index))
            feat_df["copper_ret_1d"] = macro_df.get("copper_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["iron_ore_ret_1d"] = macro_df.get("iron_ore_ret_1d", pd.Series(0.0, index=merged.index))
            feat_df["commodity_basket_momentum"] = macro_df.get("commodity_basket_momentum", pd.Series(0.0, index=merged.index))
        except Exception:
            feat_df["dxy_ret_1d"] = 0.0
            feat_df["us10y_diff_1d"] = 0.0
            feat_df["vix_diff_1d"] = 0.0
            feat_df["risk_sentiment"] = 0.0
            feat_df["copper_ret_1d"] = 0.0
            feat_df["iron_ore_ret_1d"] = 0.0
            feat_df["commodity_basket_momentum"] = 0.0

        trade_dir = feat_df.get("trade_direction", 1)
        feat_df["commodity_basket_tailwind"] = trade_dir * feat_df["commodity_basket_momentum"]
        feat_df["copper_tailwind"] = trade_dir * feat_df["copper_ret_1d"]
        feat_df["iron_ore_tailwind"] = trade_dir * feat_df["iron_ore_ret_1d"]

        euraud_c = eurusd_c / audusd_c
        euraud_r3 = euraud_c.pct_change(3).fillna(0.0)
        feat_df["euraud_cross_tailwind"] = trade_dir * (-euraud_r3)
        dxy_r3 = dxy.pct_change(3).fillna(0.0)
        audusd_r3 = audusd_c.pct_change(3).fillna(0.0)
        feat_df["triangular_concordance_3"] = trade_dir * (np.sign(audusd_r3) - np.sign(dxy_r3))

        feat_df["dxy_tailwind"] = trade_dir * (-feat_df["dxy_ret_1d"])
        feat_df["yield_tailwind"] = trade_dir * (-feat_df["us10y_diff_1d"])
        feat_df["sentiment_alignment"] = trade_dir * feat_df["risk_sentiment"]
        feat_df["vix_shock_magnitude"] = feat_df["vix_diff_1d"].abs()

        # Clocks
        utc_hours = pd.to_datetime(merged["time"], utc=True).dt.hour
        feat_df["hour"] = utc_hours
        feat_df["is_asian_session"] = utc_hours.between(0, 8).astype(float)
        feat_df["is_london_open"] = utc_hours.between(7, 10).astype(float)
        feat_df["is_ny_session"] = utc_hours.between(12, 17).astype(float)
    elif norm_sym == "EURGBP":
        # Pure cross: Bullish EURGBP if EURUSD is outperforming GBPUSD
        feat_df["triangular_concordance_1"] = np.sign(eurusd_c.pct_change(1)) - np.sign(gbpusd_c.pct_change(1))
        feat_df["triangular_concordance_3"] = np.sign(primary_curr_ret) - np.sign(secondary_curr_ret)
        feat_df["currency_relative_strength_3"] = primary_curr_ret - secondary_curr_ret
        feat_df["basket_flow_divergence_3"] = c_base.pct_change(3) - (primary_curr_ret - secondary_curr_ret)
    elif norm_sym == "GBPUSD":
        # Bullish GBPUSD: GBP strengthening against EUR (EURGBP falling) AND DXY weakening
        feat_df["triangular_concordance_1"] = -np.sign(feat_df["cross_ret_1"]) - np.sign(feat_df["dxy_ret_1"])
        feat_df["triangular_concordance_3"] = -np.sign(feat_df["cross_ret_3"]) - np.sign(feat_df["dxy_ret_3"])
        feat_df["currency_relative_strength_3"] = primary_curr_ret - secondary_curr_ret
        feat_df["basket_flow_divergence_3"] = primary_curr_ret - basket_ret_3
    else:  # EURUSD or default
        # Bullish confluence: Base currency strengthening against cross AND DXY weakening
        feat_df["triangular_concordance_1"] = np.sign(feat_df["cross_ret_1"]) - np.sign(feat_df["dxy_ret_1"])
        feat_df["triangular_concordance_3"] = np.sign(feat_df["cross_ret_3"]) - np.sign(feat_df["dxy_ret_3"])
        feat_df["currency_relative_strength_3"] = primary_curr_ret - secondary_curr_ret
        feat_df["basket_flow_divergence_3"] = primary_curr_ret - basket_ret_3


    # Backward compatibility aliases for legacy Model 3 artifacts
    for k in ["ret_1", "ret_3", "ret_6", "ret_12", "dist_ema20", "dist_ema50", "rsi14"]:
        if f"cross_{k}" in feat_df.columns:
            feat_df[f"eurgbp_{k}"] = feat_df[f"cross_{k}"]
    if "currency_relative_strength_3" in feat_df.columns:
        feat_df["eur_relative_strength_3"] = feat_df["currency_relative_strength_3"]
    if "basket_flow_divergence_3" in feat_df.columns:
        feat_df["fx_vs_basket_divergence_3"] = feat_df["basket_flow_divergence_3"]

    feat_df.fillna(0.0, inplace=True)
    return feat_df, MODEL3_UNIVERSAL_COLS
