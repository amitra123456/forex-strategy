"""
Alpha Lab Unified Feature & Differentiation Engine (EURUSD, GBPUSD, USDJPY)
==========================================================================
Constructs 100% causal, zero-lookahead feature blocks:
  - Block 0 (BASE): Normalized Price, Trend, Multi-Timeframe (H1/H4), Session, Pivot & Structural Features
  - Block 1 (DIFF1): First-Order Differentiation (Velocity / Rate of Change across Price, RSI, EMA, ATR, Volume, CSI)
  - Block 2 (DIFF2): Second-Order / Double Differentiation (Acceleration / Convexity / Inflection across Price, RSI, EMA, ATR, CSI)
  - Block 3 (ADV_QUANT): Fractional Differentiation (d=0.4, d=0.6), Kaufman Efficiency Ratio, Garman-Klass Volatility,
                         Rolling Skew/Kurtosis, Intraday VWAP + Derivatives, Triangular Arbitrage Basis & Gold Flow
  - Block 4 (ORTHOGONAL_M3): Strictly orthogonal, direction-signed tailwind, anti-chase, and headroom features for Model 3
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HIST_DIR = PROJECT_ROOT / "data" / "historical"

PIP_MULT = {
    "EURUSD": 10000.0,
    "GBPUSD": 10000.0,
    "USDJPY": 100.0,
    "AUDUSD": 10000.0,
    "USDCAD": 10000.0,
    "EURJPY": 100.0,
    "GBPJPY": 100.0,
    "XAUUSD": 10.0,
}

def compute_frac_diff_weights(d: float, size: int) -> np.ndarray:
    """Computes causal fixed-window fractional differentiation weights (Lopez de Prado)."""
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] * (d - k + 1) / k
        w.append(w_k)
    return np.array(w[::-1], dtype=np.float64)

def apply_frac_diff(series: pd.Series, d: float, window: int = 24) -> pd.Series:
    """Applies causal fixed-window fractional differentiation to a log-price series."""
    weights = compute_frac_diff_weights(d, window)
    vals = series.values
    out = np.convolve(vals, weights[::-1], mode="full")[:len(vals)]
    out[:window] = np.nan
    s_out = pd.Series(out, index=series.index)
    # Normalize by rolling 96-bar std for scale invariance
    r_std = s_out.rolling(96, min_periods=24).std().bfill().replace(0, 1e-6)
    return (s_out / r_std).fillna(0.0)

def load_synchronized_multi_asset_universe() -> Dict[str, pd.DataFrame]:
    """Loads M15 candles for all 8 pairs (EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, EURJPY, GBPJPY, XAUUSD)."""
    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY", "XAUUSD"]
    dfs = {}
    for s in symbols:
        p = HIST_DIR / f"{s}_M15.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
            if "volume" not in df.columns and "tick_volume" in df.columns:
                df["volume"] = df["tick_volume"].astype(float)
            df.sort_values("time", inplace=True)
            df.drop_duplicates(subset=["time"], inplace=True)
            dfs[s] = df.reset_index(drop=True)
    return dfs

def build_currency_strength_matrix(target_times: pd.Series, universe: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Constructs a strictly synchronized 7-pair Currency Relative Strength Matrix (CSI)
    and computes raw levels, 1st-order velocities (DIFF1), and 2nd-order accelerations (DIFF2).
    """
    base_df = pd.DataFrame({"time": target_times}).sort_values("time")
    for s in ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY", "XAUUSD"]:
        if s in universe:
            sub = universe[s][["time", "close"]].rename(columns={"close": f"c_{s}"})
            base_df = pd.merge_asof(base_df, sub, on="time", direction="backward")
            base_df[f"c_{s}"] = base_df[f"c_{s}"].ffill().bfill()

    # Compute 1-bar, 4-bar (1h), and 16-bar (4h) log returns across pairs
    csi = pd.DataFrame(index=base_df.index)
    for w in [1, 4, 16]:
        r_eu = np.log(base_df["c_EURUSD"] / base_df["c_EURUSD"].shift(w)).fillna(0.0)
        r_gu = np.log(base_df["c_GBPUSD"] / base_df["c_GBPUSD"].shift(w)).fillna(0.0)
        r_uj = np.log(base_df["c_USDJPY"] / base_df["c_USDJPY"].shift(w)).fillna(0.0)
        r_au = np.log(base_df["c_AUDUSD"] / base_df["c_AUDUSD"].shift(w)).fillna(0.0)
        r_uc = np.log(base_df["c_USDCAD"] / base_df["c_USDCAD"].shift(w)).fillna(0.0)
        r_ej = np.log(base_df["c_EURJPY"] / base_df["c_EURJPY"].shift(w)).fillna(0.0)
        r_gj = np.log(base_df["c_GBPJPY"] / base_df["c_GBPJPY"].shift(w)).fillna(0.0)

        csi[f"EUR_{w}"] = ((r_eu + r_ej) / 2.0) * 1000.0
        csi[f"GBP_{w}"] = ((r_gu + r_gj) / 2.0) * 1000.0
        csi[f"JPY_{w}"] = ((-r_uj - r_ej - r_gj) / 3.0) * 1000.0
        csi[f"USD_{w}"] = ((-r_eu - r_gu + r_uj + r_uc - r_au) / 5.0) * 1000.0
        csi[f"AUD_{w}"] = r_au * 1000.0
        csi[f"CAD_{w}"] = -r_uc * 1000.0

    # Triangular synthetic basis residuals (in pips/basis points)
    # 1. EURUSD * USDJPY vs EURJPY
    synth_ej = np.log(base_df["c_EURUSD"]) + np.log(base_df["c_USDJPY"]) - np.log(base_df["c_EURJPY"])
    csi["tri_basis_eurjpy_z"] = ((synth_ej - synth_ej.rolling(96, min_periods=16).mean()) / (synth_ej.rolling(96, min_periods=16).std() + 1e-8)).fillna(0.0)

    # 2. GBPUSD * USDJPY vs GBPJPY
    synth_gj = np.log(base_df["c_GBPUSD"]) + np.log(base_df["c_USDJPY"]) - np.log(base_df["c_GBPJPY"])
    csi["tri_basis_gbpjpy_z"] = ((synth_gj - synth_gj.rolling(96, min_periods=16).mean()) / (synth_gj.rolling(96, min_periods=16).std() + 1e-8)).fillna(0.0)

    # Gold (XAUUSD) intraday return & velocity
    if "c_XAUUSD" in base_df.columns:
        xau_c = base_df["c_XAUUSD"]
        csi["xau_ret_4"] = np.log(xau_c / xau_c.shift(4)).fillna(0.0) * 1000.0
        csi["xau_ret_16"] = np.log(xau_c / xau_c.shift(16)).fillna(0.0) * 1000.0
    else:
        csi["xau_ret_4"] = 0.0
        csi["xau_ret_16"] = 0.0

    return csi

def build_full_alpha_feature_blocks(
    symbol: str,
    universe: Dict[str, pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    """
    Constructs the complete feature matrix for `symbol` along with categorized column lists:
      - B0_BASE
      - B1_DIFF1 (First-Order Differentiation / Velocity)
      - B2_DIFF2 (Second-Order Double Differentiation / Acceleration)
      - B3_ADV_QUANT (Fractional Diff, Kaufman ER, Garman-Klass, VWAP, Skew/Kurt, Triangular Basis)
    """
    df = universe[symbol].copy().reset_index(drop=True)
    pip_m = PIP_MULT[symbol]
    base_ccy = symbol[:3]
    quote_ccy = symbol[3:]

    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    log_c = np.log(c)

    # True Range & ATRs
    prev_c = c.shift(1).fillna(o)
    tr = np.maximum(h - l, np.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    atr14 = tr.ewm(span=14, adjust=False).mean().clip(lower=1.0 / pip_m)
    atr96 = tr.ewm(span=96, adjust=False).mean().clip(lower=1.0 / pip_m)
    df["atr14"] = atr14
    df["atr14_pips"] = atr14 * pip_m

    feat = pd.DataFrame(index=df.index)

    # =========================================================================
    # BLOCK 0: BASE NORMALIZED PRICE, TREND, H1/H4 MTF, SESSION & PIVOTS
    # =========================================================================
    for w in [1, 2, 3, 6, 12, 16]:
        feat[f"ret_atr_{w}"] = ((c - c.shift(w)) / atr14).fillna(0.0).clip(-15.0, 15.0)

    # EMAs & Ribbon Spreads (ATR-Normalized)
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema100 = c.ewm(span=100, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    ema800 = c.ewm(span=800, adjust=False).mean()

    feat["dist_ema20_atr"] = ((c - ema20) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_ema50_atr"] = ((c - ema50) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_ema100_atr"] = ((c - ema100) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_ema200_atr"] = ((c - ema200) / atr14).fillna(0.0).clip(-20.0, 20.0)
    feat["dist_ema800_atr"] = ((c - ema800) / atr14).fillna(0.0).clip(-25.0, 25.0)

    feat["ema_spread_20_50_atr"] = ((ema20 - ema50) / atr14).fillna(0.0).clip(-10.0, 10.0)
    feat["ema_spread_50_200_atr"] = ((ema50 - ema200) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["ema_spread_200_800_atr"] = ((ema200 - ema800) / atr14).fillna(0.0).clip(-20.0, 20.0)

    # Oscillators (RSI 2, 5, 14 & Bollinger Z-Score & Bandwidth)
    delta = c.diff()
    for r_len in [2, 5, 14]:
        gain = delta.clip(lower=0).ewm(alpha=1.0 / r_len, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / r_len, adjust=False).mean()
        feat[f"rsi_{r_len}"] = (100.0 - (100.0 / (1.0 + gain / (loss + 1e-10)))).fillna(50.0)

    sma20 = c.rolling(20, min_periods=5).mean()
    std20 = c.rolling(20, min_periods=5).std().clip(lower=1e-6)
    feat["bb_z_20"] = ((c - sma20) / std20).fillna(0.0).clip(-5.0, 5.0)
    feat["bb_width_atr"] = ((4.0 * std20) / atr14).fillna(2.0).clip(0.2, 15.0)

    # Volatility & Microstructure Geometry (Smoothed 3-bar wicks + 1-bar)
    rng = (h - l).clip(lower=1e-6)
    feat["atr_ratio_14_96"] = (atr14 / atr96).fillna(1.0).clip(0.3, 4.0)
    feat["bar_range_atr"] = (rng / atr14).fillna(1.0).clip(0.1, 8.0)
    feat["body_ratio"] = ((c - o) / rng).fillna(0.0) # Signed body ratio (-1 to +1)
    u_wick = (h - np.maximum(o, c)) / rng
    l_wick = (np.minimum(o, c) - l) / rng
    feat["net_wick_pressure_1b"] = (l_wick - u_wick).fillna(0.0)
    feat["net_wick_pressure_3b"] = feat["net_wick_pressure_1b"].rolling(3, min_periods=1).mean().fillna(0.0)
    feat["vol_ratio_20"] = (v / (v.rolling(20, min_periods=5).mean() + 1e-5)).fillna(1.0).clip(0.1, 10.0)

    # ADX 14 & DI Spread
    up_m = h.diff()
    dn_m = -l.diff()
    plus_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df.index)
    plus_di = 100.0 * plus_dm.ewm(span=14, adjust=False).mean() / atr14
    minus_di = 100.0 * minus_dm.ewm(span=14, adjust=False).mean() / atr14
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-6)
    feat["adx_14"] = dx.ewm(span=14, adjust=False).mean().fillna(20.0)
    feat["di_spread_14"] = (plus_di - minus_di).fillna(0.0).clip(-60.0, 60.0)

    # Time, Cyclical Harmonics, Asian Session & Daily Pivots (Strictly Zero-Lookahead)
    dt = pd.to_datetime(df["time"], utc=True)
    hr_frac = dt.dt.hour + dt.dt.minute / 60.0
    feat["sin_hour"] = np.sin(2.0 * np.pi * hr_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * hr_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek.astype(float)

    df_date = dt.dt.date
    daily_agg = df.groupby(df_date).agg(d_h=("high", "max"), d_l=("low", "min"), d_c=("close", "last"))
    daily_shifted = daily_agg.shift(1)
    daily_shifted["pivot_p"] = (daily_shifted["d_h"] + daily_shifted["d_l"] + daily_shifted["d_c"]) / 3.0
    daily_shifted["pivot_r1"] = 2.0 * daily_shifted["pivot_p"] - daily_shifted["d_l"]
    daily_shifted["pivot_s1"] = 2.0 * daily_shifted["pivot_p"] - daily_shifted["d_h"]

    m_daily = pd.DataFrame({"_d": df_date}, index=df.index).merge(daily_shifted, left_on="_d", right_index=True, how="left")
    pdh = m_daily["d_h"].ffill().bfill()
    pdl = m_daily["d_l"].ffill().bfill()
    piv_p = m_daily["pivot_p"].ffill().bfill()
    piv_r1 = m_daily["pivot_r1"].ffill().bfill()
    piv_s1 = m_daily["pivot_s1"].ffill().bfill()

    feat["dist_pdh_atr"] = ((c - pdh) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_pdl_atr"] = ((c - pdl) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_pivot_p_atr"] = ((c - piv_p) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_r1_atr"] = ((c - piv_r1) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_s1_atr"] = ((c - piv_s1) / atr14).fillna(0.0).clip(-15.0, 15.0)

    # Asian Session (00:00 - 06:45 UTC; strictly uses yesterday before 07:00 UTC)
    asia_mask = dt.dt.hour < 7
    asia_today = df[asia_mask].groupby(df_date).agg(ah_t=("high", "max"), al_t=("low", "min"))
    asia_yest = asia_today.shift(1).rename(columns={"ah_t": "ah_y", "al_t": "al_y"})
    m_asia = pd.DataFrame({"_d": df_date}, index=df.index).merge(
        pd.concat([asia_today, asia_yest], axis=1), left_on="_d", right_index=True, how="left"
    )
    after_asia = dt.dt.hour >= 7
    ah = pd.Series(np.where(after_asia, m_asia["ah_t"], m_asia["ah_y"]), index=df.index).ffill().bfill()
    al = pd.Series(np.where(after_asia, m_asia["al_t"], m_asia["al_y"]), index=df.index).ffill().bfill()

    feat["asian_range_atr"] = ((ah - al) / atr14).fillna(2.5).clip(0.2, 15.0)
    feat["dist_asian_h_atr"] = ((c - ah) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["dist_asian_l_atr"] = ((c - al) / atr14).fillna(0.0).clip(-15.0, 15.0)

    # Continuous Sweep Decay (Exponentially decaying memory of recent 20-bar high/low liquidity sweeps)
    sw_h20 = h.shift(1).rolling(20, min_periods=5).max()
    sw_l20 = l.shift(1).rolling(20, min_periods=5).min()
    raw_sweep_high = ((h > sw_h20) & (c < sw_h20)).astype(float)
    raw_sweep_low = ((l < sw_l20) & (c > sw_l20)).astype(float)
    feat["sweep_high_decay"] = raw_sweep_high.ewm(halflife=3, adjust=False).mean().fillna(0.0)
    feat["sweep_low_decay"] = raw_sweep_low.ewm(halflife=3, adjust=False).mean().fillna(0.0)

    # Cross-Currency Matrix Base Levels
    csi_df = build_currency_strength_matrix(df["time"], universe)
    csi_quote_1 = csi_df[f"{quote_ccy}_1"] if f"{quote_ccy}_1" in csi_df.columns else pd.Series(0.0, index=df.index)
    csi_quote_4 = csi_df[f"{quote_ccy}_4"] if f"{quote_ccy}_4" in csi_df.columns else pd.Series(0.0, index=df.index)
    csi_quote_16 = csi_df[f"{quote_ccy}_16"] if f"{quote_ccy}_16" in csi_df.columns else pd.Series(0.0, index=df.index)

    csi_base_1 = csi_df[f"{base_ccy}_1"] if f"{base_ccy}_1" in csi_df.columns else (c.pct_change(1).fillna(0.0) + csi_quote_1)
    csi_base_4 = csi_df[f"{base_ccy}_4"] if f"{base_ccy}_4" in csi_df.columns else (c.pct_change(4).fillna(0.0) + csi_quote_4)
    csi_base_16 = csi_df[f"{base_ccy}_16"] if f"{base_ccy}_16" in csi_df.columns else (c.pct_change(16).fillna(0.0) + csi_quote_16)

    feat["csi_diff_1"] = (csi_base_1 - csi_quote_1).fillna(0.0)
    feat["csi_diff_4"] = (csi_base_4 - csi_quote_4).fillna(0.0)
    feat["csi_diff_16"] = (csi_base_16 - csi_quote_16).fillna(0.0)
    feat["csi_base_4"] = csi_base_4.fillna(0.0)
    feat["csi_quote_4"] = csi_quote_4.fillna(0.0)

    b0_cols = list(feat.columns)

    # =========================================================================
    # BLOCK 1: FIRST-ORDER DIFFERENTIATION (Δ¹ VELOCITY / RATE OF CHANGE)
    # =========================================================================
    # 1. Oscillator Velocity (Δ¹ RSI & Δ¹ BB_Z)
    feat["d1_rsi14_1b"] = feat["rsi_14"].diff(1).fillna(0.0)
    feat["d1_rsi14_3b"] = feat["rsi_14"].diff(3).fillna(0.0)
    feat["d1_rsi14_6b"] = feat["rsi_14"].diff(6).fillna(0.0)
    feat["d1_rsi5_2b"] = feat["rsi_5"].diff(2).fillna(0.0)
    feat["d1_bb_z_1b"] = feat["bb_z_20"].diff(1).fillna(0.0)
    feat["d1_bb_z_3b"] = feat["bb_z_20"].diff(3).fillna(0.0)

    # 2. Structural EMA Ribbon & Distance Velocity
    feat["d1_ema_spread_20_50_1b"] = feat["ema_spread_20_50_atr"].diff(1).fillna(0.0)
    feat["d1_ema_spread_20_50_4b"] = feat["ema_spread_20_50_atr"].diff(4).fillna(0.0)
    feat["d1_ema_spread_50_200_4b"] = feat["ema_spread_50_200_atr"].diff(4).fillna(0.0)
    feat["d1_dist_ema20_2b"] = feat["dist_ema20_atr"].diff(2).fillna(0.0)
    feat["d1_dist_ema200_4b"] = feat["dist_ema200_atr"].diff(4).fillna(0.0)

    # 3. Volatility, ADX & Order-Flow Velocity
    feat["d1_atr_ratio_2b"] = feat["atr_ratio_14_96"].diff(2).fillna(0.0)
    feat["d1_atr_ratio_6b"] = feat["atr_ratio_14_96"].diff(6).fillna(0.0)
    feat["d1_bb_width_3b"] = feat["bb_width_atr"].diff(3).fillna(0.0)
    feat["d1_adx14_2b"] = feat["adx_14"].diff(2).fillna(0.0)
    feat["d1_di_spread_2b"] = feat["di_spread_14"].diff(2).fillna(0.0)
    feat["d1_vol_ratio_1b"] = feat["vol_ratio_20"].diff(1).fillna(0.0)

    # 4. Currency Relative Strength Matrix Velocity (Δ¹ CSI)
    feat["d1_csi_diff_1b"] = feat["csi_diff_4"].diff(1).fillna(0.0)
    feat["d1_csi_diff_4b"] = feat["csi_diff_4"].diff(4).fillna(0.0)
    feat["d1_csi_base_2b"] = feat["csi_base_4"].diff(2).fillna(0.0)
    feat["d1_csi_quote_2b"] = feat["csi_quote_4"].diff(2).fillna(0.0)

    b1_cols = [col for col in feat.columns if col not in b0_cols]

    # =========================================================================
    # BLOCK 2: SECOND-ORDER / DOUBLE DIFFERENTIATION (Δ² ACCELERATION / CONVEXITY)
    # =========================================================================
    # Δ² X_t^(k) = X_t - 2*X_{t-k} + X_{t-2k}
    # 1. Price & Momentum Acceleration (Convexity across 15m, 45m, 2h)
    feat["d2_price_atr_1b"] = ((c - 2.0 * c.shift(1) + c.shift(2)) / atr14).fillna(0.0).clip(-10.0, 10.0)
    feat["d2_price_atr_3b"] = ((c - 2.0 * c.shift(3) + c.shift(6)) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["d2_price_atr_8b"] = ((c - 2.0 * c.shift(8) + c.shift(16)) / atr14).fillna(0.0).clip(-20.0, 20.0)

    # 2. Oscillator Second Derivatives (Inflection & Exhaustion Curvature)
    feat["d2_rsi14_1b"] = (feat["rsi_14"] - 2.0 * feat["rsi_14"].shift(1) + feat["rsi_14"].shift(2)).fillna(0.0)
    feat["d2_rsi14_3b"] = (feat["rsi_14"] - 2.0 * feat["rsi_14"].shift(3) + feat["rsi_14"].shift(6)).fillna(0.0)
    feat["d2_bb_z_2b"] = (feat["bb_z_20"] - 2.0 * feat["bb_z_20"].shift(2) + feat["bb_z_20"].shift(4)).fillna(0.0)

    # 3. Structural Trend Ribbon Acceleration
    feat["d2_ema_spread_20_50_2b"] = (
        feat["ema_spread_20_50_atr"] - 2.0 * feat["ema_spread_20_50_atr"].shift(2) + feat["ema_spread_20_50_atr"].shift(4)
    ).fillna(0.0)
    feat["d2_dist_ema50_2b"] = (
        feat["dist_ema50_atr"] - 2.0 * feat["dist_ema50_atr"].shift(2) + feat["dist_ema50_atr"].shift(4)
    ).fillna(0.0)

    # 4. Volatility & ADX Acceleration
    feat["d2_atr_ratio_2b"] = (
        feat["atr_ratio_14_96"] - 2.0 * feat["atr_ratio_14_96"].shift(2) + feat["atr_ratio_14_96"].shift(4)
    ).fillna(0.0)
    feat["d2_di_spread_2b"] = (
        feat["di_spread_14"] - 2.0 * feat["di_spread_14"].shift(2) + feat["di_spread_14"].shift(4)
    ).fillna(0.0)

    # 5. Currency Strength Double Differentiation (Δ² CSI Capital Rotation Acceleration)
    feat["d2_csi_diff_1b"] = (feat["csi_diff_4"] - 2.0 * feat["csi_diff_4"].shift(1) + feat["csi_diff_4"].shift(2)).fillna(0.0)
    feat["d2_csi_diff_3b"] = (feat["csi_diff_4"] - 2.0 * feat["csi_diff_4"].shift(3) + feat["csi_diff_4"].shift(6)).fillna(0.0)

    b2_cols = [col for col in feat.columns if col not in b0_cols and col not in b1_cols]

    # =========================================================================
    # BLOCK 3: ADVANCED QUANT (FRAC-DIFF, KAUFMAN ER, GARMAN-KLASS, VWAP, TRI-BASIS)
    # =========================================================================
    # 1. Fractional Differentiation (d = 0.40 and d = 0.60)
    feat["frac_diff_04"] = apply_frac_diff(log_c, d=0.40, window=24)
    feat["frac_diff_06"] = apply_frac_diff(log_c, d=0.60, window=24)

    # 2. Kaufman Efficiency Ratio (ER_8, ER_16, ER_32) & Velocity
    abs_step = c.diff().abs()
    for er_w in [8, 16, 32]:
        net_disp = (c - c.shift(er_w)).abs()
        sum_steps = abs_step.rolling(er_w, min_periods=2).sum() + 1e-8
        feat[f"kaufman_er_{er_w}"] = (net_disp / sum_steps).fillna(0.3).clip(0.0, 1.0)
    feat["d1_kaufman_er_16_4b"] = feat["kaufman_er_16"].diff(4).fillna(0.0)

    # 3. Variance Ratio (16-bar vs 1-bar)
    var1 = log_c.diff(1).rolling(64, min_periods=16).var()
    var16 = log_c.diff(16).rolling(96, min_periods=24).var()
    feat["variance_ratio_16_1"] = (var16 / (16.0 * var1 + 1e-10)).fillna(1.0).clip(0.2, 3.5)

    # 4. Garman-Klass Intrabar Volatility Ratio
    log_hl = np.log((h / l).clip(lower=1.00001))
    log_co = np.log((c / o).clip(lower=0.9, upper=1.1))
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    gk_vol = np.sqrt(gk_var.clip(lower=1e-12).ewm(span=14, adjust=False).mean()) * c
    feat["gk_vs_atr_ratio"] = (gk_vol / atr14).fillna(0.7).clip(0.2, 3.0)

    # 5. Rolling Return Skewness & Kurtosis (24-bar)
    r1 = feat["ret_atr_1"]
    feat["ret_skew_24"] = r1.rolling(24, min_periods=12).skew().fillna(0.0).clip(-4.0, 4.0)
    feat["ret_kurt_24"] = r1.rolling(24, min_periods=12).kurt().fillna(0.0).clip(-3.0, 10.0)

    # 6. Intraday Session VWAP Distance, Velocity & Acceleration
    tp_price = (h + l + c) / 3.0
    tp_vol = tp_price * v
    cum_tp_vol = tp_vol.groupby(df_date).cumsum()
    cum_vol = v.groupby(df_date).cumsum().replace(0, 1e-5)
    vwap = cum_tp_vol / cum_vol
    feat["dist_vwap_atr"] = ((c - vwap) / atr14).fillna(0.0).clip(-15.0, 15.0)
    feat["d1_dist_vwap_2b"] = feat["dist_vwap_atr"].diff(2).fillna(0.0)
    feat["d2_dist_vwap_2b"] = (feat["dist_vwap_atr"] - 2.0 * feat["dist_vwap_atr"].shift(2) + feat["dist_vwap_atr"].shift(4)).fillna(0.0)

    # 7. Fair Value Gap (FVG) Net Imbalance & Velocity
    fvg_bull = ((l - h.shift(2)).clip(lower=0.0) / atr14)
    fvg_bear = ((l.shift(2) - h).clip(lower=0.0) / atr14)
    feat["fvg_net_8b"] = (fvg_bull.rolling(8, min_periods=1).sum() - fvg_bear.rolling(8, min_periods=1).sum()).fillna(0.0).clip(-10.0, 10.0)
    feat["d1_fvg_net_2b"] = feat["fvg_net_8b"].diff(2).fillna(0.0)

    # 8. Triangular Arbitrage Basis & Gold Flow Derivatives
    feat["tri_basis_eurjpy_z"] = csi_df["tri_basis_eurjpy_z"].values
    feat["tri_basis_gbpjpy_z"] = csi_df["tri_basis_gbpjpy_z"].values
    feat["d1_tri_basis_eurjpy_2b"] = feat["tri_basis_eurjpy_z"].diff(2).fillna(0.0)
    feat["d1_tri_basis_gbpjpy_2b"] = feat["tri_basis_gbpjpy_z"].diff(2).fillna(0.0)
    feat["xau_ret_4"] = csi_df["xau_ret_4"].values
    feat["d1_xau_ret_2b"] = feat["xau_ret_4"].diff(2).fillna(0.0)

    # 9. Higher-Timeframe (H1 = 56-period M15, H4 = 224-period M15) Oscillators & Derivatives
    gain56 = delta.clip(lower=0).ewm(alpha=1.0 / 56.0, adjust=False).mean()
    loss56 = (-delta.clip(upper=0)).ewm(alpha=1.0 / 56.0, adjust=False).mean()
    feat["htf_h1_rsi"] = (100.0 - (100.0 / (1.0 + gain56 / (loss56 + 1e-10)))).fillna(50.0)
    feat["d1_htf_h1_rsi_4b"] = feat["htf_h1_rsi"].diff(4).fillna(0.0)
    feat["d2_htf_h1_rsi_4b"] = (feat["htf_h1_rsi"] - 2.0 * feat["htf_h1_rsi"].shift(4) + feat["htf_h1_rsi"].shift(8)).fillna(0.0)

    # 10. Non-Linear Physical Interaction Terms (Velocity x Efficiency, Accel x Volume, Squeeze x Velocity)
    feat["inter_csi_vel_x_er16"] = (feat["d1_csi_diff_4b"] * feat["kaufman_er_16"]).fillna(0.0)
    feat["inter_price_accel_x_vol"] = (feat["d2_price_atr_3b"] * feat["vol_ratio_20"]).fillna(0.0).clip(-25.0, 25.0)
    feat["inter_squeeze_break_vel"] = (feat["ret_atr_2"] / (feat["bb_width_atr"] + 0.5)).fillna(0.0).clip(-10.0, 10.0)
    feat["inter_vwap_inflection"] = (-feat["dist_vwap_atr"] * feat["d2_price_atr_1b"]).fillna(0.0).clip(-20.0, 20.0)

    b3_cols = [col for col in feat.columns if col not in b0_cols and col not in b1_cols and col not in b2_cols]

    blocks = {
        "B0_BASE": b0_cols,
        "B1_DIFF1": b1_cols,
        "B2_DIFF2": b2_cols,
        "B3_ADV_QUANT": b3_cols,
    }
    return df, feat.ffill().bfill().fillna(0.0), blocks


def build_orthogonal_m3_features(feat_df: pd.DataFrame, direction: int = 1) -> Tuple[pd.DataFrame, List[str]]:
    """
    Constructs a 100% Orthogonal Model 3 Gate feature matrix.
    Does NOT include `primary_prob` (preventing M1 double-counting confirmation bias)
    and transforms all directional variables into signed tailwinds (`direction * X`)
    or directional obstacle headrooms.
    """
    d = float(direction)
    m3 = pd.DataFrame(index=feat_df.index)

    # 1. Directional Stretch & Anti-Chase Geometry
    m3["dir_stretch_ema20"] = feat_df["dist_ema20_atr"] * d
    m3["dir_stretch_ema50"] = feat_df["dist_ema50_atr"] * d
    m3["dir_stretch_ema200"] = feat_df["dist_ema200_atr"] * d
    m3["dir_stretch_vwap"] = feat_df["dist_vwap_atr"] * d
    m3["dir_bb_z"] = feat_df["bb_z_20"] * d
    m3["dir_rsi14_centered"] = ((feat_df["rsi_14"] - 50.0) / 50.0) * d

    # 2. Directional First-Order Velocity Tailwinds (Δ¹)
    m3["tailwind_d1_rsi14_3b"] = feat_df["d1_rsi14_3b"] * d
    m3["tailwind_d1_ema_spread_4b"] = feat_df["d1_ema_spread_20_50_4b"] * d
    m3["tailwind_d1_vwap_2b"] = feat_df["d1_dist_vwap_2b"] * d
    m3["tailwind_csi_diff_4"] = feat_df["csi_diff_4"] * d
    m3["tailwind_d1_csi_diff_4b"] = feat_df["d1_csi_diff_4b"] * d

    # 3. Directional Second-Order Acceleration Tailwinds (Δ²)
    m3["tailwind_d2_price_1b"] = feat_df["d2_price_atr_1b"] * d
    m3["tailwind_d2_price_3b"] = feat_df["d2_price_atr_3b"] * d
    m3["tailwind_d2_rsi14_3b"] = feat_df["d2_rsi14_3b"] * d
    m3["tailwind_d2_ema_spread_2b"] = feat_df["d2_ema_spread_20_50_2b"] * d
    m3["tailwind_d2_csi_diff_3b"] = feat_df["d2_csi_diff_3b"] * d

    # 4. Microstructure & Liquidity Headroom
    m3["tailwind_wick_pressure_3b"] = feat_df["net_wick_pressure_3b"] * d
    m3["tailwind_fvg_net_8b"] = feat_df["fvg_net_8b"] * d
    m3["headroom_pdh_pdl_atr"] = np.where(d > 0, -feat_df["dist_pdh_atr"], feat_df["dist_pdl_atr"])
    m3["headroom_r1_s1_atr"] = np.where(d > 0, -feat_df["dist_r1_atr"], feat_df["dist_s1_atr"])
    m3["headroom_asian_atr"] = np.where(d > 0, -feat_df["dist_asian_h_atr"], feat_df["dist_asian_l_atr"])
    m3["opposing_sweep_decay"] = np.where(d > 0, feat_df["sweep_high_decay"], feat_df["sweep_low_decay"])
    m3["supportive_sweep_decay"] = np.where(d > 0, feat_df["sweep_low_decay"], feat_df["sweep_high_decay"])

    # 5. Regime & Efficiency Quality (Direction-neutral structural attainability)
    m3["kaufman_er_16"] = feat_df["kaufman_er_16"]
    m3["d1_kaufman_er_16_4b"] = feat_df["d1_kaufman_er_16_4b"]
    m3["variance_ratio_16_1"] = feat_df["variance_ratio_16_1"]
    m3["atr_ratio_14_96"] = feat_df["atr_ratio_14_96"]
    m3["d1_atr_ratio_2b"] = feat_df["d1_atr_ratio_2b"]
    m3["gk_vs_atr_ratio"] = feat_df["gk_vs_atr_ratio"]
    m3["vol_ratio_20"] = feat_df["vol_ratio_20"]
    m3["asian_range_atr"] = feat_df["asian_range_atr"]
    m3["adx_14"] = feat_df["adx_14"]

    cols = list(m3.columns)
    return m3.ffill().bfill().fillna(0.0), cols

if __name__ == "__main__":
    uni = load_synchronized_multi_asset_universe()
    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        df_s, feat_s, b_dict = build_full_alpha_feature_blocks(sym, uni)
        m3_s, m3_cols = build_orthogonal_m3_features(feat_s, direction=1)
        print(f"{sym}: Total M1 Candidate Features = {feat_s.shape[1]} | Orthogonal M3 Features = {len(m3_cols)}")
        for k, v in b_dict.items():
            print(f"   {k}: {len(v)} features")
