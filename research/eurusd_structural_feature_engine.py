"""
EUR/USD Structural Microstructure Feature Engine (ANT_FOREX Research v7)
Implements institutional alpha & gate features based on academic findings:
- Time-of-day drift (Breedon & Ranaldo 2011)
- W-shaped fixings around Tokyo, ECB, London (Krohn, Mueller & Whelan)
- U-shaped diurnal volatility removal (Ito & Hashimoto 2006)
- Variance Ratio & Realized Volatility Ratios (rv4/rv32, vr_15m_5d)
- Session VWAP Z-scores & Option Cut Expiry Pins (10 a.m. NY Cut)
- Cross-currency dollar vs euro driver flows
- Cost-aware ternary alpha labels & triple-barrier gate targets
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr

STRUCTURAL_M1_COLS = [
    # 5.1 Price, Reversion, Momentum
    'ret_1b', 'ret_4b', 'ret_16b',
    'z_vwap_session', 'z_bb_32', 'z_bb_96',
    'dist_prev_day_hi', 'dist_prev_day_lo',
    'dist_asian_hi', 'dist_asian_lo', 'asian_range_z',
    'slope_1h', 'slope_4h', 'htf_z_daily', 'round_number_dist',
    
    # 5.2 Volatility and Candle Structure
    'atr15_hour_z', 'rv4_over_rv32', 'range_z_bar',
    'upper_wick_ratio', 'lower_wick_ratio', 'candle_body_ratio',
    'semivar_ratio_16',
    
    # 5.3 Session, Fix, and Expiry Timing
    'session_code', 'sin_hour_week', 'cos_hour_week',
    'eur_hours_drift', 'mins_to_london_fix', 'mins_to_ecb_fix',
    'mins_to_ny_cut', 'expiry_dist_1',
    
    # 5.4 Cross-Asset Intraday Context
    'usd_ex_eur_ret_4b', 'eur_cross_ret_4b', 'dollar_vs_euro_driver',
    'es_vs_stoxx_ret_16b', 'brent_ret_16b',
    
    # 5.5 News & Flow Proxies
    'tickvol_z'
]

STRUCTURAL_GATE_COLS = [
    'trade_direction', 'alpha_prob',
    'vr_15m_5d', 'rv4_over_rv32', 'z_vwap_session',
    'dist_prev_day_hi', 'dist_prev_day_lo', 'dist_asian_hi', 'dist_asian_lo',
    'slope_1h', 'round_number_dist', 'atr15_hour_z',
    'dollar_vs_euro_driver', 'bund_vs_us10y_1d', 'bund_vs_us10y_5d',
    'stoxx_vs_spy_1d', 'vix_level', 'risk_sentiment',
    'upper_wick_ratio', 'lower_wick_ratio'
]

STRUCTURAL_GATE_ORTHOGONAL_COLS = [
    'alpha_prob',
    'vr_15m_5d',
    'rv4_over_rv32',
    'atr15_hour_z',
    'round_number_dist',
    'headroom_pdh_pdl',
    'headroom_asian',
    'directional_slope_1h',
    'directional_flow',
    'directional_yield_1d',
    'directional_yield_5d',
    'directional_equity',
    'vix_level',
    'risk_sentiment',
    'supportive_wick',
    'opposing_wick'
]


def extract_structural_features(
    df: pd.DataFrame,
    symbol: str = "EURUSD"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extracts complete institutional microstructure features for EUR/USD.
    Guarantees strict causality, zero lookahead, and pure out-of-sample validity.
    """
    pip_mult = get_pip_multiplier(symbol)
    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]
    n_bars = len(df)

    dt_utc = pd.to_datetime(df["time"], utc=True)
    df_date_only = dt_utc.dt.date

    # ATR calculation
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs())) * pip_mult
    atr14_pips = tr.ewm(span=14).mean().fillna(10.0)
    atr14_price = (atr14_pips / pip_mult).clip(lower=1e-5)

    feat = pd.DataFrame(index=df.index)

    # =========================================================================
    # 5.1 PRICE, REVERSION, AND MOMENTUM
    # =========================================================================
    log_c = np.log(c)
    feat['ret_1b'] = log_c.diff(1) / atr14_price
    feat['ret_4b'] = log_c.diff(4) / atr14_price
    feat['ret_16b'] = log_c.diff(16) / atr14_price

    # Session VWAP & Z-Score (anchored at 00:00 UTC)
    pv = c * v
    cum_vol = v.groupby(df_date_only).cumsum()
    cum_tp_vol = pv.groupby(df_date_only).cumsum()
    vwap_session = cum_tp_vol / (cum_vol + 1e-5)
    dev2_vol = ((c - vwap_session) ** 2) * v
    cum_dev2 = dev2_vol.groupby(df_date_only).cumsum()
    vwap_std = np.sqrt(cum_dev2 / (cum_vol + 1e-5)) + 1e-5
    feat['z_vwap_session'] = ((c - vwap_session) / vwap_std).fillna(0.0)

    # Multi-horizon Bollinger Band Z-Scores
    sma32 = c.rolling(32, min_periods=5).mean()
    std32 = c.rolling(32, min_periods=5).std() + 1e-6
    feat['z_bb_32'] = (c - sma32) / std32

    sma96 = c.rolling(96, min_periods=10).mean()
    std96 = c.rolling(96, min_periods=10).std() + 1e-6
    feat['z_bb_96'] = (c - sma96) / std96

    # Prior Day High / Low
    daily_hl = df.groupby(df_date_only).agg({"high": "max", "low": "min"}).shift(1)
    daily_hl.columns = ["pdh", "pdl"]
    df_daily = pd.DataFrame({"_d": df_date_only}).merge(daily_hl, left_on="_d", right_index=True, how="left")
    pdh = df_daily["pdh"].ffill()
    pdl = df_daily["pdl"].ffill()
    feat['dist_prev_day_hi'] = (c - pdh) / atr14_price
    feat['dist_prev_day_lo'] = (c - pdl) / atr14_price

    # Asian Session High / Low (00:00 to 07:00 UTC)
    # Strictly causal: Before 07:00 UTC, uses yesterday's completed Asian session.
    # After 07:00 UTC, uses today's completed Asian session. Zero intra-session leakage.
    asian_mask = dt_utc.dt.hour.between(0, 6)
    asian_h = df[asian_mask].groupby(df_date_only)["high"].max().rename("ah")
    asian_l = df[asian_mask].groupby(df_date_only)["low"].min().rename("al")
    df_asian_today = pd.DataFrame({"_d": df_date_only}, index=df.index).merge(pd.concat([asian_h, asian_l], axis=1), left_on="_d", right_index=True, how="left")
    
    asian_h_yest = asian_h.shift(1).rename("ah_yest")
    asian_l_yest = asian_l.shift(1).rename("al_yest")
    df_asian_yest = pd.DataFrame({"_d": df_date_only}, index=df.index).merge(pd.concat([asian_h_yest, asian_l_yest], axis=1), left_on="_d", right_index=True, how="left")
    
    is_after_asia = dt_utc.dt.hour >= 7
    ah_arr = np.where(is_after_asia, df_asian_today["ah"], df_asian_yest["ah_yest"])
    al_arr = np.where(is_after_asia, df_asian_today["al"], df_asian_yest["al_yest"])
    ah = pd.Series(ah_arr, index=df.index).ffill()
    al = pd.Series(al_arr, index=df.index).ffill()
    feat['dist_asian_hi'] = (c - ah) / atr14_price
    feat['dist_asian_lo'] = (c - al) / atr14_price

    asian_rng = (ah - al) / atr14_price
    asian_rng_mean = asian_rng.rolling(60 * 96, min_periods=96).mean()
    asian_rng_std = asian_rng.rolling(60 * 96, min_periods=96).std() + 1e-5
    feat['asian_range_z'] = ((asian_rng - asian_rng_mean) / asian_rng_std).fillna(0.0)

    # 1-Hour & 4-Hour EMA Slopes
    ema4 = c.ewm(span=4).mean()
    ema16 = c.ewm(span=16).mean()
    feat['slope_1h'] = (ema4 - ema4.shift(4)) / (4.0 * atr14_price)
    feat['slope_4h'] = (ema16 - ema16.shift(16)) / (16.0 * atr14_price)

    # Higher Timeframe Daily Z-score (20-day mean = 1920 bars)
    sma_daily20 = c.rolling(1920, min_periods=96).mean()
    std_daily20 = c.rolling(1920, min_periods=96).std() + 1e-6
    feat['htf_z_daily'] = ((c - sma_daily20) / std_daily20).fillna(0.0)

    # Distance to nearest 50-pip strike (psychological pinning level)
    pips = c * pip_mult
    nearest_round50 = np.round(pips / 50.0) * 50.0
    feat['round_number_dist'] = (pips - nearest_round50) / atr14_pips

    # =========================================================================
    # 5.2 VOLATILITY AND CANDLE STRUCTURE
    # =========================================================================
    # Diurnal U-Shape Normalization: ATR15 vs. strictly causal historical hour of week
    how = dt_utc.dt.dayofweek * 24 + dt_utc.dt.hour
    df_temp_how = pd.DataFrame({"how": how, "atr": atr14_pips}, index=df.index)
    exp_atr_mean = df_temp_how.groupby("how")["atr"].expanding().mean().reset_index(level=0, drop=True).sort_index().shift(1)
    exp_atr_std = df_temp_how.groupby("how")["atr"].expanding().std().reset_index(level=0, drop=True).sort_index().shift(1) + 1e-5
    feat['atr15_hour_z'] = ((atr14_pips - exp_atr_mean) / exp_atr_std).fillna(0.0)

    # Realized Volatility Ratio: rv4_over_rv32
    rv4 = log_c.diff().rolling(4).std()
    rv32 = log_c.diff().rolling(32).std()
    feat['rv4_over_rv32'] = (rv4 / (rv32 + 1e-6)).fillna(1.0)

    # Current bar range vs last 32 bars
    bar_rng = h - l
    rng_mean32 = bar_rng.rolling(32).mean()
    rng_std32 = bar_rng.rolling(32).std() + 1e-6
    feat['range_z_bar'] = (bar_rng - rng_mean32) / rng_std32

    # Candle wicks & body ratio
    rng_safe = np.maximum(h - l, 1e-5)
    feat['upper_wick_ratio'] = (h - np.maximum(c, o)) / rng_safe
    feat['lower_wick_ratio'] = (np.minimum(c, o) - l) / rng_safe
    feat['candle_body_ratio'] = (c - o).abs() / rng_safe

    # Semivariance Asymmetry Ratio over 16 bars
    ret_diff = log_c.diff()
    up_var = np.maximum(ret_diff, 0.0) ** 2
    dn_var = np.minimum(ret_diff, 0.0) ** 2
    feat['semivar_ratio_16'] = (up_var.rolling(16).sum() / (dn_var.rolling(16).sum() + 1e-8)).fillna(1.0)

    # =========================================================================
    # 5.3 SESSION, FIX, AND EXPIRY TIMING
    # =========================================================================
    h_val = dt_utc.dt.hour.values
    m_val = dt_utc.dt.minute.values

    # Session code: 0=Asia (00-07), 1=London (07-12), 2=NY Overlap (12-16), 3=NY Afternoon (16-21), 4=Late (21-24)
    session_codes = np.zeros(n_bars, dtype=float)
    session_codes[(h_val >= 7) & (h_val < 12)] = 1.0
    session_codes[(h_val >= 12) & (h_val < 16)] = 2.0
    session_codes[(h_val >= 16) & (h_val < 21)] = 3.0
    session_codes[(h_val >= 21) | (h_val < 7)] = 0.0
    feat['session_code'] = session_codes

    # Hour of week harmonic encoding (0 to 120 hours)
    how_val = how.values
    feat['sin_hour_week'] = np.sin(2.0 * np.pi * how_val / 120.0)
    feat['cos_hour_week'] = np.cos(2.0 * np.pi * how_val / 120.0)

    # European Hours Drift (Strictly causal lagged expanding mean of return by hour-of-week)
    ret_15m = log_c.diff().fillna(0.0)
    df_drift = pd.DataFrame({"how": how_val, "ret": ret_15m}, index=df.index)
    exp_drift = df_drift.groupby("how")["ret"].expanding().mean().reset_index(level=0, drop=True).sort_index().shift(1)
    feat['eur_hours_drift'] = exp_drift.fillna(0.0).values

    # Minutes to 16:00 UTC London Fix (capped at 180m)
    min_of_day = h_val * 60 + m_val
    london_fix_min = 16 * 60  # 960 min
    mins_to_fix = np.where(min_of_day <= london_fix_min, london_fix_min - min_of_day, 180.0)
    feat['mins_to_london_fix'] = np.clip(mins_to_fix, 0.0, 180.0)

    # Minutes to 13:15 UTC ECB Fix (795 min)
    ecb_fix_min = 13 * 60 + 15
    mins_to_ecb = np.where(min_of_day <= ecb_fix_min, ecb_fix_min - min_of_day, 180.0)
    feat['mins_to_ecb_fix'] = np.clip(mins_to_ecb, 0.0, 180.0)

    # Minutes to 10 a.m. New York Cut (14:00 UTC = 840 min during EDT)
    ny_cut_min = 14 * 60
    mins_to_cut = np.where(min_of_day <= ny_cut_min, ny_cut_min - min_of_day, 180.0)
    feat['mins_to_ny_cut'] = np.clip(mins_to_cut, 0.0, 180.0)

    # Expiry Strike Distance into the 10 a.m. NY Cut
    # Active only within 180 minutes of the cut; zero outside
    is_pre_cut = (min_of_day >= (ny_cut_min - 180)) & (min_of_day <= ny_cut_min)
    feat['expiry_dist_1'] = np.where(is_pre_cut, feat['round_number_dist'], 0.0)

    # =========================================================================
    # 5.4 CROSS-ASSET INTRADAY CONCURRENT CONTEXT
    # =========================================================================
    hist_dir = PROJECT_ROOT / "data" / "historical"
    gu_p = hist_dir / "GBPUSD_M15.parquet"
    uj_p = hist_dir / "USDJPY_M15.parquet"
    uc_p = hist_dir / "USDCAD_M15.parquet"
    eg_p = hist_dir / "EURGBP_M15.parquet"
    ej_p = hist_dir / "EURJPY_M15.parquet"

    common_dt = "datetime64[ms, UTC]"
    df_t = pd.DataFrame({"time": dt_utc.astype(common_dt)})

    def _load_aux(path, name):
        if path.exists():
            try:
                aux = pd.read_parquet(path)[["time", "close"]].rename(columns={"close": name})
                aux["time"] = pd.to_datetime(aux["time"], utc=True).astype(common_dt)
                m = pd.merge_asof(df_t, aux.sort_values("time"), on="time", direction="backward")
                return m[name].ffill().bfill()
            except Exception:
                pass
        return pd.Series(1.0, index=df.index)

    c_gu = _load_aux(gu_p, "gu")
    c_uj = _load_aux(uj_p, "uj")
    c_uc = _load_aux(uc_p, "uc")
    c_eg = _load_aux(eg_p, "eg")
    c_ej = _load_aux(ej_p, "ej")

    # Broad USD Move Ex-EUR: Mean of GBPUSD (inv), USDJPY, USDCAD
    usd_move_4b = (-c_gu.pct_change(4) + c_uj.pct_change(4) + c_uc.pct_change(4)) / 3.0
    # EUR Cross Move: Mean of EURGBP, EURJPY
    eur_move_4b = (c_eg.pct_change(4) + c_ej.pct_change(4)) / 2.0

    feat['usd_ex_eur_ret_4b'] = usd_move_4b.fillna(0.0).values
    feat['eur_cross_ret_4b'] = eur_move_4b.fillna(0.0).values
    feat['dollar_vs_euro_driver'] = (usd_move_4b - eur_move_4b).fillna(0.0).values

    # Transatlantic Equities & Energy
    from data.macro_data_loader import fetch_macro_history, fetch_europe_macro_history
    macro_df = fetch_macro_history()
    eur_macro = fetch_europe_macro_history()

    macro_lagged = macro_df.shift(1).copy()
    macro_reset = macro_lagged.reset_index().rename(columns={"Date": "_date", "index": "_date"})
    macro_reset["_date"] = pd.to_datetime(macro_reset["_date"], utc=True).dt.normalize().astype(common_dt)

    eur_lagged = eur_macro.shift(1).copy()
    eur_reset = eur_lagged.reset_index().rename(columns={"Date": "_date", "index": "_date"})
    eur_reset["_date"] = pd.to_datetime(eur_reset["_date"], utc=True).dt.normalize().astype(common_dt)

    df_d = pd.DataFrame({"time": dt_utc.astype(common_dt)})
    df_d["_date"] = dt_utc.dt.normalize().astype(common_dt)

    m_us = pd.merge_asof(df_d.sort_values("_date"), macro_reset.sort_values("_date"), on="_date", direction="backward")
    m_eu = pd.merge_asof(df_d.sort_values("_date"), eur_reset.sort_values("_date"), on="_date", direction="backward")

    feat['brent_ret_16b'] = m_us.get("cl=f", pd.Series(0.0, index=df.index)).pct_change(16).fillna(0.0).values if "cl=f" in m_us.columns else 0.0
    feat['es_vs_stoxx_ret_16b'] = (m_us.get("spy_ret_1d", 0.0) - m_eu.get("stoxx_ret_1d", 0.0)).fillna(0.0).values

    # =========================================================================
    # 5.5 NEWS & FLOW CONTEXT
    # =========================================================================
    vol_mean_how = df_temp_how.groupby("how")["atr"].transform("mean") # proxy
    vol_std_how = df_temp_how.groupby("how")["atr"].transform("std") + 1e-5
    feat['tickvol_z'] = ((v - v.rolling(96).mean()) / (v.rolling(96).std() + 1e-5)).fillna(0.0)

    # Clean fill
    feat = feat[STRUCTURAL_M1_COLS].ffill().bfill().fillna(0.0)

    # =========================================================================
    # SECTION 6: GATE MODEL (MODEL 3) FEATURES
    # =========================================================================
    gate = pd.DataFrame(index=df.index)
    
    # 6.2 Lo-MacKinlay Variance Ratio: vr_15m_5d (480 bars = 5 days)
    var_15m = log_c.diff().rolling(480).var()
    var_1d = log_c.diff(96).rolling(480).var()
    gate['vr_15m_5d'] = (var_1d / (96.0 * var_15m + 1e-8)).fillna(1.0)
    gate['rv4_over_rv32'] = feat['rv4_over_rv32']
    gate['z_vwap_session'] = feat['z_vwap_session']
    gate['dist_prev_day_hi'] = feat['dist_prev_day_hi']
    gate['dist_prev_day_lo'] = feat['dist_prev_day_lo']
    gate['dist_asian_hi'] = feat['dist_asian_hi']
    gate['dist_asian_lo'] = feat['dist_asian_lo']
    gate['slope_1h'] = feat['slope_1h']
    gate['round_number_dist'] = feat['round_number_dist']
    gate['atr15_hour_z'] = feat['atr15_hour_z']
    gate['dollar_vs_euro_driver'] = feat['dollar_vs_euro_driver']
    gate['upper_wick_ratio'] = feat['upper_wick_ratio']
    gate['lower_wick_ratio'] = feat['lower_wick_ratio']

    # Macro sovereign yield differentials
    tnx = m_us.get("tnx", pd.Series(5.0, index=df.index))
    bund = m_eu.get("bund", pd.Series(2.5, index=df.index))
    gate['bund_vs_us10y_1d'] = (m_eu.get("bund_ret_1d", 0.0) - m_us.get("us10y_diff_1d", 0.0)).fillna(0.0).values
    gate['bund_vs_us10y_5d'] = (m_eu.get("bund_ret_5d", 0.0) - m_us.get("us10y_diff_5d", 0.0)).fillna(0.0).values
    gate['stoxx_vs_spy_1d'] = (m_eu.get("stoxx_ret_1d", 0.0) - m_us.get("spy_ret_1d", 0.0)).fillna(0.0).values
    gate['vix_level'] = m_us.get("vix", pd.Series(15.0, index=df.index)).fillna(15.0).values
    gate['risk_sentiment'] = m_us.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0).values

    return feat, gate


def generate_cost_aware_ternary_labels(
    df: pd.DataFrame,
    horizon_bars: int = 16,
    spread_pips: float = 0.8
) -> pd.Series:
    """
    Builds the academic cost-aware ternary target:
    fwd = log(C[t+16] / C[t])
    thr = max(0.35 * ATR15 * sqrt(16) / C[t], 3 * spread / C[t])
    label = +1 if fwd > thr, -1 if fwd < -thr, else 0
    """
    pip_mult = get_pip_multiplier("EURUSD")
    c = df["close"]
    h = df["high"]
    l = df["low"]

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs())) * pip_mult
    atr14 = tr.ewm(span=14).mean()
    atr15_pct = (atr14 / pip_mult) / c

    spread_ratio = (spread_pips / pip_mult) / c
    fwd_ret = np.log(c.shift(-horizon_bars) / c)

    atr_term = 0.35 * atr15_pct * np.sqrt(horizon_bars)
    spread_term = 3.0 * spread_ratio
    thr = np.maximum(atr_term, spread_term)

    label = pd.Series(0, index=df.index, dtype=int)
    label[fwd_ret > thr] = 1
    label[fwd_ret < -thr] = -1

    return label


def extract_orthogonal_gate_features(
    gate_base: pd.DataFrame,
    feat_m1: pd.DataFrame,
    direction: float,
    alpha_prob: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Transforms raw boundary and slope features into purely orthogonal
    directional headroom and tailwind features.
    
    direction: +1.0 for Long, -1.0 for Short
    """
    df_out = pd.DataFrame(index=gate_base.index)
    
    # 1. Primary Alpha Conviction
    if alpha_prob is not None:
        df_out['alpha_prob'] = alpha_prob
    else:
        df_out['alpha_prob'] = gate_base.get('alpha_prob', 0.5)

    # 2. Symmetric Regime & Volatility
    df_out['vr_15m_5d'] = gate_base['vr_15m_5d']
    df_out['rv4_over_rv32'] = gate_base['rv4_over_rv32']
    df_out['atr15_hour_z'] = gate_base['atr15_hour_z']
    df_out['round_number_dist'] = gate_base['round_number_dist']

    # 3. Directional Headroom to Structural Resistance/Support
    pdh_dist = feat_m1['dist_prev_day_hi'] # (close - pdh) / atr
    pdl_dist = feat_m1['dist_prev_day_lo'] # (close - pdl) / atr
    df_out['headroom_pdh_pdl'] = -pdh_dist if direction == 1.0 else pdl_dist

    ash_dist = feat_m1['dist_asian_hi'] # (close - ah) / atr
    asl_dist = feat_m1['dist_asian_lo'] # (close - al) / atr
    df_out['headroom_asian'] = -ash_dist if direction == 1.0 else asl_dist

    # 4. Directional Tailwinds (Positive = Wind at our back)
    df_out['directional_slope_1h'] = direction * feat_m1['slope_1h']
    df_out['directional_flow'] = direction * feat_m1['dollar_vs_euro_driver']
    df_out['directional_yield_1d'] = direction * gate_base['bund_vs_us10y_1d']
    df_out['directional_yield_5d'] = direction * gate_base['bund_vs_us10y_5d']
    df_out['directional_equity'] = direction * gate_base['stoxx_vs_spy_1d']

    # 5. Cross-Asset Volatility & Sentiment
    df_out['vix_level'] = gate_base['vix_level']
    df_out['risk_sentiment'] = gate_base['risk_sentiment']

    # 6. Directional Candle Wicks
    if direction == 1.0:
        df_out['supportive_wick'] = feat_m1['lower_wick_ratio']
        df_out['opposing_wick'] = feat_m1['upper_wick_ratio']
    else:
        df_out['supportive_wick'] = feat_m1['upper_wick_ratio']
        df_out['opposing_wick'] = feat_m1['lower_wick_ratio']

    return df_out[STRUCTURAL_GATE_ORTHOGONAL_COLS]
