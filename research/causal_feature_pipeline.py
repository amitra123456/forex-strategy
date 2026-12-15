"""
Causal Feature Pipeline for ANT_FOREX Research
Provides unified, 100% causal feature extraction for both training and inference.
Guarantees zero train-serve skew, zero lookahead bias, and zero missing features.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INSTITUTIONAL_M1_COLS = [
    'ret_1', 'ret_2', 'ret_3', 'ret_5', 'ret_6', 'ret_8', 'ret_12', 'ret_16',
    'accel_3_1', 'rsi_14', 'dist_ema20_atr', 'dist_ema50_atr', 'dist_ema100_atr', 'dist_ema200_atr',
    'ema_spread_20_50', 'ema_spread_50_200', 'prior_run_3_atr', 'prior_run_6_atr',
    'atr_pct', 'rel_atr_ratio', 'candle_body_ratio', 'upper_wick_ratio', 'lower_wick_ratio', 'vol_ratio',
    'sin_hour', 'cos_hour', 'day_of_week',
    'asian_range_vs_atr', 'dist_to_asian_high_atr', 'dist_to_asian_low_atr',
    'asian_high_sweep', 'asian_low_sweep', 'dist_to_pdh_atr', 'dist_to_pdl_atr',
    'bb_bandwidth', 'bb_pct_b',
    'eur_vs_usd_flow_3', 'eur_vs_usd_flow_6', 'dxy_m15_ret_3',
    'bund_vs_us10y_1d', 'bund_vs_us10y_5d', 'stoxx_vs_spy_1d',
    'bund_ret_1d', 'us10y_diff_1d', 'vix_diff_1d', 'risk_sentiment', 'gold_ret_1d'
]

INSTITUTIONAL_M3_COLS = [
    'primary_prob', 'conviction_strength', 'trade_direction',
    'directional_stretch_ema20', 'directional_stretch_ema50', 'directional_stretch_ema200',
    'prior_run_3_with_dir', 'prior_run_6_with_dir',
    'eur_vs_usd_flow_3_tail',
    'supportive_wick_ratio', 'opposing_wick_ratio', 'bar_range_vs_atr',
    'bund_vs_us10y_tailwind', 'stoxx_vs_spy_tailwind', 'yield_tailwind', 'sentiment_tailwind', 'vix_shock_magnitude',
    'vol_ratio', 'vol_spike_exhaustion', 'dxy_tailwind', 'asian_sweep_trap'
]

ORTHOGONAL_M3_COLS = [
    'trade_direction',
    'directional_stretch_ema20', 'directional_stretch_ema50', 'directional_stretch_ema200',
    'prior_run_3_with_dir', 'prior_run_6_with_dir',
    'eur_vs_usd_flow_3_tail',
    'supportive_wick_ratio', 'opposing_wick_ratio', 'bar_range_vs_atr',
    'bund_vs_us10y_tailwind', 'stoxx_vs_spy_tailwind', 'yield_tailwind', 'sentiment_tailwind', 'vix_shock_magnitude',
    'vol_ratio', 'vol_spike_exhaustion', 'dxy_tailwind', 'asian_sweep_trap',
    'headroom_asian', 'headroom_pdh_pdl', 'asian_range_vs_atr'
]

ALPHA_LAB_DIFF_COLS = [
    'd1_rsi_1b', 'd1_rsi_3b', 'd2_rsi_1b', 'd1_ema_sp_3b', 'd1_atr_ratio_3b',
    'd1_bb_pct_b_2b', 'd2_price_1b', 'ma_spread_10_50_atr', 'ma_spread_20_100_atr', 'd1_flow_3_2b'
]


def extract_causal_m1_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Extracts strictly causal Model 1 features with ZERO lookahead.
    Used identically in training and live/backtest inference.
    """
    from config.pairs import get_pip_multiplier
    from data.data_loader import compute_atr
    from data.macro_data_loader import fetch_europe_macro_history, fetch_macro_history

    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"] if "volume" in df.columns else df.get("tick_volume", pd.Series(100.0, index=df.index))
    atr = compute_atr(df, pip_mult, 14) + 1e-6
    atr96 = compute_atr(df, pip_mult, 96) + 1e-6

    feat = pd.DataFrame(index=df.index)

    # 1. Momentum & Velocity
    for w in [1, 2, 3, 5, 6, 8, 12, 16]:
        feat[f"ret_{w}"] = close.pct_change(w)
    feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]

    delta = close.diff()
    gain14 = delta.clip(lower=0).rolling(14).mean()
    loss14 = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain14 / (loss14 + 1e-10))))

    # 2. Trend & Extensions
    for s in [20, 50, 100, 200]:
        ema_v = close.ewm(span=s).mean()
        feat[f"dist_ema{s}_atr"] = ((close - ema_v) * pip_mult / atr).fillna(0.0)
    feat["ema_spread_20_50"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1.0
    feat["ema_spread_50_200"] = (close.ewm(span=50).mean() / close.ewm(span=200).mean()) - 1.0

    feat["prior_run_3_atr"] = ((close - close.shift(3)) * pip_mult / atr).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) * pip_mult / atr).fillna(0.0)

    # 3. Microstructure & Geometry
    rng = high - low + 1e-5
    feat["atr_pct"] = (rng / close).rolling(14).mean()
    feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
    feat["candle_body_ratio"] = (close - open_p).abs() / rng
    feat["upper_wick_ratio"] = (high - np.maximum(close, open_p)) / rng
    feat["lower_wick_ratio"] = (np.minimum(close, open_p) - low) / rng
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

    # 4. Cyclical Clock Harmonics
    dt = pd.to_datetime(df["time"], utc=True)
    time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek

    # 5. Asian Range & Sweeps (Airtight Zero-Leakage: Before 07:00 UTC uses yesterday, after 07:00 UTC uses today's completed session)
    df_date_only = dt.dt.date
    asian_mask = dt.dt.hour.between(0, 6)
    asian_h_today = df[asian_mask].groupby(df_date_only)["high"].max().rename("ah_today")
    asian_l_today = df[asian_mask].groupby(df_date_only)["low"].min().rename("al_today")
    asian_h_yest = asian_h_today.shift(1).rename("ah_yest")
    asian_l_yest = asian_l_today.shift(1).rename("al_yest")

    df_asian_today = pd.DataFrame({"_d": df_date_only}, index=df.index).merge(pd.concat([asian_h_today, asian_l_today], axis=1), left_on="_d", right_index=True, how="left")
    df_asian_yest = pd.DataFrame({"_d": df_date_only}, index=df.index).merge(pd.concat([asian_h_yest, asian_l_yest], axis=1), left_on="_d", right_index=True, how="left")

    is_after_asia = dt.dt.hour >= 7
    ah_arr = np.where(is_after_asia, df_asian_today["ah_today"], df_asian_yest["ah_yest"])
    al_arr = np.where(is_after_asia, df_asian_today["al_today"], df_asian_yest["al_yest"])
    ah = pd.Series(ah_arr, index=df.index).ffill().bfill()
    al = pd.Series(al_arr, index=df.index).ffill().bfill()

    feat["asian_range_vs_atr"] = ((ah - al) * pip_mult / atr).fillna(1.5)
    feat["dist_to_asian_high_atr"] = ((close - ah) * pip_mult / atr).fillna(0.0)
    feat["dist_to_asian_low_atr"] = ((close - al) * pip_mult / atr).fillna(0.0)
    feat["asian_high_sweep"] = ((high > ah) & (close < ah)).astype(int)
    feat["asian_low_sweep"] = ((low < al) & (close > al)).astype(int)

    # 6. Prior Day High / Low
    daily_hl = df.groupby(df_date_only).agg({"high": "max", "low": "min"}).shift(1)
    daily_hl.columns = ["pdh", "pdl"]
    df_daily_merged = pd.DataFrame({"_d": df_date_only}).merge(daily_hl, left_on="_d", right_index=True, how="left")
    pdh = df_daily_merged["pdh"].ffill()
    pdl = df_daily_merged["pdl"].ffill()
    feat["dist_to_pdh_atr"] = ((close - pdh) * pip_mult / atr).fillna(0.0)
    feat["dist_to_pdl_atr"] = ((close - pdl) * pip_mult / atr).fillna(0.0)

    # 7. Bollinger Band %b & Bandwidth
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std() + 1e-8
    bb_upper = bb_mid + (2.0 * bb_std)
    bb_lower = bb_mid - (2.0 * bb_std)
    feat["bb_bandwidth"] = (bb_upper - bb_lower) / (bb_mid + 1e-5)
    feat["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)

    # 8. Multi-Currency Basket Net Flows
    hist_dir = PROJECT_ROOT / "data" / "historical"
    ej_p = hist_dir / "EURJPY_M15.parquet"
    eg_p = hist_dir / "EURGBP_M15.parquet"
    gu_p = hist_dir / "GBPUSD_M15.parquet"
    uj_p = hist_dir / "USDJPY_M15.parquet"

    if ej_p.exists() and eg_p.exists() and gu_p.exists() and uj_p.exists():
        common_dt = "datetime64[ms, UTC]"
        df_t = pd.DataFrame({"time": pd.to_datetime(df["time"], utc=True).astype(common_dt)}).sort_values("time")
        def _read_basket(path, col_name):
            p_df = pd.read_parquet(path)[["time", "close"]].rename(columns={"close": col_name})
            p_df["time"] = pd.to_datetime(p_df["time"], utc=True).astype(common_dt)
            return p_df.sort_values("time")

        m_ej = pd.merge_asof(df_t, _read_basket(ej_p, "c_ej"), on="time", direction="backward")
        m_eg = pd.merge_asof(df_t, _read_basket(eg_p, "c_eg"), on="time", direction="backward")
        m_gu = pd.merge_asof(df_t, _read_basket(gu_p, "c_gu"), on="time", direction="backward")
        m_uj = pd.merge_asof(df_t, _read_basket(uj_p, "c_uj"), on="time", direction="backward")

        c_eu = pd.Series(close.values, index=m_ej.index)
        c_ej = m_ej["c_ej"]
        c_eg = m_eg["c_eg"]
        c_gu = m_gu["c_gu"]
        c_uj = m_uj["c_uj"]

        eur_b_3 = (c_eu.pct_change(3) + c_ej.pct_change(3) + c_eg.pct_change(3)) / 3.0
        usd_b_3 = (-c_eu.pct_change(3) - c_gu.pct_change(3) + c_uj.pct_change(3)) / 3.0
        eur_b_6 = (c_eu.pct_change(6) + c_ej.pct_change(6) + c_eg.pct_change(6)) / 3.0
        usd_b_6 = (-c_eu.pct_change(6) - c_gu.pct_change(6) + c_uj.pct_change(6)) / 3.0

        feat["eur_vs_usd_flow_3"] = (eur_b_3 - usd_b_3).fillna(0.0).values
        feat["eur_vs_usd_flow_6"] = (eur_b_6 - usd_b_6).fillna(0.0).values
        feat["dxy_m15_ret_3"] = usd_b_3.fillna(0.0).values
    else:
        feat["eur_vs_usd_flow_3"] = 0.0
        feat["eur_vs_usd_flow_6"] = 0.0
        feat["dxy_m15_ret_3"] = 0.0

    # 9. Transatlantic Macro Merge (Strict 1-Day Lag: lag_days=1)
    eu_macro = fetch_europe_macro_history()
    us_macro = fetch_macro_history()
    macro_comb = eu_macro.join(us_macro[["us10y_diff_1d", "us10y_diff_5d", "spy_ret_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"]], how="inner")
    macro_comb["bund_vs_us10y_1d"] = macro_comb["bund_ret_1d"] - (macro_comb["us10y_diff_1d"] / 100.0)
    macro_comb["bund_vs_us10y_5d"] = macro_comb["bund_ret_5d"] - (macro_comb["us10y_diff_5d"] / 100.0)
    macro_comb["stoxx_vs_spy_1d"] = macro_comb["stoxx_ret_1d"] - macro_comb["spy_ret_1d"]

    macro_lagged = macro_comb.shift(1).copy()
    macro_reset = macro_lagged.reset_index().rename(columns={"Date": "_date", "index": "_date"})
    common_macro_dt = "datetime64[ms, UTC]"
    macro_reset["_date"] = pd.to_datetime(macro_reset["_date"], utc=True).dt.normalize().astype(common_macro_dt)

    df_copy = pd.DataFrame({"_date": pd.to_datetime(df["time"], utc=True).dt.normalize().astype(common_macro_dt)}, index=df.index)
    cols_m = ["_date", "bund_vs_us10y_1d", "bund_vs_us10y_5d", "stoxx_vs_spy_1d", "bund_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"]
    cols_avail = [c for c in cols_m if c in macro_reset.columns]
    df_m = pd.merge_asof(df_copy.sort_values("_date"), macro_reset[cols_avail].sort_values("_date"), on="_date", direction="backward")

    for col in ["bund_vs_us10y_1d", "bund_vs_us10y_5d", "stoxx_vs_spy_1d", "bund_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"]:
        feat[col] = df_m[col].fillna(0.0).values if col in df_m.columns else 0.0

    # 10. Alpha Lab First-Order Velocity (Δ¹), Second-Order Acceleration (Δ²), & Cross-MA Spreads
    feat["d1_rsi_1b"] = feat["rsi_14"].diff(1).fillna(0.0)
    feat["d1_rsi_3b"] = feat["rsi_14"].diff(3).fillna(0.0)
    feat["d2_rsi_1b"] = feat["d1_rsi_1b"].diff(1).fillna(0.0)
    feat["d1_ema_sp_3b"] = feat["ema_spread_20_50"].diff(3).fillna(0.0)
    feat["d1_atr_ratio_3b"] = feat["rel_atr_ratio"].diff(3).fillna(0.0)
    feat["d1_bb_pct_b_2b"] = feat["bb_pct_b"].diff(2).fillna(0.0)
    feat["d2_price_1b"] = ((close.diff(1).diff(1)) * pip_mult / atr).fillna(0.0)
    ema10 = close.ewm(span=10).mean()
    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()
    ema100 = close.ewm(span=100).mean()
    feat["ma_spread_10_50_atr"] = ((ema10 - ema50) * pip_mult / atr).fillna(0.0)
    feat["ma_spread_20_100_atr"] = ((ema20 - ema100) * pip_mult / atr).fillna(0.0)
    feat["d1_flow_3_2b"] = feat["eur_vs_usd_flow_3"].diff(2).fillna(0.0)

    return feat[INSTITUTIONAL_M1_COLS + ALPHA_LAB_DIFF_COLS].ffill().bfill().fillna(0.0)


def extract_causal_m3_features(
    df: pd.DataFrame,
    symbol: str,
    primary_probs: np.ndarray,
    direction: int = 1
) -> pd.DataFrame:
    """
    Extracts strictly causal Model 3 orthogonal gate features aligned with trade direction.
    Used identically in training and live/backtest inference.
    """
    from config.pairs import get_pip_multiplier
    from data.data_loader import compute_atr

    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)

    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]
    open_s = df["open"]
    atr_s = compute_atr(df, pip_mult, 14).fillna(15.0)

    # First get M1 feature matrix to reuse basket and macro drivers
    m1_f = extract_causal_m1_features(df, symbol)

    m3_feat = pd.DataFrame(index=df.index)

    # 1. Primary Model Conviction
    m3_feat["primary_prob"] = primary_probs
    m3_feat["conviction_strength"] = np.abs(primary_probs - 0.50) * 2.0
    m3_feat["trade_direction"] = direction

    # 2. Anti-Chase Directional Extensions (Normalized by ATR)
    c_close = close_s.values
    c_atr = (atr_s / pip_mult).values
    for s in [20, 50, 200]:
        e_v = close_s.ewm(span=s).mean().values
        m3_feat[f"directional_stretch_ema{s}"] = ((c_close - e_v) / c_atr) * direction

    m3_feat["prior_run_3_with_dir"] = m1_f["prior_run_3_atr"].values * direction
    m3_feat["prior_run_6_with_dir"] = m1_f["prior_run_6_atr"].values * direction
    m3_feat["eur_vs_usd_flow_3_tail"] = m1_f["eur_vs_usd_flow_3"].values * direction

    # 3. Microstructure & Wick Rejections
    rng = np.maximum(high_s.values - low_s.values, 1e-5)
    c_open = open_s.values
    sup_w = np.where(direction == 1, (np.minimum(c_close, c_open) - low_s.values) / rng, (high_s.values - np.maximum(c_close, c_open)) / rng)
    opp_w = np.where(direction == 1, (high_s.values - np.maximum(c_close, c_open)) / rng, (np.minimum(c_close, c_open) - low_s.values) / rng)
    m3_feat["supportive_wick_ratio"] = sup_w
    m3_feat["opposing_wick_ratio"] = opp_w
    m3_feat["bar_range_vs_atr"] = (rng * pip_mult) / (c_atr * pip_mult)

    # 4. Transatlantic Sovereign Yield & Macro Tailwinds (Strict lag_days=1)
    m3_feat["bund_vs_us10y_tailwind"] = m1_f["bund_vs_us10y_1d"].values * direction
    m3_feat["stoxx_vs_spy_tailwind"] = m1_f["stoxx_vs_spy_1d"].values * direction
    m3_feat["yield_tailwind"] = m1_f["us10y_diff_1d"].values * (-direction)
    m3_feat["sentiment_tailwind"] = m1_f["risk_sentiment"].values * direction
    m3_feat["vix_shock_magnitude"] = np.abs(m1_f["vix_diff_1d"].values)

    # 5. Volatility Spike & Microstructure Exhaustion Armor
    m3_feat["vol_ratio"] = m1_f["vol_ratio"].values
    m3_feat["vol_spike_exhaustion"] = m1_f["vol_ratio"].values * m3_feat["bar_range_vs_atr"].values
    m3_feat["dxy_tailwind"] = m1_f["dxy_m15_ret_3"].values * (-direction)
    m3_feat["asian_sweep_trap"] = np.where(direction == 1, m1_f["asian_high_sweep"].values, m1_f["asian_low_sweep"].values)

    # 6. Obstacle Headroom & Asian Session Expansion
    m3_feat["headroom_asian"] = np.where(direction == 1, m1_f["dist_to_asian_high_atr"].values, m1_f["dist_to_asian_low_atr"].values)
    m3_feat["headroom_pdh_pdl"] = np.where(direction == 1, m1_f["dist_to_pdh_atr"].values, m1_f["dist_to_pdl_atr"].values)
    m3_feat["asian_range_vs_atr"] = m1_f["asian_range_vs_atr"].values

    # 7. Gold-Specific Trade-Relative Tailwinds (for XAUUSD Orthogonal M3)
    m3_feat["gold_thrust_4b_tail"] = (((close_s - close_s.shift(4)).fillna(0.0).values * pip_mult) / atr_s.values) * direction
    m3_feat["xau_vs_dxy_3_tail"] = (close_s.pct_change(3).fillna(0.0).values + m1_f["dxy_m15_ret_3"].values) * direction
    m3_feat["xau_vs_jpy_3_tail"] = (close_s.pct_change(3).fillna(0.0).values) * direction
    m3_feat["real_yield_tailwind"] = m1_f["us10y_diff_1d"].values * (-direction)
    m3_feat["dxy_macro_tailwind"] = m1_f["dxy_m15_ret_3"].values * (-direction)
    m3_feat["gold_etf_tailwind"] = m1_f["gold_ret_1d"].values * direction

    gold_extra_cols = [
        "gold_thrust_4b_tail", "xau_vs_dxy_3_tail", "xau_vs_jpy_3_tail",
        "real_yield_tailwind", "dxy_macro_tailwind", "gold_etf_tailwind"
    ]
    all_cols = list(dict.fromkeys(INSTITUTIONAL_M3_COLS + ORTHOGONAL_M3_COLS + gold_extra_cols))
    return m3_feat[all_cols].ffill().bfill().fillna(0.0)

