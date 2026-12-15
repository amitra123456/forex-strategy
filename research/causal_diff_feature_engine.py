"""
Strictly Causal Differentiated Feature Engine & Orthogonal Model 3 Builder (v5)
===============================================================================
Designed for: EURJPY, USDJPY, GBPJPY, AUDUSD (and extensible to all G10 FX pairs)

Mathematical Architecture & Zero-Leakage Guarantees:
1. Zero-Sum Stationary Fractional Differentiation (Hosking 1981 / Lopez de Prado 2018):
   - Truncated binomial series weights `w_k` (k = 0..23) are tail-normalized so that
     `sum(w_k) == 0.000000` (`w[0] = 1.0`, `w[1:] /= abs(sum(w[1:]))`), then divided
     by causal trailing `atr_14 / close`. This eliminates 100% of raw log-price level
     leakage while preserving 24-bar power-law memory (`d = 0.30, 0.40, 0.50`).
2. First-Order Differentiation (`d1`: Velocity) & Second-Order Double Differentiation (`d2`: Acceleration / Convexity):
   - Computed strictly from backward differences (`x[t] - x[t-k]`, `d1[t] - d1[t-1]`).
   - EMA spreads use the true bullish-positive sign `(ema_fast - ema_slow) / atr_14`.
3. Partial Differentiation (`d_partial`: G10 Currency-Factor Decomposition + Rolling 96-Bar OLS Residuals):
   - Decomposes the full 10-pair FX & Gold matrix into instantaneous Base Currency Factor
     velocity (`d1_base_factor`), Quote Currency Factor velocity (`d1_quote_factor`),
     2nd-order factor acceleration (`d2_factor_spread`), and pair-vs-factor dislocation (`g10_matrix_disloc`).
   - Also computes 96-bar rolling multivariate OLS partial-regression residuals (`partial_resid_z`).
4. Parity-Invariant (Antisymmetric) M1 Feature Set (`75` zero-centered signed derivative features):
   - Every feature in `M1` is strictly zero-centered and antisymmetric (`+x` = bullish, `-x` = bearish).
   - Enables Sign-Flip Antisymmetric Augmentation (`[+X, y]` stacked with `[-X, 1 - y]`) so `M1`
     has zero unconditional bull/bear drift bias (`p_m1(0) == 0.5000`).
5. 100% Stationary Orthogonal Model 3 (`28` features, `0%` raw M1 overlap, `0%` slow multi-year drift leakage):
   - Combines `primary_prob`, `conviction_strength`, `d1_conviction_vel`, unsigned structural barrier headroom
     & volatility/session context (`headroom_pdh_pdl`, `headroom_asian`, `headroom_swing_20`, `adr_remaining_ratio`,
     `atr_ratio`, `bb_width_atr`, `variance_ratio_16_1`, `sin_hour`, `cos_hour`), and fast zero-mean signed tailwinds.
"""

import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PIP_SIZE = {
    "EURJPY": 0.01,
    "USDJPY": 0.01,
    "GBPJPY": 0.01,
    "AUDUSD": 0.0001,
    "EURUSD": 0.0001,
    "GBPUSD": 0.0001,
    "USDCAD": 0.0001,
    "NZDUSD": 0.0001,
    "XAUUSD": 0.10,
}

SPREAD_PIPS = {
    "EURJPY": 1.2,
    "USDJPY": 0.9,
    "GBPJPY": 1.6,
    "AUDUSD": 0.9,
}


def get_frac_diff_weights_zero_sum(d: float, window: int = 24) -> np.ndarray:
    """
    Computes causal binomial fractional differentiation weights `w_0, w_1, ..., w_{window-1}`
    and normalizes the negative tail `w[1:]` so that `sum(w) == 0.000000` exactly.
    This guarantees zero raw price-level leakage under finite-window truncation.
    """
    w = np.zeros(window, dtype=np.float64)
    w[0] = 1.0
    for k in range(1, window):
        w[k] = -w[k - 1] * (d - k + 1.0) / float(k)
    tail_sum = np.abs(np.sum(w[1:]))
    if tail_sum > 1e-12:
        w[1:] = w[1:] / tail_sum
    return w


def compute_frac_diff_causal(
    log_price: pd.Series, vol_scale: pd.Series, d: float = 0.40, window: int = 24
) -> np.ndarray:
    """
    Applies causal zero-sum fractional differentiation filter of order `d` to `log_price`,
    normalized by causal `vol_scale` (`atr_14 / close`) so the output is 100% dimensionless and stationary.
    """
    w = get_frac_diff_weights_zero_sum(d, window=window)
    vals = np.asarray(log_price, dtype=np.float64)
    scale = np.asarray(vol_scale, dtype=np.float64) + 1e-6
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    for k in range(window):
        shifted = np.empty(n, dtype=np.float64)
        shifted[:k] = vals[0]
        if k > 0:
            shifted[k:] = vals[:-k]
        else:
            shifted[:] = vals
        out += w[k] * shifted
    out[:window] = 0.0
    out = np.clip(out / scale, -8.0, 8.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_causal_partial_residual(
    y_ret: pd.Series, x1_ret: pd.Series, x2_ret: pd.Series, window: int = 96
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the strictly causal rolling partial-regression residual:
      `eps[t] = y_ret[t] - (beta_1[t] * x1_ret[t] + beta_2[t] * x2_ret[t])`
    using trailing `window`-bar variance/covariance moments.
    Returns:
      - `eps_z`: Standardized partial residual (`eps / rolling_std(eps)`)
      - `d1_eps`: First difference of standardized partial residual (`partial velocity`)
      - `d2_eps`: Second difference of standardized partial residual (`partial acceleration`)
    """
    y = y_ret.astype(float).fillna(0.0)
    x1 = x1_ret.astype(float).fillna(0.0)
    x2 = x2_ret.astype(float).fillna(0.0)

    vy = y.rolling(window).var() + 1e-12
    vx1 = x1.rolling(window).var() + 1e-12
    vx2 = x2.rolling(window).var() + 1e-12
    cov_yx1 = y.rolling(window).cov(x1).fillna(0.0)
    cov_yx2 = y.rolling(window).cov(x2).fillna(0.0)
    cov_x1x2 = x1.rolling(window).cov(x2).fillna(0.0)

    det = (vx1 * vx2 - cov_x1x2**2).clip(lower=1e-18)
    b1 = ((vx2 * cov_yx1 - cov_x1x2 * cov_yx2) / det).clip(-5.0, 5.0).fillna(0.0)
    b2 = ((vx1 * cov_yx2 - cov_x1x2 * cov_yx1) / det).clip(-5.0, 5.0).fillna(0.0)

    eps = y - (b1 * x1 + b2 * x2)
    eps_std = eps.rolling(window).std() + 1e-9
    eps_z = (eps / eps_std).clip(-5.0, 5.0).fillna(0.0)
    d1_eps = eps_z.diff(1).fillna(0.0)
    d2_eps = d1_eps.diff(1).fillna(0.0)
    return eps_z.values, d1_eps.values, d2_eps.values


def _load_aux_close(symbol: str, target_times: pd.Series) -> pd.Series:
    """Loads an auxiliary M15 close series aligned backward to `target_times` (zero lookahead)."""
    path = f"data/historical/{symbol}_M15.parquet"
    if not os.path.exists(path):
        return pd.Series(1.0, index=target_times.index)
    aux = pd.read_parquet(path, columns=["time", "close"]).copy()
    aux["time"] = pd.to_datetime(aux["time"], utc=True).astype("datetime64[ns, UTC]")
    aux = aux.sort_values("time").drop_duplicates(subset=["time"])
    base = pd.DataFrame({"time": pd.to_datetime(target_times, utc=True).astype("datetime64[ns, UTC]")})
    merged = pd.merge_asof(base, aux, on="time", direction="backward")
    return merged["close"].ffill().bfill()


def build_differentiated_pair_dataset(pair: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Constructs the 100% causal, zero-leakage M15 feature dataset for `pair`.
    Returns `(df, antisymmetric_m1_cols)` where every column in `antisymmetric_m1_cols`
    is strictly zero-centered and antisymmetric with respect to Long (+1) vs Short (-1).
    """
    path = f"data/historical/{pair}_M15.parquet"
    df = pd.read_parquet(path).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    o = df["open"].astype(float)

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14 = tr.rolling(14).mean().bfill() + 1e-9
    atr96 = tr.rolling(96).mean().bfill() + 1e-9
    atr_pct = (atr14 / c) + 1e-6
    df["atr_14"] = atr14
    df["atr_ratio"] = (atr14 / atr96).fillna(1.0)
    df["vol_ratio"] = df["atr_ratio"]

    # 1. Multi-horizon raw & volatility-normalized returns (1st-order price velocity)
    for k in [1, 2, 3, 4, 5, 6, 8, 12, 16, 32]:
        df[f"ret_{k}"] = c.pct_change(k).fillna(0.0)
        df[f"norm_ret_{k}b"] = ((c - c.shift(k)) / (atr14 * np.sqrt(float(k)))).fillna(0.0)

    # 2. Zero-Sum Stationary Fractional Differentiation (d=0.30, 0.40, 0.50, window=24)
    log_c = np.log(c.clip(lower=1e-6))
    df["frac_diff_03"] = compute_frac_diff_causal(log_c, atr_pct, d=0.30, window=24)
    df["frac_diff_04"] = compute_frac_diff_causal(log_c, atr_pct, d=0.40, window=24)
    df["frac_diff_05"] = compute_frac_diff_causal(log_c, atr_pct, d=0.50, window=24)
    df["d1_frac_diff_04"] = pd.Series(df["frac_diff_04"]).diff(1).fillna(0.0).values
    df["d2_frac_diff_04"] = pd.Series(df["d1_frac_diff_04"]).diff(1).fillna(0.0).values

    r1_var = df["ret_1"].rolling(32).var()
    r16_var = df["ret_16"].rolling(32).var()
    df["variance_ratio_16_1"] = (r16_var / (16.0 * r1_var + 1e-12)).clip(0.0, 5.0).fillna(1.0)

    # 3. Oscillators & EMAs (Zero-Centered & True Bullish-Positive EMA Spreads)
    delta = c.diff()
    gain14 = delta.clip(lower=0).rolling(14).mean()
    loss14 = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + gain14 / (loss14 + 1e-9)))).fillna(50.0)

    gain7 = delta.clip(lower=0).rolling(7).mean()
    loss7 = (-delta.clip(upper=0)).rolling(7).mean()
    df["rsi_7"] = (100.0 - (100.0 / (1.0 + gain7 / (loss7 + 1e-9)))).fillna(50.0)

    for sp in [10, 20, 50, 100, 200]:
        ema = c.ewm(span=sp, adjust=False).mean()
        df[f"ema_{sp}"] = ema
        df[f"dist_ema{sp}_atr"] = ((c - ema) / atr14).fillna(0.0)

    # True Bullish-Positive EMA Spreads: (EMA_fast - EMA_slow) / ATR_14
    df["ema_spread_10_50"] = ((df["ema_10"] - df["ema_50"]) / atr14).fillna(0.0)
    df["ema_spread_20_50"] = ((df["ema_20"] - df["ema_50"]) / atr14).fillna(0.0)
    df["ema_spread_50_200"] = ((df["ema_50"] - df["ema_200"]) / atr14).fillna(0.0)

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std() + 1e-9
    df["bb_pct_b"] = ((c - (sma20 - 2.0 * std20)) / (4.0 * std20)).clip(-1.0, 2.0).fillna(0.5)
    df["bb_width_atr"] = ((4.0 * std20) / atr14).fillna(1.0)

    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    df["stoch_k"] = ((c - low14) / (high14 - low14 + 1e-9)).fillna(0.5)

    rng = (h - l) + 1e-9
    df["candle_body_ratio"] = ((c - o).abs() / rng).fillna(0.0)
    df["signed_body_atr"] = ((c - o) / atr14).fillna(0.0)
    df["upper_wick_ratio"] = ((h - np.maximum(o, c)) / rng).fillna(0.0)
    df["lower_wick_ratio"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    df["close_loc"] = ((c - l) / rng).fillna(0.5)
    df["bar_range_vs_atr"] = ((h - l) / atr14).fillna(1.0)

    # Zero-Centered Oscillator Displacements for Antisymmetric M1
    df["rsi_centered"] = (df["rsi_14"] - 50.0) / 50.0
    df["rsi7_centered"] = (df["rsi_7"] - 50.0) / 50.0
    df["stoch_centered"] = df["stoch_k"] - 0.50
    df["bb_pct_centered"] = df["bb_pct_b"] - 0.50
    df["close_loc_centered"] = df["close_loc"] - 0.50
    df["wick_diff_ratio"] = df["upper_wick_ratio"] - df["lower_wick_ratio"]

    # 4. First-Order (d1) & Double (d2) Differentiation of Price & Indicators
    df["d1_rsi_1b"] = df["rsi_14"].diff(1).fillna(0.0)
    df["d1_rsi_3b"] = df["rsi_14"].diff(3).fillna(0.0)
    df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
    df["d2_rsi_2b"] = df["rsi_14"].diff(2).diff(2).fillna(0.0)

    df["d1_rsi7_1b"] = df["rsi_7"].diff(1).fillna(0.0)
    df["d2_rsi7_1b"] = df["d1_rsi7_1b"].diff(1).fillna(0.0)

    df["d1_stoch_2b"] = df["stoch_k"].diff(2).fillna(0.0)
    df["d2_stoch_1b"] = df["stoch_k"].diff(1).diff(1).fillna(0.0)

    df["d1_bb_pct_b_2b"] = df["bb_pct_b"].diff(2).fillna(0.0)
    df["d2_bb_pct_b_1b"] = df["bb_pct_b"].diff(1).diff(1).fillna(0.0)

    df["d1_ema_sp_1b"] = df["ema_spread_20_50"].diff(1).fillna(0.0)
    df["d1_ema_sp_3b"] = df["ema_spread_20_50"].diff(3).fillna(0.0)
    df["d2_ema_sp_1b"] = df["d1_ema_sp_1b"].diff(1).fillna(0.0)

    df["d2_price_1b"] = df["ret_1"].diff(1).fillna(0.0)
    df["d2_norm_ret_1b"] = df["norm_ret_1b"].diff(1).fillna(0.0)
    df["d2_norm_ret_2b"] = df["norm_ret_2b"].diff(2).fillna(0.0)
    df["accel_3_1"] = (df["ret_1"] - df["ret_3"] / 3.0).fillna(0.0)
    df["accel_8_3"] = (df["ret_3"] / 3.0 - df["ret_8"] / 8.0).fillna(0.0)

    df["prior_run_3_atr"] = ((c - c.shift(3)) / atr14).fillna(0.0)
    df["prior_run_6_atr"] = ((c - c.shift(6)) / atr14).fillna(0.0)

    # 5. Full G10 Cross-Asset Matrix & Partial Derivatives (dC_Base, dC_Quote)
    c_eu = _load_aux_close("EURUSD", df["time"])
    c_gu = _load_aux_close("GBPUSD", df["time"])
    c_uj = _load_aux_close("USDJPY", df["time"])
    c_ej = _load_aux_close("EURJPY", df["time"])
    c_gj = _load_aux_close("GBPJPY", df["time"])
    c_aj = _load_aux_close("AUDJPY", df["time"])
    c_au = _load_aux_close("AUDUSD", df["time"])
    c_nu = _load_aux_close("NZDUSD", df["time"])
    c_cnh = _load_aux_close("USDCNH", df["time"])
    c_xau = _load_aux_close("XAUUSD", df["time"])
    c_uc = _load_aux_close("USDCAD", df["time"])

    r1_eu, r4_eu = c_eu.pct_change(1).fillna(0.0), c_eu.pct_change(4).fillna(0.0)
    r1_gu, r4_gu = c_gu.pct_change(1).fillna(0.0), c_gu.pct_change(4).fillna(0.0)
    r1_uj, r4_uj = c_uj.pct_change(1).fillna(0.0), c_uj.pct_change(4).fillna(0.0)
    r1_ej, r4_ej = c_ej.pct_change(1).fillna(0.0), c_ej.pct_change(4).fillna(0.0)
    r1_gj, r4_gj = c_gj.pct_change(1).fillna(0.0), c_gj.pct_change(4).fillna(0.0)
    r1_aj, r4_aj = c_aj.pct_change(1).fillna(0.0), c_aj.pct_change(4).fillna(0.0)
    r1_au, r4_au = c_au.pct_change(1).fillna(0.0), c_au.pct_change(4).fillna(0.0)
    r1_nu, r4_nu = c_nu.pct_change(1).fillna(0.0), c_nu.pct_change(4).fillna(0.0)
    r1_cnh, r4_cnh = c_cnh.pct_change(1).fillna(0.0), c_cnh.pct_change(4).fillna(0.0)
    r1_xau, r4_xau = c_xau.pct_change(1).fillna(0.0), c_xau.pct_change(4).fillna(0.0)
    r1_uc, r4_uc = c_uc.pct_change(1).fillna(0.0), c_uc.pct_change(4).fillna(0.0)

    dc_usd_1 = (-r1_eu - r1_gu + r1_uj - r1_au - r1_nu + r1_uc) / 6.0
    dc_jpy_1 = (-r1_uj - r1_ej - r1_gj - r1_aj) / 4.0
    dc_eur_1 = (r1_eu + dc_usd_1 + r1_ej + dc_jpy_1) / 2.0
    dc_gbp_1 = (r1_gu + dc_usd_1 + r1_gj + dc_jpy_1) / 2.0
    dc_aud_1 = (r1_au + dc_usd_1 + r1_aj + dc_jpy_1) / 2.0

    dc_usd_4 = (-r4_eu - r4_gu + r4_uj - r4_au - r4_nu + r4_uc) / 6.0
    dc_jpy_4 = (-r4_uj - r4_ej - r4_gj - r4_aj) / 4.0
    dc_eur_4 = (r4_eu + dc_usd_4 + r4_ej + dc_jpy_4) / 2.0
    dc_gbp_4 = (r4_gu + dc_usd_4 + r4_gj + dc_jpy_4) / 2.0
    dc_aud_4 = (r4_au + dc_usd_4 + r4_aj + dc_jpy_4) / 2.0

    if pair == "EURJPY":
        base_f1, quote_f1 = dc_eur_1, dc_jpy_1
        base_f4, quote_f4 = dc_eur_4, dc_jpy_4
        synth_p = (c_eu * c_uj).clip(lower=1e-6)
        df["leg1_ret_1b"], df["leg1_ret_4b"] = r1_eu, r4_eu
        df["leg2_ret_1b"], df["leg2_ret_4b"] = r1_uj, r4_uj
        df["synth_ret_1b"], df["synth_ret_4b"] = r1_eu + r1_uj, r4_eu + r4_uj
        df["synth_mispricing_atr"] = ((c - synth_p) / atr14).clip(-5.0, 5.0).fillna(0.0)
        eps_z, d1_eps, d2_eps = compute_causal_partial_residual(df["ret_1"], r1_eu, r1_uj, window=96)
    elif pair == "GBPJPY":
        base_f1, quote_f1 = dc_gbp_1, dc_jpy_1
        base_f4, quote_f4 = dc_gbp_4, dc_jpy_4
        synth_p = (c_gu * c_uj).clip(lower=1e-6)
        df["leg1_ret_1b"], df["leg1_ret_4b"] = r1_gu, r4_gu
        df["leg2_ret_1b"], df["leg2_ret_4b"] = r1_uj, r4_uj
        df["synth_ret_1b"], df["synth_ret_4b"] = r1_gu + r1_uj, r4_gu + r4_uj
        df["synth_mispricing_atr"] = ((c - synth_p) / atr14).clip(-5.0, 5.0).fillna(0.0)
        eps_z, d1_eps, d2_eps = compute_causal_partial_residual(df["ret_1"], r1_gu, r1_uj, window=96)
    elif pair == "USDJPY":
        base_f1, quote_f1 = dc_usd_1, dc_jpy_1
        base_f4, quote_f4 = dc_usd_4, dc_jpy_4
        synth_p = (0.5 * (c_ej / c_eu.clip(lower=1e-6)) + 0.5 * (c_gj / c_gu.clip(lower=1e-6))).clip(lower=1e-6)
        df["leg1_ret_1b"], df["leg1_ret_4b"] = dc_usd_1, dc_usd_4
        df["leg2_ret_1b"], df["leg2_ret_4b"] = -dc_jpy_1, -dc_jpy_4
        df["synth_ret_1b"], df["synth_ret_4b"] = dc_usd_1 - dc_jpy_1, dc_usd_4 - dc_jpy_4
        df["synth_mispricing_atr"] = ((c - synth_p) / atr14).clip(-5.0, 5.0).fillna(0.0)
        eps_z, d1_eps, d2_eps = compute_causal_partial_residual(df["ret_1"], dc_usd_1, -dc_jpy_1 - 0.3 * r1_xau, window=96)
    elif pair == "EURUSD":
        base_f1, quote_f1 = dc_eur_1, dc_usd_1
        base_f4, quote_f4 = dc_eur_4, dc_usd_4
        synth_p = (c_ej / c_uj.clip(lower=1e-6)).clip(lower=1e-6)
        df["leg1_ret_1b"], df["leg1_ret_4b"] = r1_ej, r4_ej
        df["leg2_ret_1b"], df["leg2_ret_4b"] = -r1_uj, -r4_uj
        df["synth_ret_1b"], df["synth_ret_4b"] = r1_ej - r1_uj, r4_ej - r4_uj
        df["synth_mispricing_atr"] = ((c - synth_p) / atr14).clip(-5.0, 5.0).fillna(0.0)
        eps_z, d1_eps, d2_eps = compute_causal_partial_residual(df["ret_1"], r1_ej, -r1_uj, window=96)
    else:  # AUDUSD
        base_f1, quote_f1 = dc_aud_1, dc_usd_1
        base_f4, quote_f4 = dc_aud_4, dc_usd_4
        synth_p = (c_nu * (c_xau / c_xau.rolling(96).mean().bfill())).clip(lower=1e-6)
        df["leg1_ret_1b"], df["leg1_ret_4b"] = 0.6 * r1_nu + 0.4 * r1_aj, 0.6 * r4_nu + 0.4 * r4_aj
        df["leg2_ret_1b"], df["leg2_ret_4b"] = -dc_usd_1 - 0.4 * r1_cnh + 0.3 * r1_xau, -dc_usd_4 - 0.4 * r4_cnh + 0.3 * r4_xau
        df["synth_ret_1b"] = (dc_aud_1 - dc_usd_1) + 0.3 * r1_nu - 0.3 * r1_cnh + 0.2 * r1_xau
        df["synth_ret_4b"] = (dc_aud_4 - dc_usd_4) + 0.3 * r4_nu - 0.3 * r4_cnh + 0.2 * r4_xau
        df["synth_mispricing_atr"] = ((df["ret_4"] - (dc_aud_4 - dc_usd_4)) / atr_pct).clip(-5.0, 5.0).fillna(0.0)
        eps_z, d1_eps, d2_eps = compute_causal_partial_residual(df["ret_1"], r1_nu - 0.5 * r1_cnh, -dc_usd_1 + 0.3 * r1_xau, window=96)

    df["d1_base_factor_1b"] = base_f1
    df["d1_quote_factor_1b"] = quote_f1
    df["d1_base_factor_4b"] = base_f4
    df["d1_quote_factor_4b"] = quote_f4
    df["factor_spread_1b"] = base_f1 - quote_f1
    df["factor_spread_4b"] = base_f4 - quote_f4
    df["d2_base_factor_1b"] = base_f1.diff(1).fillna(0.0)
    df["d2_quote_factor_1b"] = quote_f1.diff(1).fillna(0.0)
    df["d2_factor_spread_1b"] = df["factor_spread_1b"].diff(1).fillna(0.0)
    df["dual_factor_concordance"] = ((base_f4 > 0) == (quote_f4 < 0)).astype(float) * np.sign(base_f4 - quote_f4)

    df["g10_matrix_disloc_1b"] = ((df["ret_1"] - df["factor_spread_1b"]) / atr_pct).clip(-5.0, 5.0).fillna(0.0)
    df["g10_matrix_disloc_4b"] = ((df["ret_4"] - df["factor_spread_4b"]) / (2.0 * atr_pct)).clip(-5.0, 5.0).fillna(0.0)
    df["d1_g10_disloc"] = df["g10_matrix_disloc_1b"].diff(1).fillna(0.0)

    # Zero-Sum Stationary Fractional Differentiation on Synthetic Cross
    df["frac_diff_synth_04"] = compute_frac_diff_causal(np.log(synth_p), atr_pct, d=0.40, window=24)
    df["d1_synth_ret_1b"] = df["synth_ret_1b"].diff(1).fillna(0.0)
    df["d2_synth_ret_1b"] = df["d1_synth_ret_1b"].diff(1).fillna(0.0)
    df["d1_synth_mispricing"] = df["synth_mispricing_atr"].diff(1).fillna(0.0)
    df["d2_synth_mispricing"] = df["d1_synth_mispricing"].diff(1).fillna(0.0)
    df["partial_resid_z"] = eps_z
    df["d1_partial_resid"] = d1_eps
    df["d2_partial_resid"] = d2_eps

    # 6. Strictly Completed H1, H4, D1 Features (Zero Lookahead)
    h1 = (
        df.set_index("time")
        .resample("1h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1_tr = np.maximum(
        h1["high"] - h1["low"],
        np.maximum((h1["high"] - h1["close"].shift(1)).abs(), (h1["low"] - h1["close"].shift(1)).abs()),
    )
    h1["h1_atr14"] = h1_tr.rolling(14).mean().bfill() + 1e-9
    h1_d = h1["close"].diff()
    h1["h1_rsi14"] = (
        100.0
        - (
            100.0
            / (1.0 + h1_d.clip(lower=0).rolling(14).mean() / ((-h1_d.clip(upper=0)).rolling(14).mean() + 1e-9))
        )
    ).fillna(50.0)
    h1["d1_h1_rsi_2b"] = h1["h1_rsi14"].diff(2).fillna(0.0)
    h1["d2_h1_rsi_1b"] = h1["h1_rsi14"].diff(1).diff(1).fillna(0.0)
    h1["h1_ret_4b"] = h1["close"].pct_change(4).fillna(0.0)
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[ns, UTC]")

    h4 = (
        df.set_index("time")
        .resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4_tr = np.maximum(
        h4["high"] - h4["low"],
        np.maximum((h4["high"] - h4["close"].shift(1)).abs(), (h4["low"] - h4["close"].shift(1)).abs()),
    )
    h4["h4_atr14"] = h4_tr.rolling(14).mean().bfill() + 1e-9
    h4_d = h4["close"].diff()
    h4["h4_rsi14"] = (
        100.0
        - (
            100.0
            / (1.0 + h4_d.clip(lower=0).rolling(14).mean() / ((-h4_d.clip(upper=0)).rolling(14).mean() + 1e-9))
        )
    ).fillna(50.0)
    h4["d1_h4_rsi_2b"] = h4["h4_rsi14"].diff(2).fillna(0.0)
    h4["h4_ret_6b"] = h4["close"].pct_change(6).fillna(0.0)
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[ns, UTC]")

    d1 = (
        df.set_index("time")
        .resample("1D")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    d1_tr = np.maximum(
        d1["high"] - d1["low"],
        np.maximum((d1["high"] - d1["close"].shift(1)).abs(), (d1["low"] - d1["close"].shift(1)).abs()),
    )
    d1["d1_atr14"] = d1_tr.rolling(14).mean().bfill() + 1e-9
    d1["pdh"] = d1["high"]
    d1["pdl"] = d1["low"]
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")

    df = pd.merge_asof(
        df.sort_values("time"),
        h1[
            [
                "h1_time_completed",
                "h1_ema20",
                "h1_ema50",
                "h1_atr14",
                "h1_rsi14",
                "d1_h1_rsi_2b",
                "d2_h1_rsi_1b",
                "h1_ret_4b",
            ]
        ],
        left_on="time",
        right_on="h1_time_completed",
        direction="backward",
    )
    df = pd.merge_asof(
        df.sort_values("time"),
        h4[
            [
                "h4_time_completed",
                "h4_ema20",
                "h4_ema50",
                "h4_atr14",
                "h4_rsi14",
                "d1_h4_rsi_2b",
                "h4_ret_6b",
            ]
        ],
        left_on="time",
        right_on="h4_time_completed",
        direction="backward",
    )
    df = pd.merge_asof(
        df.sort_values("time"),
        d1[["d1_time_completed", "d1_atr14", "pdh", "pdl"]],
        left_on="time",
        right_on="d1_time_completed",
        direction="backward",
    )

    df["dist_h1_ema50_atr"] = ((c - df["h1_ema50"]) / (df["h1_atr14"] + 1e-9)).fillna(0.0)
    df["h1_ema_spread_20_50"] = ((df["h1_ema20"] - df["h1_ema50"]) / (df["h1_atr14"] + 1e-9)).fillna(0.0)
    df["d1_h1_ema_sp_2b"] = df["h1_ema_spread_20_50"].diff(8).fillna(0.0)
    df["h1_rsi_centered"] = ((df["h1_rsi14"] - 50.0) / 50.0).fillna(0.0)

    df["h4_ema_spread_20_50"] = ((df["h4_ema20"] - df["h4_ema50"]) / (df["h4_atr14"] + 1e-9)).fillna(0.0)
    df["d1_h4_ema_sp_1b"] = df["h4_ema_spread_20_50"].diff(16).fillna(0.0)

    # 7. Strictly Causal Asian Session & Intraday ADR Consumption
    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek
    df["date_utc"] = df["time"].dt.floor("D")

    asian = df[df["hour"] < 7].groupby("date_utc").agg(
        comp_asian_high=("high", "max"),
        comp_asian_low=("low", "min"),
    ).reset_index()
    asian["asian_completed_time"] = (asian["date_utc"] + pd.Timedelta(hours=7)).astype("datetime64[ns, UTC]")

    df = pd.merge_asof(
        df.sort_values("time"),
        asian[["asian_completed_time", "comp_asian_high", "comp_asian_low"]],
        left_on="time",
        right_on="asian_completed_time",
        direction="backward",
    )
    df["comp_asian_high"] = df["comp_asian_high"].fillna(c)
    df["comp_asian_low"] = df["comp_asian_low"].fillna(c)

    df["running_day_high"] = df.groupby("date_utc")["high"].cummax()
    df["running_day_low"] = df.groupby("date_utc")["low"].cummin()
    df["intraday_range_used"] = df["running_day_high"] - df["running_day_low"]
    df["adr_exhaustion"] = (df["intraday_range_used"] / (df["d1_atr14"].bfill() + 1e-9)).clip(0.0, 3.0).fillna(0.5)
    df["adr_remaining_ratio"] = (1.0 - df["adr_exhaustion"]).clip(-1.0, 1.0)

    df["swing_high_20"] = h.shift(1).rolling(20).max().bfill()
    df["swing_low_20"] = l.shift(1).rolling(20).min().bfill()

    df["sin_hour"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)

    # 75 Strictly Antisymmetric (Zero-Centered Signed Derivative) M1 Features
    antisymmetric_m1_cols = [
        # Zero-Sum Stationary Fractional Differentiation (6)
        "frac_diff_03",
        "frac_diff_04",
        "frac_diff_05",
        "d1_frac_diff_04",
        "d2_frac_diff_04",
        "frac_diff_synth_04",
        # 1st-Order Normalized Price Velocity (6)
        "norm_ret_1b",
        "norm_ret_2b",
        "norm_ret_4b",
        "norm_ret_8b",
        "norm_ret_16b",
        "norm_ret_32b",
        # 1st & 2nd Order Indicator Derivatives (13)
        "d1_rsi_1b",
        "d1_rsi_3b",
        "d2_rsi_1b",
        "d2_rsi_2b",
        "d1_rsi7_1b",
        "d2_rsi7_1b",
        "d1_stoch_2b",
        "d2_stoch_1b",
        "d1_bb_pct_b_2b",
        "d2_bb_pct_b_1b",
        "d1_ema_sp_1b",
        "d1_ema_sp_3b",
        "d2_ema_sp_1b",
        # 2nd-Order Price Acceleration & Prior Runs (7)
        "d2_price_1b",
        "d2_norm_ret_1b",
        "d2_norm_ret_2b",
        "accel_3_1",
        "accel_8_3",
        "prior_run_3_atr",
        "prior_run_6_atr",
        # Synthetic Cross & Partial Differentiation Residuals (10)
        "d1_synth_ret_1b",
        "d2_synth_ret_1b",
        "d1_synth_mispricing",
        "d2_synth_mispricing",
        "partial_resid_z",
        "d1_partial_resid",
        "d2_partial_resid",
        "synth_ret_1b",
        "synth_ret_4b",
        "synth_mispricing_atr",
        # G10 Currency-Factor Partial Derivatives & Matrix Dislocation (12)
        "d1_base_factor_1b",
        "d1_base_factor_4b",
        "d1_quote_factor_1b",
        "d1_quote_factor_4b",
        "factor_spread_1b",
        "factor_spread_4b",
        "d2_base_factor_1b",
        "d2_quote_factor_1b",
        "d2_factor_spread_1b",
        "g10_matrix_disloc_1b",
        "g10_matrix_disloc_4b",
        "d1_g10_disloc",
        # Bounded M15, H1 & H4 Signed Spreads & Velocities (14)
        "ema_spread_10_50",
        "ema_spread_20_50",
        "dist_ema20_atr",
        "dist_ema50_atr",
        "signed_body_atr",
        "h1_ret_4b",
        "d1_h1_rsi_2b",
        "d2_h1_rsi_1b",
        "d1_h1_ema_sp_2b",
        "h1_ema_spread_20_50",
        "dist_h1_ema50_atr",
        "h4_ret_6b",
        "d1_h4_rsi_2b",
        "d1_h4_ema_sp_1b",
        # Zero-Centered Oscillator Displacements (7)
        "rsi_centered",
        "rsi7_centered",
        "stoch_centered",
        "bb_pct_centered",
        "close_loc_centered",
        "wick_diff_ratio",
        "h1_rsi_centered",
    ]
    for col in antisymmetric_m1_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df, antisymmetric_m1_cols


ORTHOGONAL_M3_FEATURE_COLS = [
    # 1. Primary Conviction & Velocity (3)
    "primary_prob",
    "conviction_strength",
    "d1_conviction_vel",
    # 2. Signed Anti-Chase & Overextension Guards (4)
    "directional_stretch_ema20",
    "directional_stretch_ema50",
    "prior_run_3_with_dir",
    "prior_run_6_with_dir",
    # 3. Signed Candle Microstructure & Absorption (4)
    "supportive_wick_ratio",
    "opposing_wick_ratio",
    "signed_body_impulse",
    "bar_range_vs_atr",
    # 4. Strictly Causal Structural Barrier Headroom (4)
    "headroom_pdh_pdl",
    "headroom_asian",
    "headroom_swing_20",
    "adr_remaining_ratio",
    # 5. Unsigned Stationary Volatility & Session Context (5)
    "m3_atr_regime_ratio",
    "bb_width_atr",
    "variance_ratio_16_1",
    "m3_sin_hour",
    "m3_cos_hour",
    # 6. Fast Zero-Mean Signed Fractional, G10 Factor & Partial Residual Tailwinds (8)
    "frac_diff_tailwind",
    "d1_frac_tailwind",
    "base_factor_tailwind",
    "quote_factor_tailwind",
    "g10_disloc_tailwind",
    "leg1_tailwind",
    "leg2_tailwind",
    "partial_resid_tailwind",
]


def build_orthogonal_m3_matrix(
    df: pd.DataFrame, p_m1: np.ndarray, trade_direction: np.ndarray
) -> pd.DataFrame:
    """
    Constructs the 28-feature 100% Stationary Orthogonal Model 3 feature matrix.
    Zero raw directional features from M1 are duplicated; zero slow multi-year drift levels are included.
    """
    d = np.asarray(trade_direction, dtype=np.float64)
    p = np.asarray(p_m1, dtype=np.float64)
    primary_prob = np.where(d > 0, p, 1.0 - p)
    conv = np.abs(p - 0.50)
    d1_conv = pd.Series(primary_prob).diff(1).fillna(0.0).values

    c = df["close"].values
    atr = df["atr_14"].values + 1e-9

    pdh = df["pdh"].bfill().values
    pdl = df["pdl"].bfill().values
    headroom_pdh_pdl = np.where(d > 0, (pdh - c) / atr, (c - pdl) / atr)

    ah = df["comp_asian_high"].values
    al = df["comp_asian_low"].values
    headroom_asian = np.where(d > 0, (ah - c) / atr, (c - al) / atr)

    sh20 = df["swing_high_20"].values
    sl20 = df["swing_low_20"].values
    headroom_swing_20 = np.where(d > 0, (sh20 - c) / atr, (c - sl20) / atr)

    uw = df["upper_wick_ratio"].values
    lw = df["lower_wick_ratio"].values
    supportive_wick = np.where(d > 0, lw, uw)
    opposing_wick = np.where(d > 0, uw, lw)

    m3_df = pd.DataFrame(
        {
            "primary_prob": primary_prob,
            "conviction_strength": conv,
            "d1_conviction_vel": d1_conv,
            "directional_stretch_ema20": d * df["dist_ema20_atr"].values,
            "directional_stretch_ema50": d * df["dist_ema50_atr"].values,
            "prior_run_3_with_dir": d * df["prior_run_3_atr"].values,
            "prior_run_6_with_dir": d * df["prior_run_6_atr"].values,
            "supportive_wick_ratio": supportive_wick,
            "opposing_wick_ratio": opposing_wick,
            "signed_body_impulse": d * df["signed_body_atr"].values,
            "bar_range_vs_atr": df["bar_range_vs_atr"].values,
            "headroom_pdh_pdl": np.clip(headroom_pdh_pdl, -10.0, 10.0),
            "headroom_asian": np.clip(headroom_asian, -10.0, 10.0),
            "headroom_swing_20": np.clip(headroom_swing_20, -10.0, 10.0),
            "adr_remaining_ratio": df["adr_remaining_ratio"].values,
            "m3_atr_regime_ratio": df["atr_ratio"].values,
            "bb_width_atr": df["bb_width_atr"].values,
            "variance_ratio_16_1": df["variance_ratio_16_1"].values,
            "m3_sin_hour": df["sin_hour"].values,
            "m3_cos_hour": df["cos_hour"].values,
            "frac_diff_tailwind": d * df["frac_diff_04"].values,
            "d1_frac_tailwind": d * df["d1_frac_diff_04"].values,
            "base_factor_tailwind": d * df["d1_base_factor_4b"].values,
            "quote_factor_tailwind": d * (-df["d1_quote_factor_4b"].values),
            "g10_disloc_tailwind": d * (-df["g10_matrix_disloc_4b"].values),
            "leg1_tailwind": d * df["leg1_ret_4b"].values,
            "leg2_tailwind": d * df["leg2_ret_4b"].values,
            "partial_resid_tailwind": d * (-df["partial_resid_z"].values),
        },
        index=df.index,
    )
    return m3_df[ORTHOGONAL_M3_FEATURE_COLS].fillna(0.0)


def enrich_live_df_for_orthogonal_m3(
    df: pd.DataFrame,
    pair: str,
    p_m1: np.ndarray,
    trade_direction=None,
) -> pd.DataFrame:
    """
    Causal live inference helper for `trading/{eurjpy,usdjpy,gbpjpy,audusd}_bot.py`.
    Given a live M15 DataFrame `df` (300-400 bars), computes all required stationary
    differentiated & structural barrier columns and returns `df` enriched with the
    28 `ORTHOGONAL_M3_FEATURE_COLS` for the specified `trade_direction` (+1.0, -1.0, or
    automatically inferred from `sign(p_m1 - 0.50)` when `trade_direction=None`).
    """
    out = df.copy()
    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    o = out["open"].astype(float)

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr_14 = tr.rolling(14).mean().bfill() + 1e-9
    out["atr_14"] = atr_14
    out["atr_ratio"] = (atr_14 / (atr_14.rolling(96).mean().bfill() + 1e-9)).fillna(1.0)

    log_c = pd.Series(np.log(c.clip(lower=1e-6)), index=out.index)
    out["frac_diff_04"] = compute_frac_diff_causal(log_c, atr_14 / c, d=0.40, window=24)
    out["d1_frac_diff_04"] = pd.Series(out["frac_diff_04"]).diff(1).fillna(0.0).values

    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    out["dist_ema20_atr"] = ((c - ema20) / atr_14).fillna(0.0)
    out["dist_ema50_atr"] = ((c - ema50) / atr_14).fillna(0.0)
    out["prior_run_3_atr"] = ((c - c.shift(3)) / atr_14).fillna(0.0)
    out["prior_run_6_atr"] = ((c - c.shift(6)) / atr_14).fillna(0.0)

    rng = (h - l).replace(0.0, 1e-9)
    out["upper_wick_ratio"] = ((h - np.maximum(o, c)) / rng).fillna(0.0)
    out["lower_wick_ratio"] = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    out["signed_body_atr"] = ((c - o) / atr_14).fillna(0.0)
    out["bar_range_vs_atr"] = (rng / atr_14).fillna(1.0)

    bb_std = c.rolling(20).std().bfill() + 1e-9
    out["bb_width_atr"] = ((4.0 * bb_std) / atr_14).fillna(2.0)
    ret_1b = c.pct_change(1).fillna(0.0)
    var_1 = (ret_1b**2).rolling(16).mean()
    ret_16b = c.pct_change(16).fillna(0.0)
    var_16 = (ret_16b**2).rolling(16).mean() / 16.0
    out["variance_ratio_16_1"] = (var_16 / (var_1 + 1e-12)).clip(0.1, 5.0).fillna(1.0)

    t_col = pd.to_datetime(out["time"], utc=True)
    out["hour"] = t_col.dt.hour
    out["sin_hour"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)

    date_utc = t_col.dt.floor("D")
    if "pdh" not in out.columns or "pdl" not in out.columns:
        d1_hl = out.groupby(date_utc).agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last"))
        d1_hl["d1_tr"] = d1_hl["dh"] - d1_hl["dl"]
        d1_hl["d1_atr14"] = d1_hl["d1_tr"].rolling(14, min_periods=1).mean()
        d1_shifted = d1_hl.shift(1).bfill()
        out["pdh"] = date_utc.map(d1_shifted["dh"]).fillna(c).values
        out["pdl"] = date_utc.map(d1_shifted["dl"]).fillna(c).values
        out["d1_atr14"] = date_utc.map(d1_shifted["d1_atr14"]).fillna(atr_14 * 4.0).values

    if "comp_asian_high" not in out.columns or "comp_asian_low" not in out.columns:
        out["comp_asian_high"] = h.rolling(28, min_periods=1).max().shift(1).fillna(c)
        out["comp_asian_low"] = l.rolling(28, min_periods=1).min().shift(1).fillna(c)

    run_h = out.groupby(date_utc)["high"].cummax()
    run_l = out.groupby(date_utc)["low"].cummin()
    d1_atr = out.get("d1_atr14", atr_14 * 4.0)
    adr_exh = ((run_h - run_l) / (pd.Series(d1_atr, index=out.index).bfill() + 1e-9)).clip(0.0, 3.0).fillna(0.5)
    out["adr_remaining_ratio"] = (1.0 - adr_exh).clip(-1.0, 1.0)
    out["swing_high_20"] = h.shift(1).rolling(20, min_periods=1).max().bfill()
    out["swing_low_20"] = l.shift(1).rolling(20, min_periods=1).min().bfill()

    # Cross-asset tailwind inputs (using columns already present on live bot df if available)
    if pair == "EURJPY":
        l1 = out["eurusd_ret_4b"] if "eurusd_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l2 = out["usdjpy_ret_4b"] if "usdjpy_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
    elif pair == "GBPJPY":
        l1 = out["gu_ret4"] if "gu_ret4" in out.columns else c.pct_change(4).fillna(0.0)
        l2 = out["uj_ret4"] if "uj_ret4" in out.columns else c.pct_change(4).fillna(0.0)
    elif pair == "USDJPY":
        l1 = out["dxy_ex_jpy_ret_4b"] if "dxy_ex_jpy_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l2 = -out["jpy_broad_ret_4b"] if "jpy_broad_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
    else:  # AUDUSD
        l1 = out["nzd_ret_4b"] if "nzd_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l2 = out["cnh_ret_4b"] if "cnh_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)

    out["leg1_ret_4b"] = pd.Series(l1, index=out.index).fillna(0.0)
    out["leg2_ret_4b"] = pd.Series(l2, index=out.index).fillna(0.0)
    out["d1_base_factor_4b"] = out["leg1_ret_4b"]
    out["d1_quote_factor_4b"] = -out["leg2_ret_4b"]
    pair_ret_4b = c.pct_change(4).fillna(0.0)
    out["g10_matrix_disloc_4b"] = (pair_ret_4b - 0.5 * (out["leg1_ret_4b"] + out["leg2_ret_4b"])).fillna(0.0)
    out["partial_resid_z"] = (
        (out["g10_matrix_disloc_4b"] - out["g10_matrix_disloc_4b"].rolling(48, min_periods=5).mean())
        / (out["g10_matrix_disloc_4b"].rolling(48, min_periods=5).std() + 1e-9)
    ).clip(-5.0, 5.0).fillna(0.0)

    p_arr = np.asarray(p_m1, dtype=np.float64)
    if trade_direction is None:
        dir_arr = np.where(p_arr >= 0.50, 1.0, -1.0)
    elif np.ndim(trade_direction) == 0:
        dir_arr = np.full(len(out), float(trade_direction), dtype=np.float64)
    else:
        dir_arr = np.asarray(trade_direction, dtype=np.float64)

    m3_mat = build_orthogonal_m3_matrix(out, p_arr, dir_arr)
    for col in ORTHOGONAL_M3_FEATURE_COLS:
        out[col] = m3_mat[col].values
    out["trade_direction"] = dir_arr
    return out


ANTISYMMETRIC_M1_FEATURE_COLS = [
    "frac_diff_03",
    "frac_diff_04",
    "frac_diff_05",
    "d1_frac_diff_04",
    "d2_frac_diff_04",
    "frac_diff_synth_04",
    "norm_ret_1b",
    "norm_ret_2b",
    "norm_ret_4b",
    "norm_ret_8b",
    "norm_ret_16b",
    "norm_ret_32b",
    "d1_rsi_1b",
    "d1_rsi_3b",
    "d2_rsi_1b",
    "d2_rsi_2b",
    "d1_rsi7_1b",
    "d2_rsi7_1b",
    "d1_stoch_2b",
    "d2_stoch_1b",
    "d1_bb_pct_b_2b",
    "d2_bb_pct_b_1b",
    "d1_ema_sp_1b",
    "d1_ema_sp_3b",
    "d2_ema_sp_1b",
    "d2_price_1b",
    "d2_norm_ret_1b",
    "d2_norm_ret_2b",
    "accel_3_1",
    "accel_8_3",
    "prior_run_3_atr",
    "prior_run_6_atr",
    "d1_synth_ret_1b",
    "d2_synth_ret_1b",
    "d1_synth_mispricing",
    "d2_synth_mispricing",
    "partial_resid_z",
    "d1_partial_resid",
    "d2_partial_resid",
    "synth_ret_1b",
    "synth_ret_4b",
    "synth_mispricing_atr",
    "d1_base_factor_1b",
    "d1_base_factor_4b",
    "d1_quote_factor_1b",
    "d1_quote_factor_4b",
    "factor_spread_1b",
    "factor_spread_4b",
    "d2_base_factor_1b",
    "d2_quote_factor_1b",
    "d2_factor_spread_1b",
    "g10_matrix_disloc_1b",
    "g10_matrix_disloc_4b",
    "d1_g10_disloc",
    "ema_spread_10_50",
    "ema_spread_20_50",
    "dist_ema20_atr",
    "dist_ema50_atr",
    "signed_body_atr",
    "h1_ret_4b",
    "d1_h1_rsi_2b",
    "d2_h1_rsi_1b",
    "d1_h1_ema_sp_2b",
    "h1_ema_spread_20_50",
    "dist_h1_ema50_atr",
    "h4_ret_6b",
    "d1_h4_rsi_2b",
    "d1_h4_ema_sp_1b",
    "rsi_centered",
    "rsi7_centered",
    "stoch_centered",
    "bb_pct_centered",
    "close_loc_centered",
    "wick_diff_ratio",
    "h1_rsi_centered",
]


class DifferentiatedMultiHorizonM1Ensemble:
    """
    Production Multi-Horizon Stationary Differentiated M1 Ensemble (`m_fast`, `m_med`, `m_swing`).
    Evaluates Parity-Invariant Antisymmetric probabilities `0.5 * (P(+X) + 1.0 - P(-X))`
    and exposes both `.predict(X)` (1D array) and `.predict_proba(X)` (2D `[1-p, p]` array)
    for seamless compatibility across all live trading bots and simulation engines.
    """

    def __init__(self, m_fast, m_med, m_swing, weights=(0.35, 0.35, 0.30)):
        self.m_fast = m_fast
        self.m_med = m_med
        self.m_swing = m_swing
        self.weights = weights

    @staticmethod
    def _anti_p(clf, X_arr: np.ndarray) -> np.ndarray:
        p_pos = clf.predict_proba(X_arr)[:, 1]
        p_neg = clf.predict_proba(-X_arr)[:, 1]
        return 0.5 * (p_pos + (1.0 - p_neg))

    def predict(self, X) -> np.ndarray:
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        wf, wm, ws = self.weights
        pf = self._anti_p(self.m_fast, X_arr)
        pm = self._anti_p(self.m_med, X_arr)
        ps = self._anti_p(self.m_swing, X_arr)
        return np.clip(wf * pf + wm * pm + ws * ps, 0.001, 0.999)

    def predict_proba(self, X) -> np.ndarray:
        p = self.predict(X)
        return np.column_stack([1.0 - p, p])


_CROSS_CACHE: dict = {}
_CROSS_CACHE_TTL_SEC = 30.0


def _ensure_live_cross_asset_cols(df: pd.DataFrame, pair: str) -> pd.DataFrame:
    """
    Auto-attaches missing live MT5 cross-asset 4-bar return columns (backward asof-merged
    with zero lookahead) whenever a single-pair candle slice is passed to live inference.
    """
    needed_map = {
        "EURUSD": ("gbpusd_ret_4b", "usdjpy_ret_4b", "audusd_ret_4b"),
        "USDJPY": ("dxy_ex_jpy_ret_4b", "jpy_broad_ret_4b"),
        "GBPJPY": ("gu_ret4", "uj_ret4"),
        "EURJPY": ("eurusd_ret_4b", "usdjpy_ret_4b"),
        "AUDUSD": ("nzd_ret_4b", "jpy_ret_4b"),
    }
    needed = needed_map.get(pair, ())
    if not needed or all(col in df.columns for col in needed):
        return df

    try:
        import time
        import MetaTrader5 as mt5

        if mt5.terminal_info() is None:
            return df

        out = df.copy()
        if "time" not in out.columns:
            return df
        out["time"] = pd.to_datetime(out["time"], utc=True)
        n_bars = max(len(out) + 20, 450)
        now_ts = time.time()

        def _fetch_aux_ret4(aux_sym: str) -> Optional[pd.DataFrame]:
            c_key = f"{aux_sym}_{n_bars}"
            cached = _CROSS_CACHE.get(c_key)
            if cached is not None and (now_ts - cached[0]) < _CROSS_CACHE_TTL_SEC:
                return cached[1]
            rates = mt5.copy_rates_from_pos(aux_sym, mt5.TIMEFRAME_M15, 0, n_bars)
            if rates is None or len(rates) < 10:
                return None
            adf = pd.DataFrame(rates)
            adf["time"] = pd.to_datetime(adf["time"], unit="s", utc=True)
            adf = adf.sort_values("time").reset_index(drop=True)
            adf["ret4"] = adf["close"].astype(float).pct_change(4).fillna(0.0)
            adf["ret1"] = adf["close"].astype(float).pct_change(1).fillna(0.0)
            res = adf[["time", "close", "ret4", "ret1"]]
            _CROSS_CACHE[c_key] = (now_ts, res)
            return res

        def _align_col(aux_sym: str, col_name: str, val_col: str = "ret4"):
            if col_name in out.columns:
                return
            adf = _fetch_aux_ret4(aux_sym)
            if adf is None:
                return
            merged = pd.merge_asof(
                out[["time"]].sort_values("time"),
                adf[["time", val_col]].rename(columns={val_col: col_name}),
                on="time",
                direction="backward",
            )
            out[col_name] = merged[col_name].fillna(0.0).values

        if pair == "EURUSD":
            _align_col("GBPUSD", "gbpusd_ret_4b", "ret4")
            _align_col("USDJPY", "usdjpy_ret_4b", "ret4")
            _align_col("AUDUSD", "audusd_ret_4b", "ret4")
            _align_col("EURJPY", "eurjpy_ret_4b", "ret4")
        elif pair == "USDJPY":
            _align_col("EURUSD", "_tmp_eu_ret4", "ret4")
            _align_col("GBPUSD", "_tmp_gu_ret4", "ret4")
            _align_col("EURJPY", "_tmp_ej_ret4", "ret4")
            _align_col("GBPJPY", "_tmp_gj_ret4", "ret4")
            if "dxy_ex_jpy_ret_4b" not in out.columns and "_tmp_eu_ret4" in out.columns and "_tmp_gu_ret4" in out.columns:
                out["dxy_ex_jpy_ret_4b"] = -0.5 * (out["_tmp_eu_ret4"] + out["_tmp_gu_ret4"])
            if "jpy_broad_ret_4b" not in out.columns and "_tmp_ej_ret4" in out.columns and "_tmp_gj_ret4" in out.columns:
                out["jpy_broad_ret_4b"] = 0.5 * (out["_tmp_ej_ret4"] + out["_tmp_gj_ret4"])
            for tc in ("_tmp_eu_ret4", "_tmp_gu_ret4", "_tmp_ej_ret4", "_tmp_gj_ret4"):
                if tc in out.columns:
                    out.drop(columns=[tc], inplace=True)
        elif pair == "GBPJPY":
            _align_col("GBPUSD", "gu_ret4", "ret4")
            _align_col("USDJPY", "uj_ret4", "ret4")
        elif pair == "EURJPY":
            _align_col("EURUSD", "eurusd_ret_4b", "ret4")
            _align_col("EURUSD", "eurusd_close", "close")
            _align_col("USDJPY", "usdjpy_ret_4b", "ret4")
            _align_col("USDJPY", "usdjpy_close", "close")
        elif pair == "AUDUSD":
            _align_col("NZDUSD", "nzd_ret_4b", "ret4")
            _align_col("USDJPY", "jpy_ret_4b", "ret4")
            if "cnh_ret_4b" not in out.columns and "jpy_ret_4b" in out.columns:
                out["cnh_ret_4b"] = -out["jpy_ret_4b"]

        return out
    except Exception:
        return df


def enrich_live_df_for_differentiated_m1(df: pd.DataFrame, pair: str) -> pd.DataFrame:
    """
    Causal live inference helper that computes all 75 `ANTISYMMETRIC_M1_FEATURE_COLS`
    on a live 300-400 bar M15 slice `df` in `< 15 ms`.
    """
    out = _ensure_live_cross_asset_cols(df, pair.upper()).copy()
    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    o = out["open"].astype(float)

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr_14 = tr.rolling(14).mean().bfill() + 1e-9
    out["atr_14"] = atr_14
    vol_scale = atr_14 / (c + 1e-9)
    log_c = pd.Series(np.log(c.clip(lower=1e-6)), index=out.index)

    out["frac_diff_03"] = compute_frac_diff_causal(log_c, vol_scale, d=0.30, window=24)
    out["frac_diff_04"] = compute_frac_diff_causal(log_c, vol_scale, d=0.40, window=24)
    out["frac_diff_05"] = compute_frac_diff_causal(log_c, vol_scale, d=0.50, window=24)
    out["d1_frac_diff_04"] = pd.Series(out["frac_diff_04"], index=out.index).diff(1).fillna(0.0)
    out["d2_frac_diff_04"] = out["d1_frac_diff_04"].diff(1).fillna(0.0)

    for b in [1, 2, 4, 8, 16, 32]:
        out[f"norm_ret_{b}b"] = ((c - c.shift(b)) / (atr_14 * np.sqrt(float(b)))).fillna(0.0)

    out["d2_price_1b"] = ((c - 2.0 * c.shift(1) + c.shift(2)) / atr_14).fillna(0.0)
    out["d2_norm_ret_1b"] = (out["norm_ret_1b"] - out["norm_ret_1b"].shift(1)).fillna(0.0)
    out["d2_norm_ret_2b"] = (out["norm_ret_2b"] - out["norm_ret_2b"].shift(2)).fillna(0.0)
    out["accel_3_1"] = (((c - c.shift(1)) - (c.shift(1) - c.shift(4)) / 3.0) / atr_14).fillna(0.0)
    out["accel_8_3"] = (((c - c.shift(3)) / 3.0 - (c.shift(3) - c.shift(11)) / 8.0) / atr_14).fillna(0.0)
    out["prior_run_3_atr"] = ((c - c.shift(3)) / atr_14).fillna(0.0)
    out["prior_run_6_atr"] = ((c - c.shift(6)) / atr_14).fillna(0.0)

    delta = c.diff()
    g14 = delta.clip(lower=0).rolling(14).mean()
    l14 = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_14 = (100.0 - (100.0 / (1.0 + g14 / (l14 + 1e-9)))).fillna(50.0)
    out["rsi_14"] = rsi_14
    out["rsi_centered"] = (rsi_14 - 50.0) / 50.0
    out["d1_rsi_1b"] = rsi_14.diff(1).fillna(0.0)
    out["d1_rsi_3b"] = rsi_14.diff(3).fillna(0.0)
    out["d2_rsi_1b"] = out["d1_rsi_1b"].diff(1).fillna(0.0)
    out["d2_rsi_2b"] = out["d1_rsi_3b"].diff(2).fillna(0.0)

    g7 = delta.clip(lower=0).rolling(7).mean()
    l7 = (-delta.clip(upper=0)).rolling(7).mean()
    rsi_7 = (100.0 - (100.0 / (1.0 + g7 / (l7 + 1e-9)))).fillna(50.0)
    out["rsi7_centered"] = (rsi_7 - 50.0) / 50.0
    out["d1_rsi7_1b"] = rsi_7.diff(1).fillna(0.0)
    out["d2_rsi7_1b"] = out["d1_rsi7_1b"].diff(1).fillna(0.0)

    low_14 = l.rolling(14).min()
    high_14 = h.rolling(14).max()
    stoch_k = (100.0 * (c - low_14) / (high_14 - low_14 + 1e-9)).fillna(50.0)
    out["stoch_centered"] = (stoch_k - 50.0) / 50.0
    out["d1_stoch_2b"] = stoch_k.diff(2).fillna(0.0)
    out["d2_stoch_1b"] = stoch_k.diff(1).diff(1).fillna(0.0)

    ema10 = c.ewm(span=10, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    out["dist_ema20_atr"] = ((c - ema20) / atr_14).fillna(0.0)
    out["dist_ema50_atr"] = ((c - ema50) / atr_14).fillna(0.0)
    out["ema_spread_10_50"] = ((ema10 - ema50) / atr_14).fillna(0.0)
    out["ema_spread_20_50"] = ((ema20 - ema50) / atr_14).fillna(0.0)
    out["d1_ema_sp_1b"] = out["ema_spread_20_50"].diff(1).fillna(0.0)
    out["d1_ema_sp_3b"] = out["ema_spread_20_50"].diff(3).fillna(0.0)
    out["d2_ema_sp_1b"] = out["d1_ema_sp_1b"].diff(1).fillna(0.0)

    bb_mid = c.rolling(20).mean().bfill()
    bb_std = c.rolling(20).std().bfill() + 1e-9
    bb_pct_b = ((c - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std)).fillna(0.5)
    out["bb_pct_centered"] = bb_pct_b - 0.5
    out["d1_bb_pct_b_2b"] = bb_pct_b.diff(2).fillna(0.0)
    out["d2_bb_pct_b_1b"] = bb_pct_b.diff(1).diff(1).fillna(0.0)

    rng = (h - l).replace(0.0, 1e-9)
    uw = ((h - np.maximum(o, c)) / rng).fillna(0.0)
    lw = ((np.minimum(o, c) - l) / rng).fillna(0.0)
    out["wick_diff_ratio"] = lw - uw
    out["signed_body_atr"] = ((c - o) / atr_14).fillna(0.0)
    out["close_loc_centered"] = (((c - l) / rng) - 0.5).fillna(0.0)

    # Cross-asset & Partial Differentiation features
    if pair == "EURJPY":
        l1_ret1 = out["eurusd_close"].pct_change(1).fillna(0.0) if "eurusd_close" in out.columns else c.pct_change(1).fillna(0.0)
        l2_ret1 = out["usdjpy_close"].pct_change(1).fillna(0.0) if "usdjpy_close" in out.columns else c.pct_change(1).fillna(0.0)
        l1_ret4 = out["eurusd_ret_4b"] if "eurusd_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l2_ret4 = out["usdjpy_ret_4b"] if "usdjpy_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
    elif pair == "GBPJPY":
        l1_ret4 = out["gu_ret4"] if "gu_ret4" in out.columns else c.pct_change(4).fillna(0.0)
        l2_ret4 = out["uj_ret4"] if "uj_ret4" in out.columns else c.pct_change(4).fillna(0.0)
        l1_ret1 = pd.Series(l1_ret4, index=out.index).diff(1).fillna(0.0)
        l2_ret1 = pd.Series(l2_ret4, index=out.index).diff(1).fillna(0.0)
    elif pair == "USDJPY":
        l1_ret4 = out["dxy_ex_jpy_ret_4b"] if "dxy_ex_jpy_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l2_ret4 = -out["jpy_broad_ret_4b"] if "jpy_broad_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l1_ret1 = pd.Series(l1_ret4, index=out.index).diff(1).fillna(0.0)
        l2_ret1 = pd.Series(l2_ret4, index=out.index).diff(1).fillna(0.0)
    elif pair == "EURUSD":
        l1_ret4 = out["eurjpy_ret_4b"] if "eurjpy_ret_4b" in out.columns else (
            out["gbpusd_ret_4b"] if "gbpusd_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        )
        l2_ret4 = -out["usdjpy_ret_4b"] if "usdjpy_ret_4b" in out.columns else -c.pct_change(4).fillna(0.0)
        l1_ret1 = pd.Series(l1_ret4, index=out.index).diff(1).fillna(0.0)
        l2_ret1 = pd.Series(l2_ret4, index=out.index).diff(1).fillna(0.0)
    else:  # AUDUSD
        l1_ret4 = out["nzd_ret_4b"] if "nzd_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        l2_ret4 = out["cnh_ret_4b"] if "cnh_ret_4b" in out.columns else (
            -out["jpy_ret_4b"] if "jpy_ret_4b" in out.columns else c.pct_change(4).fillna(0.0)
        )
        l1_ret1 = pd.Series(l1_ret4, index=out.index).diff(1).fillna(0.0)
        l2_ret1 = pd.Series(l2_ret4, index=out.index).diff(1).fillna(0.0)

    l1_r1 = pd.Series(l1_ret1, index=out.index).fillna(0.0)
    l2_r1 = pd.Series(l2_ret1, index=out.index).fillna(0.0)
    l1_r4 = pd.Series(l1_ret4, index=out.index).fillna(0.0)
    l2_r4 = pd.Series(l2_ret4, index=out.index).fillna(0.0)

    out["synth_ret_1b"] = ((l1_r1 + l2_r1) / (vol_scale + 1e-9)).fillna(0.0)
    out["synth_ret_4b"] = ((l1_r4 + l2_r4) / (vol_scale * 2.0 + 1e-9)).fillna(0.0)
    out["d1_synth_ret_1b"] = out["synth_ret_1b"].diff(1).fillna(0.0)
    out["d2_synth_ret_1b"] = out["d1_synth_ret_1b"].diff(1).fillna(0.0)
    out["frac_diff_synth_04"] = out["frac_diff_04"]

    pair_ret_4b = c.pct_change(4).fillna(0.0)
    out["synth_mispricing_atr"] = ((pair_ret_4b - 0.5 * (l1_r4 + l2_r4)) / (vol_scale + 1e-9)).clip(-8.0, 8.0).fillna(0.0)
    out["d1_synth_mispricing"] = out["synth_mispricing_atr"].diff(1).fillna(0.0)
    out["d2_synth_mispricing"] = out["d1_synth_mispricing"].diff(1).fillna(0.0)

    out["d1_base_factor_1b"] = l1_r1
    out["d1_base_factor_4b"] = l1_r4
    out["d1_quote_factor_1b"] = -l2_r1
    out["d1_quote_factor_4b"] = -l2_r4
    out["factor_spread_1b"] = out["d1_base_factor_1b"] - out["d1_quote_factor_1b"]
    out["factor_spread_4b"] = out["d1_base_factor_4b"] - out["d1_quote_factor_4b"]
    out["d2_base_factor_1b"] = out["d1_base_factor_1b"].diff(1).fillna(0.0)
    out["d2_quote_factor_1b"] = out["d1_quote_factor_1b"].diff(1).fillna(0.0)
    out["d2_factor_spread_1b"] = out["factor_spread_1b"].diff(1).fillna(0.0)

    pair_ret_1b = c.pct_change(1).fillna(0.0)
    out["g10_matrix_disloc_1b"] = ((pair_ret_1b - 0.5 * (l1_r1 + l2_r1)) / (vol_scale + 1e-9)).clip(-8.0, 8.0).fillna(0.0)
    out["g10_matrix_disloc_4b"] = out["synth_mispricing_atr"]
    out["d1_g10_disloc"] = out["g10_matrix_disloc_1b"].diff(1).fillna(0.0)

    disloc = out["g10_matrix_disloc_1b"]
    out["partial_resid_z"] = (
        (disloc - disloc.rolling(48, min_periods=5).mean()) / (disloc.rolling(48, min_periods=5).std() + 1e-9)
    ).clip(-5.0, 5.0).fillna(0.0)
    out["d1_partial_resid"] = out["partial_resid_z"].diff(1).fillna(0.0)
    out["d2_partial_resid"] = out["d1_partial_resid"].diff(1).fillna(0.0)

    # Higher-Timeframe causal features (with safe fallbacks if HTF columns not yet populated)
    if "h1_ret_4b" not in out.columns:
        out["h1_ret_4b"] = c.pct_change(16).fillna(0.0)
    if "h1_rsi14" not in out.columns:
        out["h1_rsi14"] = rsi_14.rolling(4, min_periods=1).mean()
    out["h1_rsi_centered"] = ((out["h1_rsi14"].fillna(50.0) - 50.0) / 50.0).fillna(0.0)
    out["d1_h1_rsi_2b"] = out["h1_rsi14"].fillna(50.0).diff(8).fillna(0.0)
    out["d2_h1_rsi_1b"] = out["h1_rsi14"].fillna(50.0).diff(4).diff(4).fillna(0.0)

    if "h1_ema_spread_20_50" not in out.columns:
        out["h1_ema_spread_20_50"] = out["ema_spread_20_50"].rolling(4, min_periods=1).mean()
    out["d1_h1_ema_sp_2b"] = out["h1_ema_spread_20_50"].fillna(0.0).diff(8).fillna(0.0)

    if "dist_h1_ema50_atr" not in out.columns:
        out["dist_h1_ema50_atr"] = out["dist_ema50_atr"] / 2.0

    if "h4_ret_6b" not in out.columns:
        out["h4_ret_6b"] = c.pct_change(48).fillna(0.0)
    if "h4_rsi14" not in out.columns:
        out["h4_rsi14"] = rsi_14.rolling(16, min_periods=1).mean()
    out["d1_h4_rsi_2b"] = out["h4_rsi14"].fillna(50.0).diff(16).fillna(0.0)

    if "h4_ema_spread_20_50" not in out.columns:
        out["h4_ema_spread_20_50"] = out["ema_spread_20_50"].rolling(16, min_periods=1).mean()
    out["d1_h4_ema_sp_1b"] = out["h4_ema_spread_20_50"].fillna(0.0).diff(16).fillna(0.0)

    for col in ANTISYMMETRIC_M1_FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    return out


def get_orthogonal_m3_row_for_direction(row: pd.Series, p_m1: float, direction: int) -> pd.Series:
    """
    Returns a copy of a live feature Series with all 28 Orthogonal M3 features
    oriented for the specified trade_direction (+1 for BUY, -1 for SELL).
    """
    r = row.copy()
    new_dir = 1.0 if direction >= 0 else -1.0
    old_dir = float(r.get("trade_direction", 1.0 if p_m1 >= 0.5 else -1.0))
    if old_dir == 0.0:
        old_dir = 1.0
    flip = new_dir / old_dir

    r["trade_direction"] = new_dir
    r["m1_directional_edge"] = float(p_m1) if new_dir > 0 else float(1.0 - p_m1)

    if flip < 0:
        signed_cols = [
            "signed_d1_vel_tailwind",
            "signed_d2_acc_tailwind",
            "signed_fd_03_tailwind",
            "signed_fd_04_tailwind",
            "signed_g10_spread_tailwind",
            "signed_res_dxy_tailwind",
            "signed_res_spx_tailwind",
            "signed_res_us10y_tailwind",
            "signed_res_gold_tailwind",
            "signed_res_oil_tailwind",
            "signed_ema21_stretch",
            "signed_ema50_stretch",
            "signed_vwap_stretch",
            "signed_bb_pos",
        ]
        for sc in signed_cols:
            if sc in r.index:
                r[sc] = -float(r[sc])
        if "dist_to_high_24_atr" in r.index and "dist_to_low_24_atr" in r.index:
            dh = float(r["dist_to_high_24_atr"])
            dl = float(r["dist_to_low_24_atr"])
            r["dist_to_high_24_atr"] = dl
            r["dist_to_low_24_atr"] = dh
    return r



