r"""
Phase 2: Causal USO Dual-Regime Feature Engineering & Multivariate Partial Derivatives
======================================================================================
Builds strictly zero-lookahead H1 and M15 feature tables for USO and its energy/macro/COT/EIA
ecosystem under `data/uso_dual_regime/`.

Strict Causality Guarantees:
  - Every transformation on bar `t` uses strictly information available at or before bar `t` close.
  - Cross-asset ETFs (`BNO`, `UGA`, `XOP`, `XLE`, `UCO`, `SCO`) merge via `merge_asof(..., direction="backward")` on UTC `time`.
  - Daily macro (`macro_daily_2013_2026.parquet`) and CFTC COT (`cftc_wti_disagg_cot_2013_2026.parquet`)
    merge strictly on `avail_time` (`direction="backward"`), verified by assertion `avail_time <= time`.
  - Rolling H1 Ridge Jacobian fits `beta_{t-1}` strictly on `[t-140 .. t-1]` and computes
    1-bar orthogonal residual `orth_resid_1h[t] = r1_USO[t] - X[t] @ beta_{t-1}`.
  - Daily volatility/variance ratios (`yz_vol20`, `overnight_var_ratio_20d`, `ovx_minus_rv20_z20`)
    use strictly completed prior trading days (`shift(1)` on daily OHLC) so mid-day truncation has 0.0 diff.
  - M15 opening range (`09:30-10:00 NY`) accumulates causally via `cummax/cummin` on `mins_from_open < 30`.
  - H1 regime context merged onto M15 uses strictly completed H1 bars (`H1_avail_time = H1.time + 1h <= M15.time`).
  - `fit_causal_hmm_regime(train_df, test_df)` fits scaler + GMM + sticky Markov transitions strictly on `train_df`
    and applies a strictly causal `[0..t]` forward Bayes filter.

CLI Verification:
  python research/uso_dual_regime/uso_features.py --test-causality
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "uso_dual_regime"

CROSS_ETFS = ["BNO", "UGA", "XOP", "XLE", "UCO", "SCO"]
HMM_DEFAULT_FEATURES = ["er_20", "adx_14", "vr_1d_1h", "yz_vol20"]


def _parse_end_utc(end_utc: pd.Timestamp | str | None) -> pd.Timestamp | None:
    if end_utc is None:
        return None
    ts = pd.Timestamp(end_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def _load_parquet_causal(
    path: Path,
    time_col: str = "time",
    end_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], utc=True)
        if end_utc is not None:
            df = df[df[time_col] <= end_utc].copy()
        df = df.sort_values(time_col).reset_index(drop=True)
    return df


def _rolling_zscore(s: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    mp = min_periods if min_periods is not None else max(10, window // 4)
    mu = s.rolling(window, min_periods=mp).mean()
    sd = s.rolling(window, min_periods=mp).std()
    return (s - mu) / (sd + 1e-12)


def _compute_true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_c = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_c).abs()
    tr3 = (low - prev_c).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> tuple[pd.Series, pd.Series]:
    tr = _compute_true_range(high, low, close)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=high.index)

    alpha = 1.0 / float(n)
    sm_tr = tr.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    sm_plus = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    sm_minus = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=n).mean()

    plus_di = 100.0 * sm_plus / (sm_tr + 1e-12)
    minus_di = 100.0 * sm_minus / (sm_tr + 1e-12)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    di_diff = plus_di - minus_di
    return adx, di_diff


def _compute_efficiency_ratio(close: pd.Series, n: int) -> pd.Series:
    direction = (close - close.shift(n)).abs()
    volatility = close.diff(1).abs().rolling(n, min_periods=n).sum()
    return (direction / (volatility + 1e-12)).clip(0.0, 1.0)


def _compute_choppiness(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    tr = _compute_true_range(high, low, close)
    sum_tr = tr.rolling(n, min_periods=n).sum()
    hh = high.rolling(n, min_periods=n).max()
    ll = low.rolling(n, min_periods=n).min()
    ratio = np.maximum(sum_tr / np.maximum(hh - ll, 1e-12), 1.0)
    chop = 100.0 * np.log10(ratio) / np.log10(float(n))
    return chop.clip(0.0, 100.0)


def _rolling_ridge_jacobian(
    y: np.ndarray,
    X: np.ndarray,
    window: int = 140,
    ridge: float = 1e-4,
    clip_beta: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal rolling multivariate Ridge Jacobian.
    At bar `t` (`t >= window`), fits `beta_{t-1}` on `[t-window .. t-1]` ONLY
    and evaluates out-of-sample residual `resid[t] = y[t] - X[t] @ beta_{t-1}`.
    Uses fast incremental Gram updates with periodic exact refresh every 250 bars
    so 25k H1 bars run in <0.5s with zero drift and exact bit-for-bit causality.
    """
    n, k = X.shape
    betas = np.full((n, k), np.nan, dtype=np.float64)
    resid = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return betas, resid

    eye = ridge * np.eye(k, dtype=np.float64)
    finite_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    Xc = np.where(finite_mask[:, None], X, 0.0)
    yc = np.where(finite_mask, y, 0.0)
    valid_cnt = np.cumsum(finite_mask.astype(np.int64))

    Xw0 = Xc[:window]
    yw0 = yc[:window]
    xtx = Xw0.T @ Xw0
    xty = Xw0.T @ yw0
    min_valid = max(35, k + 5)

    for t in range(window, n):
        n_val = int(valid_cnt[t - 1] - (valid_cnt[t - window - 1] if t > window else 0))
        if n_val >= min_valid:
            try:
                b = np.linalg.solve(xtx + eye, xty)
            except np.linalg.LinAlgError:
                b = np.zeros(k, dtype=np.float64)
            if clip_beta is not None:
                b = np.clip(b, -clip_beta, clip_beta)
            betas[t] = b
            if finite_mask[t]:
                resid[t] = yc[t] - float(Xc[t] @ b)

        if t + 1 < n:
            if (t + 1) % 250 == 0:
                Xw = Xc[t - window + 1 : t + 1]
                yw = yc[t - window + 1 : t + 1]
                xtx = Xw.T @ Xw
                xty = Xw.T @ yw
            else:
                x_add = Xc[t]
                x_rem = Xc[t - window]
                xtx += np.outer(x_add, x_add) - np.outer(x_rem, x_rem)
                xty += x_add * yc[t] - x_rem * yc[t - window]

    return betas, resid


def _build_causal_daily_vol_table(df_h1: pd.DataFrame, macro_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Constructs strictly completed prior-day daily statistics mapped onto each trading day `ny_date`.
    On day `d`, ALL returned volatility/variance statistics are computed strictly through day `d-1` close
    (shifted by 1 trading day), guaranteeing zero intraday lookahead on day `d` even when truncated mid-day.
    """
    daily = (
        df_h1.groupby("ny_date", sort=True)
        .agg(
            day_first_time=("time", "first"),
            d_open=("open", "first"),
            d_high=("high", "max"),
            d_low=("low", "min"),
            d_close=("close", "last"),
        )
        .reset_index()
    )

    prev_c = daily["d_close"].shift(1)
    o_ret = np.log(np.maximum(daily["d_open"], 1e-9) / np.maximum(prev_c, 1e-9))
    c_ret = np.log(np.maximum(daily["d_close"], 1e-9) / np.maximum(daily["d_open"], 1e-9))
    u = np.log(np.maximum(daily["d_high"], 1e-9) / np.maximum(daily["d_open"], 1e-9))
    d = np.log(np.maximum(daily["d_low"], 1e-9) / np.maximum(daily["d_open"], 1e-9))
    rs = u * (u - c_ret) + d * (d - c_ret)

    # Yang-Zhang 20d variance on completed days [d-19 .. d], then shifted by 1 so day `d` sees [d-20 .. d-1]
    n_yz = 20
    k_yz = 0.34 / (1.34 + (n_yz + 1.0) / (n_yz - 1.0))
    var_o = o_ret.rolling(n_yz, min_periods=10).var(ddof=1)
    var_c = c_ret.rolling(n_yz, min_periods=10).var(ddof=1)
    mean_rs = rs.rolling(n_yz, min_periods=10).mean()
    yz_var = np.maximum(var_o + k_yz * var_c + (1.0 - k_yz) * mean_rs, 0.0)
    yz_vol20_completed = np.sqrt(yz_var * 252.0)

    # Completed prior 20d overnight & RTH variance (shifted by 1 trading day!)
    gap_var_20_prev = var_o.shift(1)
    rth_var_20_prev = var_c.shift(1)
    overnight_var_ratio_20d = gap_var_20_prev / (gap_var_20_prev + rth_var_20_prev + 1e-12)

    out = pd.DataFrame({"ny_date": daily["ny_date"], "day_first_time": daily["day_first_time"]})
    out["prev_20d_gap_sd"] = np.sqrt(np.maximum(gap_var_20_prev, 0.0))
    out["prev_20d_rth_sd"] = np.sqrt(np.maximum(rth_var_20_prev, 0.0))
    out["overnight_var_ratio_20d"] = overnight_var_ratio_20d
    out["yz_vol20"] = yz_vol20_completed.shift(1)
    out["d_vol_5d"] = out["yz_vol20"] - out["yz_vol20"].shift(5)

    # Causal OVX - RV20 aligned at day_first_time (both OVX and shifted yz_vol20 reflect day d-1 close!)
    if macro_df is not None and len(macro_df) > 0 and "macro_ovx_level" in macro_df.columns:
        m_ovx = macro_df[["avail_time", "macro_ovx_level"]].dropna(subset=["avail_time"]).sort_values("avail_time")
        merged_ovx = pd.merge_asof(
            out[["ny_date", "day_first_time", "yz_vol20"]].sort_values("day_first_time"),
            m_ovx,
            left_on="day_first_time",
            right_on="avail_time",
            direction="backward",
        )
        ovx_minus_rv20 = (merged_ovx["macro_ovx_level"] / 100.0) - merged_ovx["yz_vol20"]
        out["ovx_minus_rv20"] = ovx_minus_rv20.to_numpy()
        out["ovx_minus_rv20_z20"] = _rolling_zscore(pd.Series(out["ovx_minus_rv20"]), window=20, min_periods=10).to_numpy()
    else:
        out["ovx_minus_rv20"] = np.nan
        out["ovx_minus_rv20_z20"] = np.nan

    return out.drop(columns=["day_first_time"])


def build_uso_h1_features(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    end_utc: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """
    Build strictly causal USO H1 master feature table combining:
      1. Temporal calculus & kinematics (vol-norm returns, acceleration, jerk, gap vs RTH, multi-estimator vol, VRP)
      2. Cross-asset energy differentials (`BNO`, `UGA`, `XOP`, `XLE`, `UCO`, `SCO`), macro daily, CFTC WTI COT,
         rolling 140-bar causal Ridge Jacobian partial derivatives, orthogonal residuals & cross-partial interactions
      3. Causal regime detection indicators (VR, ER, Choppiness, ADX, BB width z, Donchian channels)
    """
    data_path = Path(data_dir)
    end_ts = _parse_end_utc(end_utc)

    df = _load_parquet_causal(data_path / "USO_H1.parquet", time_col="time", end_utc=end_ts)
    if df.empty:
        raise ValueError("USO_H1.parquet returned empty DataFrame after causal cutoff.")

    # Load macro and COT strictly filtered to avail_time <= end_ts
    macro_path = data_path / "macro_daily_2013_2026.parquet"
    cot_path = data_path / "cftc_wti_disagg_cot_2013_2026.parquet"
    macro_df = _load_parquet_causal(macro_path, time_col="avail_time", end_utc=end_ts) if macro_path.exists() else None
    cot_df = _load_parquet_causal(cot_path, time_col="avail_time", end_utc=end_ts) if cot_path.exists() else None

    c = df["close"].astype(np.float64)
    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    log_c = np.log(np.maximum(c, 1e-9))

    # =========================================================================
    # 1. TEMPORAL CALCULUS & KINEMATICS
    # =========================================================================
    r1 = log_c.diff(1)
    df["r1_uso"] = r1
    r_vol_140 = r1.rolling(140, min_periods=28).std()
    r_vol_70 = r1.rolling(70, min_periods=28).std()

    h1_horizons = [
        ("1h", 1),
        ("4h", 4),
        ("1d", 7),
        ("3d", 21),
        ("5d", 35),
        ("10d", 70),
        ("20d", 140),
        ("60d", 420),
    ]
    for lbl, k in h1_horizons:
        rk = log_c - log_c.shift(k)
        df[f"ret_{lbl}"] = rk
        df[f"ret_{lbl}_z"] = rk / (r_vol_140 * np.sqrt(float(k)) + 1e-9)

    # Exact live USO 80h trend z-score (matches trading/cross_asset_80h_breakout_bot.py)
    m20_80h = (log_c - log_c.shift(140)) / (r_vol_70 * np.sqrt(140.0) + 1e-9)
    m60_80h = (log_c - log_c.shift(420)) / (r_vol_70 * np.sqrt(420.0) + 1e-9)
    df["uso_80h_trend_z"] = 0.5 * m20_80h + 0.5 * m60_80h

    # Second-order acceleration & third-order jerk
    df["acc_4h"] = df["ret_4h_z"] - df["ret_4h_z"].shift(4)
    df["acc_1d"] = df["ret_1d_z"] - df["ret_1d_z"].shift(7)
    df["acc_5d"] = df["ret_5d_z"] - df["ret_5d_z"].shift(35)
    df["jerk_1d"] = df["acc_1d"] - df["acc_1d"].shift(7)

    # Overnight gap vs intraday RTH return (streaming causal within each trading day)
    is_new_day = df["ny_date"] != df["ny_date"].shift(1)
    day_open = o.where(is_new_day).ffill()
    prev_day_close = c.shift(1).where(is_new_day).ffill()
    df["gap_ret"] = np.log(np.maximum(day_open, 1e-9) / np.maximum(prev_day_close, 1e-9))
    df["rth_ret"] = np.log(np.maximum(c, 1e-9) / np.maximum(day_open, 1e-9))

    # Multi-estimator volatility: ATR14, H1 Parkinson, H1 Garman-Klass, Daily Yang-Zhang 20d
    tr = _compute_true_range(h, l, c)
    df["atr14"] = tr.rolling(14, min_periods=14).mean()
    df["atr14_pct"] = df["atr14"] / np.maximum(c, 1e-9)

    hl_log = np.log(np.maximum(h, 1e-9) / np.maximum(l, 1e-9))
    co_log = np.log(np.maximum(c, 1e-9) / np.maximum(o, 1e-9))
    pk_bar = (hl_log ** 2) / (4.0 * np.log(2.0))
    gk_bar = 0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)
    ann_h1 = 252.0 * 7.0
    df["parkinson_vol20"] = np.sqrt(np.maximum(pk_bar.rolling(140, min_periods=35).mean(), 0.0) * ann_h1)
    df["gk_vol20"] = np.sqrt(np.maximum(gk_bar.rolling(140, min_periods=35).mean(), 0.0) * ann_h1)

    # Merge strictly completed prior-day daily vol & gap/RTH variance stats
    daily_vol = _build_causal_daily_vol_table(df, macro_df)
    df = df.merge(daily_vol, on="ny_date", how="left")
    df["gap_z"] = df["gap_ret"] / (df["prev_20d_gap_sd"] + 1e-9)
    df["rth_z"] = df["rth_ret"] / (df["prev_20d_rth_sd"] + 1e-9)
    df.drop(columns=["prev_20d_gap_sd", "prev_20d_rth_sd"], inplace=True)

    # =========================================================================
    # 2. CROSS-ASSET ENERGY DIFFERENTIALS, MACRO, COT & ROLLING RIDGE JACOBIAN
    # =========================================================================
    peer_r1: dict[str, pd.Series] = {}
    for sym in CROSS_ETFS:
        p_path = data_path / f"{sym}_H1.parquet"
        if not p_path.exists():
            continue
        pdf = _load_parquet_causal(p_path, time_col="time", end_utc=end_ts)[["time", "close"]].rename(
            columns={"close": f"_close_{sym}"}
        )
        df = pd.merge_asof(df, pdf, on="time", direction="backward")
        pc = df[f"_close_{sym}"].astype(np.float64)
        peer_r1[sym] = np.log(np.maximum(pc, 1e-9) / np.maximum(pc.shift(1), 1e-9))

    # Cross-asset log differentials & 20d (140 H1 bars) z-scores
    if "_close_BNO" in df.columns:
        df["log_bno_uso"] = np.log(np.maximum(df["_close_BNO"], 1e-9) / np.maximum(c, 1e-9))
        df["bno_uso_z20"] = _rolling_zscore(df["log_bno_uso"], window=140, min_periods=35)
    if "_close_UGA" in df.columns:
        df["log_uga_uso"] = np.log(np.maximum(df["_close_UGA"], 1e-9) / np.maximum(c, 1e-9))
        df["uga_uso_z20"] = _rolling_zscore(df["log_uga_uso"], window=140, min_periods=35)
    if "_close_XOP" in df.columns:
        df["log_uso_xop"] = np.log(np.maximum(c, 1e-9) / np.maximum(df["_close_XOP"], 1e-9))
        df["uso_xop_z20"] = _rolling_zscore(df["log_uso_xop"], window=140, min_periods=35)
    if "_close_XLE" in df.columns:
        df["log_uso_xle"] = np.log(np.maximum(c, 1e-9) / np.maximum(df["_close_XLE"], 1e-9))
        df["uso_xle_z20"] = _rolling_zscore(df["log_uso_xle"], window=140, min_periods=35)
    if "_close_UCO" in df.columns:
        df["uco_vol_drag"] = np.log(np.maximum(df["_close_UCO"], 1e-9)) - 2.0 * log_c
        df["uco_vol_drag_z20"] = _rolling_zscore(df["uco_vol_drag"], window=140, min_periods=35)
    if "_close_SCO" in df.columns:
        df["sco_vol_drag"] = np.log(np.maximum(df["_close_SCO"], 1e-9)) + 2.0 * log_c
        df["sco_vol_drag_z20"] = _rolling_zscore(df["sco_vol_drag"], window=140, min_periods=35)

    # Drop temporary raw peer close columns (keep derived spreads/returns)
    tmp_peer_cols = [col for col in df.columns if col.startswith("_close_")]
    if tmp_peer_cols:
        df.drop(columns=tmp_peer_cols, inplace=True)

    # Rolling Multivariate Partial Derivatives (Causal H1 Ridge Jacobian, window=140, ridge=1e-4)
    jac_syms = ["BNO", "UGA", "XOP", "XLE"]
    if all(s in peer_r1 for s in jac_syms):
        X_mat = np.column_stack([peer_r1[s].to_numpy(dtype=np.float64) for s in jac_syms])
        y_vec = r1.to_numpy(dtype=np.float64)
        betas, orth_res = _rolling_ridge_jacobian(y_vec, X_mat, window=140, ridge=1e-4, clip_beta=5.0)
        df["pd_uso_bno"] = betas[:, 0]
        df["pd_uso_uga"] = betas[:, 1]
        df["pd_uso_xop"] = betas[:, 2]
        df["pd_uso_xle"] = betas[:, 3]
        df["d_pd_bno"] = df["pd_uso_bno"].diff(35)
        df["d_pd_uga"] = df["pd_uso_uga"].diff(35)
        df["d_pd_xop"] = df["pd_uso_xop"].diff(35)
        df["d_pd_xle"] = df["pd_uso_xle"].diff(35)

        df["orth_resid_1h"] = orth_res
        orth_vol = df["orth_resid_1h"].rolling(140, min_periods=35).std()
        df["orth_resid_1h_z"] = df["orth_resid_1h"] / (orth_vol + 1e-9)
        df["orth_resid_4h_z"] = df["orth_resid_1h"].rolling(4, min_periods=4).sum() / (orth_vol * np.sqrt(4.0) + 1e-9)
        df["orth_resid_1d_z"] = df["orth_resid_1h"].rolling(7, min_periods=7).sum() / (orth_vol * np.sqrt(7.0) + 1e-9)
        df["orth_resid_5d_z"] = df["orth_resid_1h"].rolling(35, min_periods=35).sum() / (orth_vol * np.sqrt(35.0) + 1e-9)

    # Merge Macro Daily strictly on avail_time (direction="backward")
    if macro_df is not None and len(macro_df) > 0:
        macro_keep = [
            col for col in macro_df.columns
            if col.startswith(("macro_", "pd_d_")) and col != "macro_date"
        ]
        m_sub = macro_df[["avail_time"] + macro_keep].rename(columns={"avail_time": "_avail_macro"})
        df = pd.merge_asof(df, m_sub, left_on="time", right_on="_avail_macro", direction="backward")
        valid_m = df["_avail_macro"].notna()
        assert bool((df.loc[valid_m, "_avail_macro"] <= df.loc[valid_m, "time"]).all()), "Macro avail_time lookahead detected!"
        df.drop(columns=["_avail_macro"], inplace=True)

    # Merge CFTC WTI Disaggregated COT strictly on avail_time (direction="backward")
    if cot_df is not None and len(cot_df) > 0:
        cot_keep = [col for col in cot_df.columns if col.startswith("cot_")]
        c_sub = cot_df[["avail_time"] + cot_keep].rename(columns={"avail_time": "_avail_cot"})
        df = pd.merge_asof(df, c_sub, left_on="time", right_on="_avail_cot", direction="backward")
        valid_c = df["_avail_cot"].notna()
        assert bool((df.loc[valid_c, "_avail_cot"] <= df.loc[valid_c, "time"]).all()), "COT avail_time lookahead detected!"
        df.drop(columns=["_avail_cot"], inplace=True)

    # Cross-partial interaction terms
    if "pd_d_ovx" in df.columns and "macro_ovx_z5" in df.columns:
        df["xint_ovx_pd"] = df["pd_d_ovx"] * df["macro_ovx_z5"]
    if "macro_crack_321_z20" in df.columns and "cot_mm_z52" in df.columns:
        df["xint_crack_cot"] = df["macro_crack_321_z20"] * df["cot_mm_z52"]
    if "macro_roll_yield_20d" in df.columns and "ret_20d_z" in df.columns:
        df["xint_roll_mom"] = df["macro_roll_yield_20d"] * df["ret_20d_z"]

    # =========================================================================
    # 3. CAUSAL REGIME DETECTION FEATURES
    # =========================================================================
    r7 = log_c - log_c.shift(7)
    r35 = log_c - log_c.shift(35)
    var_1_140 = r1.rolling(140, min_periods=70).var()
    var_7_140 = r7.rolling(140, min_periods=70).var()
    df["vr_1d_1h"] = var_7_140 / (7.0 * var_1_140 + 1e-12)

    var_7_420 = r7.rolling(420, min_periods=140).var()
    var_35_420 = r35.rolling(420, min_periods=140).var()
    df["vr_5d_1d"] = var_35_420 / (5.0 * var_7_420 + 1e-12)

    df["er_20"] = _compute_efficiency_ratio(c, 20)
    df["er_60"] = _compute_efficiency_ratio(c, 60)
    df["chop_14"] = _compute_choppiness(h, l, c, 14)
    df["chop_42"] = _compute_choppiness(h, l, c, 42)

    adx14, di_diff14 = _compute_adx(h, l, c, 14)
    df["adx_14"] = adx14
    df["d_adx_14"] = adx14.diff(7)
    df["di_diff_14"] = di_diff14

    ma20 = c.rolling(20, min_periods=20).mean()
    sd20 = c.rolling(20, min_periods=20).std()
    bb_width = (4.0 * sd20) / (ma20 + 1e-12)
    df["bb_width"] = bb_width
    df["bb_width_z20"] = _rolling_zscore(bb_width, window=140, min_periods=35)

    # Strictly shifted prior-bar Donchian channels (zero self-inclusion!)
    df["donch_24_hi"] = h.shift(1).rolling(24, min_periods=24).max()
    df["donch_24_lo"] = l.shift(1).rolling(24, min_periods=24).min()
    df["donch_24_pos"] = (c - df["donch_24_lo"]) / np.maximum(df["donch_24_hi"] - df["donch_24_lo"], 1e-9)

    df["donch_40_hi"] = h.shift(1).rolling(40, min_periods=40).max()
    df["donch_40_lo"] = l.shift(1).rolling(40, min_periods=40).min()
    df["donch_40_pos"] = (c - df["donch_40_lo"]) / np.maximum(df["donch_40_hi"] - df["donch_40_lo"], 1e-9)

    return df


def build_uso_m15_features(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    end_utc: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """
    Build strictly causal USO M15 feature table combining:
      1. M15 temporal kinematics (`15m`, `1h`, `4h`, `1d` vol-norm returns, accel, jerk, ATR14)
      2. Intraday microstructure (session VWAP dist/slope, causal 09:30-10:00 NY opening range,
         wick imbalance, signed volume pressure, mins_from_open)
      3. EIA Weekly Petroleum Status release features (`is_eia_day`, `is_eia_shifted`, `mins_since_eia`,
         `eia_15m_ret_z`, `eia_bno_agree`, `eia_uga_agree`, `eia_xop_agree`)
      4. Completed H1 regime & macro context merged strictly via `H1_avail_time = H1.time + 1h <= M15.time`
    """
    data_path = Path(data_dir)
    end_ts = _parse_end_utc(end_utc)

    df = _load_parquet_causal(data_path / "USO_M15.parquet", time_col="time", end_utc=end_ts)
    if df.empty:
        raise ValueError("USO_M15.parquet returned empty DataFrame after causal cutoff.")

    c = df["close"].astype(np.float64)
    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    v = np.maximum(df["tick_volume"].astype(np.float64), 1.0)
    log_c = np.log(np.maximum(c, 1e-9))

    # =========================================================================
    # 1. M15 TEMPORAL KINEMATICS
    # =========================================================================
    r1 = log_c.diff(1)
    df["r1_uso"] = r1
    r_vol_m15 = r1.rolling(26 * 20, min_periods=26 * 4).std()

    for lbl, k in [("15m", 1), ("1h", 4), ("4h", 16), ("1d", 26)]:
        rk = log_c - log_c.shift(k)
        df[f"ret_{lbl}"] = rk
        df[f"ret_{lbl}_z"] = rk / (r_vol_m15 * np.sqrt(float(k)) + 1e-9)

    df["acc_1h"] = df["ret_1h_z"] - df["ret_1h_z"].shift(4)
    df["acc_4h"] = df["ret_4h_z"] - df["ret_4h_z"].shift(16)
    df["acc_1d"] = df["ret_1d_z"] - df["ret_1d_z"].shift(26)
    df["jerk_1d"] = df["acc_1d"] - df["acc_1d"].shift(26)

    tr = _compute_true_range(h, l, c)
    df["atr14_m15"] = tr.rolling(14, min_periods=14).mean()
    df["atr26_m15"] = tr.rolling(26, min_periods=26).mean()

    df["er_20_m15"] = _compute_efficiency_ratio(c, 20)
    df["chop_14_m15"] = _compute_choppiness(h, l, c, 14)
    adx_m15, _ = _compute_adx(h, l, c, 14)
    df["adx_14_m15"] = adx_m15

    # =========================================================================
    # 2. INTRADAY MICROSTRUCTURE (STRICTLY CAUSAL)
    # =========================================================================
    df["mins_from_open"] = (df["ny_hr"].astype(np.int32) * 60 + df["ny_min"].astype(np.int32)) - (9 * 60 + 30)

    # Session VWAP resetting daily using strictly causal cumsum
    tp = (h + l + c) / 3.0
    cum_pv = (tp * v).groupby(df["ny_date"], sort=False).cumsum()
    cum_v = v.groupby(df["ny_date"], sort=False).cumsum()
    session_vwap = cum_pv / np.maximum(cum_v, 1.0)
    df["session_vwap"] = session_vwap
    df["vwap_dist_atr"] = (c - session_vwap) / (df["atr14_m15"] + 1e-9)

    same_day_4 = df["ny_date"] == df["ny_date"].shift(4)
    same_day_1 = df["ny_date"] == df["ny_date"].shift(1)
    vwap_chg = np.where(
        same_day_4,
        session_vwap - session_vwap.shift(4),
        np.where(same_day_1, session_vwap - session_vwap.shift(1), 0.0),
    )
    df["vwap_slope"] = vwap_chg / (df["atr14_m15"] + 1e-9)

    # Strictly causal 09:30-10:00 NY Opening Range (bars 09:30 & 09:45 have mins_from_open < 30)
    in_or = df["mins_from_open"] < 30
    or_hi_raw = h.where(in_or).groupby(df["ny_date"], sort=False).cummax()
    or_lo_raw = l.where(in_or).groupby(df["ny_date"], sort=False).cummin()
    df["or_hi"] = or_hi_raw.groupby(df["ny_date"], sort=False).ffill()
    df["or_lo"] = or_lo_raw.groupby(df["ny_date"], sort=False).ffill()
    df["or_width_atr"] = (df["or_hi"] - df["or_lo"]) / (df["atr14_m15"] + 1e-9)
    df["or_pos"] = ((c - df["or_lo"]) / np.maximum(df["or_hi"] - df["or_lo"], 1e-6)).clip(-5.0, 5.0)

    # Wick imbalance & signed volume pressure
    bar_rng = np.maximum(h - l, 1e-9)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    df["wick_imb_norm"] = (lower_wick - upper_wick) / bar_rng
    body_frac = (c - o) / bar_rng
    rel_vol = v / (v.rolling(130, min_periods=26).mean() + 1e-9)
    df["rel_vol_m15"] = rel_vol
    df["signed_vol_pressure"] = body_frac * rel_vol

    # Overnight gap & intraday RTH return on M15
    is_new_day = df["ny_date"] != df["ny_date"].shift(1)
    day_open = o.where(is_new_day).ffill()
    prev_day_close = c.shift(1).where(is_new_day).ffill()
    df["gap_ret"] = np.log(np.maximum(day_open, 1e-9) / np.maximum(prev_day_close, 1e-9))
    df["rth_ret"] = np.log(np.maximum(c, 1e-9) / np.maximum(day_open, 1e-9))

    # =========================================================================
    # 3. CROSS-ASSET M15 CONFIRMATION & EIA EVENT FEATURES
    # =========================================================================
    peer_r1_m15: dict[str, pd.Series] = {}
    for sym in ["BNO", "UGA", "XOP"]:
        p_path = data_path / f"{sym}_M15.parquet"
        if not p_path.exists():
            continue
        pdf = _load_parquet_causal(p_path, time_col="time", end_utc=end_ts)[["time", "close"]].rename(
            columns={"close": f"_m15_c_{sym}"}
        )
        df = pd.merge_asof(df, pdf, on="time", direction="backward")
        pc = df[f"_m15_c_{sym}"].astype(np.float64)
        peer_r1_m15[sym] = np.log(np.maximum(pc, 1e-9) / np.maximum(pc.shift(1), 1e-9))
        df[f"r1_{sym.lower()}_m15"] = peer_r1_m15[sym]
        df.drop(columns=[f"_m15_c_{sym}"], inplace=True)

    eia_path = data_path / "eia_calendar_2013_2026.parquet"
    if eia_path.exists():
        eia = pd.read_parquet(eia_path).copy()
        eia["release_utc"] = pd.to_datetime(eia["release_utc"], utc=True)
        eia_sub = eia[["ny_date", "release_utc", "is_holiday_shifted"]].drop_duplicates("ny_date", keep="last")
        df = df.merge(eia_sub, on="ny_date", how="left")
        df["is_eia_day"] = df["release_utc"].notna().astype(np.int8)
        df["is_eia_shifted"] = df["is_holiday_shifted"].fillna(False).astype(np.int8)
        df["mins_since_eia"] = (df["time"] - df["release_utc"]).dt.total_seconds() / 60.0

        # Strictly causal: release bar features exist ONLY at/after release_utc (mins_since_eia >= 0)
        is_rel_bar = (df["is_eia_day"] == 1) & (df["mins_since_eia"] >= 0.0) & (df["mins_since_eia"] < 15.0)
        post_rel = (df["is_eia_day"] == 1) & (df["mins_since_eia"] >= 0.0)

        uso_sgn = np.sign(df["r1_uso"].fillna(0.0))
        rel_ret_z = df["ret_15m_z"].where(is_rel_bar)
        df["eia_15m_ret_z"] = (
            rel_ret_z.groupby(df["ny_date"], sort=False).ffill().where(post_rel, 0.0).fillna(0.0)
        )

        for sym, col_out in [("BNO", "eia_bno_agree"), ("UGA", "eia_uga_agree"), ("XOP", "eia_xop_agree")]:
            if sym in peer_r1_m15:
                p_sgn = np.sign(peer_r1_m15[sym].fillna(0.0))
                agree_bar = pd.Series(
                    np.where(is_rel_bar, np.where((uso_sgn != 0.0) & (p_sgn == uso_sgn), 1.0, 0.0), np.nan),
                    index=df.index,
                )
                df[col_out] = agree_bar.groupby(df["ny_date"], sort=False).ffill().where(post_rel, 0.0).fillna(0.0)
            else:
                df[col_out] = 0.0

        df.drop(columns=["release_utc", "is_holiday_shifted"], inplace=True)
    else:
        df["is_eia_day"] = np.int8(0)
        df["is_eia_shifted"] = np.int8(0)
        df["mins_since_eia"] = np.nan
        df["eia_15m_ret_z"] = 0.0
        df["eia_bno_agree"] = 0.0
        df["eia_uga_agree"] = 0.0
        df["eia_xop_agree"] = 0.0

    # =========================================================================
    # 4. CAUSAL COMPLETED H1 REGIME & MACRO CONTEXT (H1.time + 1h <= M15.time)
    # =========================================================================
    h1_end = (end_ts - pd.Timedelta(hours=1)) if end_ts is not None else None
    try:
        h1_df = build_uso_h1_features(data_dir=data_path, end_utc=h1_end)
        h1_cols = [
            col for col in [
                "er_20", "chop_14", "adx_14", "vr_1d_1h", "yz_vol20",
                "ret_20d_z", "orth_resid_1d_z", "ovx_minus_rv20",
                "macro_ovx_level", "macro_crack_321_z20", "cot_mm_z52",
            ]
            if col in h1_df.columns
        ]
        h1_ctx = h1_df[["time"] + h1_cols].copy()
        h1_ctx["_h1_avail_time"] = h1_ctx["time"] + pd.Timedelta(hours=1)
        rename_map = {col: (col if col.startswith(("macro_", "cot_")) else f"h1_{col}") for col in h1_cols}
        h1_ctx = h1_ctx.drop(columns=["time"]).rename(columns=rename_map).sort_values("_h1_avail_time")
        df = pd.merge_asof(df, h1_ctx, left_on="time", right_on="_h1_avail_time", direction="backward")
        valid_h1 = df["_h1_avail_time"].notna()
        assert bool((df.loc[valid_h1, "_h1_avail_time"] <= df.loc[valid_h1, "time"]).all()), "H1->M15 lookahead detected!"
        df.drop(columns=["_h1_avail_time"], inplace=True)
    except ValueError:
        pass

    return df


def _causal_hmm_forward_filter(
    log_emit: np.ndarray,
    trans_mat: np.ndarray,
    init_probs: np.ndarray,
) -> np.ndarray:
    """
    Strictly causal [0..t] Hamilton/Bayes forward filter over log-emission likelihoods.
    At step t, alpha[t] depends ONLY on alpha[t-1] and log_emit[t]. Zero backward pass!
    """
    n, k = log_emit.shape
    alphas = np.zeros((n, k), dtype=np.float64)
    prev = np.asarray(init_probs, dtype=np.float64).copy()
    prev = np.maximum(prev, 1e-12)
    prev /= prev.sum()

    for t in range(n):
        pred = prev if t == 0 else (prev @ trans_mat)
        pred = np.maximum(pred, 1e-12)
        le = log_emit[t]
        if np.all(np.isfinite(le)):
            le_shift = le - np.max(le)
            like = np.exp(le_shift)
            post = pred * like
            s = float(post.sum())
            post = (post / s) if (np.isfinite(s) and s > 1e-300) else pred
        else:
            post = pred
        alphas[t] = post
        prev = post

    return alphas


def fit_causal_hmm_regime(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_components: int = 2,
    features: Iterable[str] | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Causal GaussianMixture + Hamilton forward-filtered regime classifier.
    - Fits median imputer, StandardScaler, GaussianMixture(covariance_type='full'), and
      empirical Markov transition matrix strictly on `train_df`.
    - Deterministically labels highest mean `er_20` component as `P_trend` and lowest as `P_chop`.
    - Applies strictly causal `[0..t]` forward filtering independently on `train_df` and `test_df`
      (starting `test_df` from the final causal filtered state of `train_df` when chronologically contiguous,
      or stationary distribution otherwise — in either case row `t` of `test_df` depends ONLY on `train_df` and `test_df[0..t]`).
    Returns `(train_regime_df, test_regime_df)` aligned to `train_df.index` and `test_df.index`.
    """
    feat_cols = list(features) if features is not None else list(HMM_DEFAULT_FEATURES)
    if "er_20" not in feat_cols:
        raise ValueError("`er_20` must be included in `features` for deterministic Trend/Chop state labeling.")
    er_idx = feat_cols.index("er_20")

    tr_raw = train_df[feat_cols].astype(np.float64)
    te_raw = test_df[feat_cols].astype(np.float64)

    # Fit strictly on non-null training rows
    valid_tr = tr_raw.dropna()
    if len(valid_tr) < max(50, n_components * 20):
        raise ValueError(f"Insufficient valid rows in train_df ({len(valid_tr)}) for GMM regime fit.")

    tr_medians = valid_tr.median()
    scaler = StandardScaler()
    X_tr_fit = scaler.fit_transform(valid_tr.to_numpy(dtype=np.float64))

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=random_state,
        n_init=5,
        reg_covar=1e-5,
    )
    gmm.fit(X_tr_fit)

    # Deterministic state labeling by mean er_20 (highest = Trend, lowest = Chop)
    er_means = gmm.means_[:, er_idx]
    trend_idx = int(np.argmax(er_means))
    chop_idx = int(np.argmin(er_means))

    # Estimate sticky transition matrix strictly from train_df sequence (Laplace smoothed)
    X_tr_all = scaler.transform(tr_raw.fillna(tr_medians).to_numpy(dtype=np.float64))
    tr_states = gmm.predict(X_tr_all)
    counts = np.ones((n_components, n_components), dtype=np.float64)
    for a, b in zip(tr_states[:-1], tr_states[1:]):
        counts[a, b] += 1.0
    trans_mat = counts / counts.sum(axis=1, keepdims=True)
    init_pi = np.asarray(gmm.weights_, dtype=np.float64)

    def _score_frame(
        raw_df: pd.DataFrame,
        start_probs: np.ndarray,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        X_imp = raw_df.fillna(tr_medians).to_numpy(dtype=np.float64)
        X_sc = scaler.transform(X_imp)
        gmm_probs = gmm.predict_proba(X_sc)
        # Unweighted Gaussian log emission likelihoods N(x | mu_k, Sigma_k)
        log_emit = gmm._estimate_log_prob(X_sc)
        # Mask rows where ALL original inputs were NaN so forward filter holds prior
        all_nan = raw_df.isna().all(axis=1).to_numpy()
        log_emit = np.where(all_nan[:, None], np.nan, log_emit)
        fwd_probs = _causal_hmm_forward_filter(log_emit, trans_mat, start_probs)

        out = pd.DataFrame(index=raw_df.index)
        out["P_trend"] = fwd_probs[:, trend_idx]
        out["P_chop"] = fwd_probs[:, chop_idx]
        out["P_trend_gmm"] = gmm_probs[:, trend_idx]
        out["P_chop_gmm"] = gmm_probs[:, chop_idx]
        if n_components == 3:
            mid_idx = ({0, 1, 2} - {trend_idx, chop_idx}).pop()
            out["P_neutral"] = fwd_probs[:, mid_idx]
            out["hmm_state"] = np.where(
                fwd_probs[:, trend_idx] >= np.maximum(fwd_probs[:, chop_idx], fwd_probs[:, mid_idx]),
                1,
                np.where(fwd_probs[:, chop_idx] >= fwd_probs[:, mid_idx], -1, 0),
            ).astype(np.int8)
        else:
            out["hmm_state"] = (out["P_trend"] >= 0.5).astype(np.int8)
        last_state = fwd_probs[-1] if len(fwd_probs) > 0 else start_probs
        return out, last_state

    tr_out, tr_last = _score_frame(tr_raw, init_pi)
    # Use train final state if test chronologically follows train, else stationary pi
    use_chain = (
        "time" in train_df.columns
        and "time" in test_df.columns
        and len(train_df) > 0
        and len(test_df) > 0
        and pd.Timestamp(test_df["time"].iloc[0]) >= pd.Timestamp(train_df["time"].iloc[-1])
    )
    te_out, _ = _score_frame(te_raw, tr_last if use_chain else init_pi)
    return tr_out, te_out


def run_causality_test(data_dir: str | Path = DEFAULT_DATA_DIR) -> None:
    """
    Mandatory --test-causality verification:
    Computes H1 and M15 features on truncated data[:T] vs data[:T+250] (mid-2023)
    and asserts max(|diff at row T-1|) < 1e-9 across EVERY feature column,
    plus verifies strict causality of fit_causal_hmm_regime.
    """
    t0 = time.time()
    data_path = Path(data_dir)
    print("=" * 96, flush=True)
    print("USO FEATURES CAUSALITY AUDIT (--test-causality)", flush=True)
    print("=" * 96, flush=True)

    # 1. H1 Causality Test at mid-2023 intraday bar (tests both mid-day truncation & rolling Jacobian!)
    raw_h1 = _load_parquet_causal(data_path / "USO_H1.parquet", time_col="time")
    mid_idx_candidates = raw_h1.index[(raw_h1["ny_date"] >= "2023-06-14") & (raw_h1["ny_hr"] == 11)].tolist()
    if not mid_idx_candidates:
        mid_idx_candidates = raw_h1.index[raw_h1["ny_date"] >= "2023-06-14"].tolist()
    T_h1 = int(mid_idx_candidates[0]) + 1  # row T_h1 - 1 is 2023-06-14 11:00 NY
    end_h1_short = raw_h1.loc[T_h1 - 1, "time"]
    end_h1_long = raw_h1.loc[min(T_h1 - 1 + 250, len(raw_h1) - 1), "time"]

    h1_short = build_uso_h1_features(data_path, end_utc=end_h1_short)
    h1_long = build_uso_h1_features(data_path, end_utc=end_h1_long)
    assert len(h1_short) == T_h1, f"H1 short length mismatch: {len(h1_short)} != {T_h1}"
    assert h1_short.iloc[T_h1 - 1]["time"] == h1_long.iloc[T_h1 - 1]["time"]

    num_cols_h1 = [c for c in h1_short.columns if pd.api.types.is_numeric_dtype(h1_short[c])]
    max_diff_h1 = 0.0
    worst_col_h1 = ""
    for col in num_cols_h1:
        v1 = float(h1_short.iloc[T_h1 - 1][col])
        v2 = float(h1_long.iloc[T_h1 - 1][col])
        if np.isnan(v1) and np.isnan(v2):
            continue
        if np.isnan(v1) != np.isnan(v2):
            raise AssertionError(f"H1 NaN mismatch at T-1 for column `{col}`: short={v1}, long={v2}")
        d = abs(v1 - v2)
        if d > max_diff_h1:
            max_diff_h1 = d
            worst_col_h1 = col
        if d >= 1e-9:
            raise AssertionError(f"H1 CAUSALITY FAILURE on `{col}` at T-1 ({end_h1_short}): |{v1} - {v2}| = {d:.3e}")

    print(
        f"[PASS] H1 Causality ({len(num_cols_h1)} numeric cols @ T-1={end_h1_short}, +250 bars={end_h1_long}): "
        f"max|diff| = {max_diff_h1:.3e} (worst={worst_col_h1 or 'none'})",
        flush=True,
    )

    # 2. Causal HMM Regime Helper Test on H1
    train_cut = pd.Timestamp("2022-12-31 23:59:59", tz="UTC")
    tr_h1 = h1_short[h1_short["time"] <= train_cut].copy()
    te_h1_short = h1_short[h1_short["time"] > train_cut].copy()
    te_h1_long = h1_long[h1_long["time"] > train_cut].copy()
    _, reg_short = fit_causal_hmm_regime(tr_h1, te_h1_short)
    _, reg_long = fit_causal_hmm_regime(tr_h1, te_h1_long)
    last_idx = te_h1_short.index[-1]
    max_diff_hmm = 0.0
    for col in ["P_trend", "P_chop", "P_trend_gmm", "P_chop_gmm", "hmm_state"]:
        d = abs(float(reg_short.loc[last_idx, col]) - float(reg_long.loc[last_idx, col]))
        max_diff_hmm = max(max_diff_hmm, d)
        if d >= 1e-9:
            raise AssertionError(f"HMM CAUSALITY FAILURE on `{col}`: diff={d:.3e}")
    print(f"[PASS] Causal HMM Regime Filter (train<=2022, test T-1 vs T+250): max|diff| = {max_diff_hmm:.3e}", flush=True)

    # 3. M15 Causality Test at mid-2023 EIA Wednesday 10:30 NY bar AND 09:30 NY opening range bar!
    raw_m15 = _load_parquet_causal(data_path / "USO_M15.parquet", time_col="time")
    eia_cal = pd.read_parquet(data_path / "eia_calendar_2013_2026.parquet")
    mid23_eia = eia_cal[(eia_cal["ny_date"] >= "2023-06-01") & (~eia_cal["is_holiday_shifted"])]["ny_date"].iloc[0]

    test_points = [
        ("EIA 10:30 NY bar", raw_m15.index[(raw_m15["ny_date"] == mid23_eia) & (raw_m15["ny_hr"] == 10) & (raw_m15["ny_min"] == 30)].tolist()),
        ("OR 09:30 NY bar", raw_m15.index[(raw_m15["ny_date"] == mid23_eia) & (raw_m15["ny_hr"] == 9) & (raw_m15["ny_min"] == 30)].tolist()),
    ]
    for label, idxs in test_points:
        if not idxs:
            continue
        T_m15 = int(idxs[0]) + 1
        end_m15_short = raw_m15.loc[T_m15 - 1, "time"]
        end_m15_long = raw_m15.loc[min(T_m15 - 1 + 250, len(raw_m15) - 1), "time"]

        m15_short = build_uso_m15_features(data_path, end_utc=end_m15_short)
        m15_long = build_uso_m15_features(data_path, end_utc=end_m15_long)
        assert len(m15_short) == T_m15, f"M15 short length mismatch: {len(m15_short)} != {T_m15}"
        assert m15_short.iloc[T_m15 - 1]["time"] == m15_long.iloc[T_m15 - 1]["time"]

        num_cols_m15 = [c for c in m15_short.columns if pd.api.types.is_numeric_dtype(m15_short[c])]
        max_diff_m15 = 0.0
        worst_col_m15 = ""
        for col in num_cols_m15:
            v1 = float(m15_short.iloc[T_m15 - 1][col])
            v2 = float(m15_long.iloc[T_m15 - 1][col])
            if np.isnan(v1) and np.isnan(v2):
                continue
            if np.isnan(v1) != np.isnan(v2):
                raise AssertionError(f"M15 ({label}) NaN mismatch at T-1 for `{col}`: short={v1}, long={v2}")
            d = abs(v1 - v2)
            if d > max_diff_m15:
                max_diff_m15 = d
                worst_col_m15 = col
            if d >= 1e-9:
                raise AssertionError(f"M15 ({label}) CAUSALITY FAILURE on `{col}`: |{v1} - {v2}| = {d:.3e}")

        print(
            f"[PASS] M15 Causality [{label}] ({len(num_cols_m15)} cols @ T-1={end_m15_short}): "
            f"max|diff| = {max_diff_m15:.3e} (worst={worst_col_m15 or 'none'})",
            flush=True,
        )

    print(f"\nALL CAUSALITY TESTS PASSED (< 1e-9) in {time.time() - t0:.2f}s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Causal USO H1/M15 Feature Builder & Causality Audit")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--test-causality", action="store_true", help="Run strict T vs T+250 causality verification")
    args = parser.parse_args()

    if args.test_causality:
        run_causality_test(args.data_dir)
    else:
        t0 = time.time()
        h1 = build_uso_h1_features(args.data_dir)
        m15 = build_uso_m15_features(args.data_dir)
        print(f"Built USO H1 features: {h1.shape} | USO M15 features: {m15.shape} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
