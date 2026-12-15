r"""
Phase 1/2: Strictly Causal Multi-Pair USD Mean-Reversion Feature Engineering
===========================================================================
Exports `build_pair_features(sym, timeframe='H1', end_utc=None, data_dir=DEFAULT_DATA_DIR)`
for `sym in {'EURUSD', 'GBPUSD', 'AUDUSD', 'USDCAD'}` across `{'M15', 'H1', 'H4', 'D1'}`.

Strict Causality Invariants:
  1. Filters ALL raw price/volume/cross-pair/exogenous frames to `time < end_utc`
     (and `avail_time < end_utc`) BEFORE computing any indicator, rolling window,
     z-score, pivot, TPO profile, VWAP, beta, or merge.
  2. Uses Copy-on-Write safe `.to_numpy(dtype=np.float64, copy=True)` conversions.
  3. Zero `bfill()`; zero `center=True`; all period highs/lows and TPO profiles
     strictly shifted by 1 completed period; D1 `k=2` pivots activate at `j + 3`;
     W1 `k=1` pivots activate at `w + 2`.
  4. Rolling cross-USD beta `beta_{t-1}` uses strictly `[t-140 .. t-1]` (`shift(1)`).
  5. Backward-only `merge_asof(..., direction='backward')` on `avail_time` with explicit
     assertion `avail_time <= time`.

CLI Causality Verification (`2023-06-30` vs `2024-07-01`, asserting `max|diff| < 1e-12`):
  python research/usd_mean_reversion/usd_features.py --test-causality
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "usd_mean_reversion"
NY_TZ = ZoneInfo("America/New_York")

PAIRS: List[str] = ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD"]
USD_SIGN: Dict[str, float] = {
    "EURUSD": -1.0,
    "GBPUSD": -1.0,
    "AUDUSD": -1.0,
    "USDCAD": 1.0,
}


def _parse_end_utc(end_utc: pd.Timestamp | str | None) -> pd.Timestamp | None:
    if end_utc is None:
        return None
    ts = pd.Timestamp(end_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def _load_causal_parquet(path: Path, time_col: str, end_ts: pd.Timestamp | None) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True).dt.as_unit("ns")
    if end_ts is not None:
        df = df[df[time_col] < end_ts].copy()
    df = df.sort_values(time_col).reset_index(drop=True)
    return df


def _compute_true_range(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return tr


def _compute_adx_arrays(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hs = pd.Series(h)
    ls = pd.Series(l)
    cs = pd.Series(c)
    tr = pd.Series(_compute_true_range(h, l, c))

    up_move = hs - hs.shift(1)
    down_move = ls.shift(1) - ls
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0))
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0))

    alpha = 1.0 / float(n)
    sm_tr = tr.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    sm_plus = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    sm_minus = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=n).mean()

    plus_di = 100.0 * sm_plus / (sm_tr + 1e-12)
    minus_di = 100.0 * sm_minus / (sm_tr + 1e-12)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    return (
        adx.to_numpy(dtype=np.float64, copy=True),
        plus_di.to_numpy(dtype=np.float64, copy=True),
        minus_di.to_numpy(dtype=np.float64, copy=True),
        (plus_di - minus_di).to_numpy(dtype=np.float64, copy=True),
    )


def _compute_session_tpo_profile(lows: np.ndarray, highs: np.ndarray, n_bins: int = 40) -> Tuple[float, float, float]:
    """Steidlmayer/CBOT 70% TPO Value Area (POC, VAH, VAL) from M15 [low, high]."""
    s_lo = float(np.min(lows))
    s_hi = float(np.max(highs))
    if not (math.isfinite(s_lo) and math.isfinite(s_hi)) or s_hi <= s_lo + 1e-12:
        mid = 0.5 * (s_lo + s_hi) if math.isfinite(s_lo) else float("nan")
        return mid, mid, mid

    step = (s_hi - s_lo) / float(n_bins)
    counts = np.zeros(n_bins, dtype=np.int64)
    b0 = np.clip(np.floor((lows - s_lo) / step).astype(np.int64), 0, n_bins - 1)
    b1 = np.clip(np.floor((highs - s_lo) / step).astype(np.int64), 0, n_bins - 1)
    for i0, i1 in zip(b0, b1):
        counts[i0 : i1 + 1] += 1

    max_cnt = int(np.max(counts))
    if max_cnt <= 0:
        mid = 0.5 * (s_lo + s_hi)
        return mid, s_hi, s_lo

    top_bins = np.where(counts == max_cnt)[0]
    mid_bin = 0.5 * (n_bins - 1)
    poc_idx = int(top_bins[np.argmin(np.abs(top_bins - mid_bin))])
    poc_px = s_lo + (poc_idx + 0.5) * step

    target = 0.70 * float(np.sum(counts))
    lo_i = poc_idx
    hi_i = poc_idx
    acc = float(counts[poc_idx])
    while acc < target and (lo_i > 0 or hi_i < n_bins - 1):
        left_c = float(counts[lo_i - 1]) if lo_i > 0 else -1.0
        right_c = float(counts[hi_i + 1]) if hi_i < n_bins - 1 else -1.0
        if right_c > left_c:
            hi_i += 1
            acc += right_c
        elif left_c > right_c:
            lo_i -= 1
            acc += left_c
        else:
            if lo_i > 0:
                lo_i -= 1
                acc += float(counts[lo_i])
            if hi_i < n_bins - 1 and acc < target:
                hi_i += 1
                acc += float(counts[hi_i])

    val_px = s_lo + float(lo_i) * step
    vah_px = s_lo + float(hi_i + 1) * step
    return float(poc_px), float(vah_px), float(val_px)


def _nearest_below_above_dist(
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    day_idx_arr: np.ndarray,
    pool_by_day: List[np.ndarray],
    mode: str,
) -> np.ndarray:
    n = len(close_arr)
    out = np.full(n, np.inf, dtype=np.float64)
    for i in range(n):
        atr_v = atr_arr[i]
        if not math.isfinite(atr_v) or atr_v <= 1e-12:
            continue
        c_v = close_arr[i]
        pool = pool_by_day[int(day_idx_arr[i])]
        if len(pool) == 0:
            continue
        if mode == "sup":
            sub = pool[pool <= c_v]
            if len(sub) > 0:
                out[i] = float(c_v - np.max(sub)) / atr_v
        elif mode == "res":
            sub = pool[pool >= c_v]
            if len(sub) > 0:
                out[i] = float(np.min(sub) - c_v) / atr_v
        elif mode == "abs":
            out[i] = float(np.min(np.abs(c_v - pool))) / atr_v
    return out


def _add_causal_daily_weekly_sr(df: pd.DataFrame, atr_col: str) -> pd.DataFrame:
    """
    Strictly causal D1/W1/M1 highs/lows (shifted by 1 completed period),
    confirmed D1 k=2 pivots (active j+3, trailing 90d),
    confirmed W1 k=1 pivots (active w+2, trailing 52w),
    multi-touch clusters, ATR distances, and liquidity sweep flags.
    """
    d1 = (
        df.groupby("sess_date", sort=True)
        .agg(
            d_open=("open", "first"),
            d_high=("high", "max"),
            d_low=("low", "min"),
            d_close=("close", "last"),
            iso_week=("iso_week_key", "first"),
            ym_key=("ym_key", "first"),
        )
        .reset_index()
        .sort_values("sess_date")
        .reset_index(drop=True)
    )
    w1 = (
        df.groupby("iso_week_key", sort=True)
        .agg(w_high=("high", "max"), w_low=("low", "min"))
        .reset_index()
        .sort_values("iso_week_key")
        .reset_index(drop=True)
    )
    m1 = (
        df.groupby("ym_key", sort=True)
        .agg(m_high=("high", "max"), m_low=("low", "min"))
        .reset_index()
        .sort_values("ym_key")
        .reset_index(drop=True)
    )

    d_prev_c = d1["d_close"].shift(1)
    d_tr = pd.concat(
        [d1["d_high"] - d1["d_low"], (d1["d_high"] - d_prev_c).abs(), (d1["d_low"] - d_prev_c).abs()],
        axis=1,
    ).max(axis=1)
    d1["d1_atr14_prev"] = d_tr.rolling(14, min_periods=5).mean().shift(1)
    d1["prev_d_lo"] = d1["d_low"].shift(1)
    d1["prev_d_hi"] = d1["d_high"].shift(1)
    d1["prev_d_close"] = d1["d_close"].shift(1)
    d1["roll_20d_lo"] = d1["d_low"].shift(1).rolling(20, min_periods=5).min()
    d1["roll_20d_hi"] = d1["d_high"].shift(1).rolling(20, min_periods=5).max()

    w1["prev_w_lo"] = w1["w_low"].shift(1)
    w1["prev_w_hi"] = w1["w_high"].shift(1)
    m1["prev_m_lo"] = m1["m_low"].shift(1)
    m1["prev_m_hi"] = m1["m_high"].shift(1)

    d_map_idx = {sd: idx for idx, sd in enumerate(d1["sess_date"].tolist())}
    w_map_idx = {int(wk): idx for idx, wk in enumerate(w1["iso_week_key"].tolist())}

    d_hi_arr = d1["d_high"].to_numpy(dtype=np.float64, copy=True)
    d_lo_arr = d1["d_low"].to_numpy(dtype=np.float64, copy=True)
    d_atr_prev_arr = d1["d1_atr14_prev"].to_numpy(dtype=np.float64, copy=True)
    w_hi_arr = w1["w_high"].to_numpy(dtype=np.float64, copy=True)
    w_lo_arr = w1["w_low"].to_numpy(dtype=np.float64, copy=True)
    n_d = len(d1)
    n_w = len(w1)

    # Confirmed D1 k=2 (5-bar) pivots active strictly at day j+3
    d1_sup_pivs: List[Tuple[int, int, float]] = []
    d1_res_pivs: List[Tuple[int, int, float]] = []
    for j in range(2, max(2, n_d - 2)):
        win_lo = d_lo_arr[j - 2 : j + 3]
        win_hi = d_hi_arr[j - 2 : j + 3]
        if d_lo_arr[j] <= float(np.min(win_lo)) and d_lo_arr[j] < float(np.max(win_lo)):
            d1_sup_pivs.append((j + 3, j, float(d_lo_arr[j])))
        if d_hi_arr[j] >= float(np.max(win_hi)) and d_hi_arr[j] > float(np.min(win_hi)):
            d1_res_pivs.append((j + 3, j, float(d_hi_arr[j])))

    w_low_occ_d: Dict[int, int] = {}
    w_high_occ_d: Dict[int, int] = {}
    for w_i, wk in enumerate(w1["iso_week_key"].tolist()):
        rows_w = d1.index[d1["iso_week"] == wk].to_numpy()
        if len(rows_w) > 0:
            w_low_occ_d[w_i] = int(rows_w[int(np.argmin(d_lo_arr[rows_w]))])
            w_high_occ_d[w_i] = int(rows_w[int(np.argmax(d_hi_arr[rows_w]))])

    # Confirmed W1 k=1 (3-bar) pivots active strictly at week w+2
    w1_sup_pivs: List[Tuple[int, int, int, float]] = []
    w1_res_pivs: List[Tuple[int, int, int, float]] = []
    for w_i in range(1, max(1, n_w - 1)):
        win_lo = w_lo_arr[w_i - 1 : w_i + 2]
        win_hi = w_hi_arr[w_i - 1 : w_i + 2]
        if w_lo_arr[w_i] <= float(np.min(win_lo)) and w_lo_arr[w_i] < float(np.max(win_lo)):
            w1_sup_pivs.append((w_i + 2, w_i, w_low_occ_d.get(w_i, 0), float(w_lo_arr[w_i])))
        if w_hi_arr[w_i] >= float(np.max(win_hi)) and w_hi_arr[w_i] > float(np.min(win_hi)):
            w1_res_pivs.append((w_i + 2, w_i, w_high_occ_d.get(w_i, 0), float(w_hi_arr[w_i])))

    d_w_idx_arr = np.array([w_map_idx[int(wk)] for wk in d1["iso_week"].tolist()], dtype=np.int64)
    empty_arr = np.empty(0, dtype=np.float64)

    def _multitouch_filter(items: List[Tuple[int, float]], band: float) -> np.ndarray:
        if len(items) < 2 or not math.isfinite(band) or band <= 1e-12:
            return empty_arr
        occ_arr = np.array([it[0] for it in items], dtype=np.int64)
        px_arr = np.array([it[1] for it in items], dtype=np.float64)
        diff_px = np.abs(px_arr[:, None] - px_arr[None, :]) <= band
        diff_t = np.abs(occ_arr[:, None] - occ_arr[None, :]) >= 5
        keep = (diff_px & diff_t).any(axis=1)
        return px_arr[keep] if keep.any() else empty_arr

    pool_d1_sup: List[np.ndarray] = []
    pool_d1_res: List[np.ndarray] = []
    pool_w1_sup: List[np.ndarray] = []
    pool_w1_res: List[np.ndarray] = []
    pool_dw_sup: List[np.ndarray] = []
    pool_dw_res: List[np.ndarray] = []
    pool_mt_sup: List[np.ndarray] = []
    pool_mt_res: List[np.ndarray] = []

    for d_i in range(n_d):
        w_i = int(d_w_idx_arr[d_i])
        min_d = d_i - 90
        min_w = w_i - 52

        act_d_s = [(occ, px) for av, occ, px in d1_sup_pivs if av <= d_i and occ >= min_d]
        act_d_r = [(occ, px) for av, occ, px in d1_res_pivs if av <= d_i and occ >= min_d]
        act_w_s = [(occ_d, px) for av_w, occ_w, occ_d, px in w1_sup_pivs if av_w <= w_i and occ_w >= min_w]
        act_w_r = [(occ_d, px) for av_w, occ_w, occ_d, px in w1_res_pivs if av_w <= w_i and occ_w >= min_w]

        arr_ds = np.array([px for _, px in act_d_s], dtype=np.float64) if act_d_s else empty_arr
        arr_dr = np.array([px for _, px in act_d_r], dtype=np.float64) if act_d_r else empty_arr
        arr_ws = np.array([px for _, px in act_w_s], dtype=np.float64) if act_w_s else empty_arr
        arr_wr = np.array([px for _, px in act_w_r], dtype=np.float64) if act_w_r else empty_arr

        all_s = act_d_s + act_w_s
        all_r = act_d_r + act_w_r
        arr_dws = np.array([px for _, px in all_s], dtype=np.float64) if all_s else empty_arr
        arr_dwr = np.array([px for _, px in all_r], dtype=np.float64) if all_r else empty_arr

        band = 0.50 * d_atr_prev_arr[d_i] if math.isfinite(d_atr_prev_arr[d_i]) else float("nan")
        arr_mts = _multitouch_filter(all_s, band)
        arr_mtr = _multitouch_filter(all_r, band)

        pool_d1_sup.append(arr_ds)
        pool_d1_res.append(arr_dr)
        pool_w1_sup.append(arr_ws)
        pool_w1_res.append(arr_wr)
        pool_dw_sup.append(arr_dws)
        pool_dw_res.append(arr_dwr)
        pool_mt_sup.append(arr_mts)
        pool_mt_res.append(arr_mtr)

    df = (
        df.merge(w1[["iso_week_key", "prev_w_lo", "prev_w_hi"]], on="iso_week_key", how="left")
        .merge(m1[["ym_key", "prev_m_lo", "prev_m_hi"]], on="ym_key", how="left")
        .merge(d1[["sess_date", "prev_d_lo", "prev_d_hi", "prev_d_close", "d1_atr14_prev", "roll_20d_lo", "roll_20d_hi"]], on="sess_date", how="left")
    )

    c_arr = df["close"].to_numpy(dtype=np.float64, copy=True)
    h_arr = df["high"].to_numpy(dtype=np.float64, copy=True)
    l_arr = df["low"].to_numpy(dtype=np.float64, copy=True)
    atr_arr = df[atr_col].to_numpy(dtype=np.float64, copy=True)
    day_idx_h1 = np.array([d_map_idx[sd] for sd in df["sess_date"].tolist()], dtype=np.int64)

    pw_lo = df["prev_w_lo"].to_numpy(dtype=np.float64, copy=True)
    pw_hi = df["prev_w_hi"].to_numpy(dtype=np.float64, copy=True)
    pm_lo = df["prev_m_lo"].to_numpy(dtype=np.float64, copy=True)
    pm_hi = df["prev_m_hi"].to_numpy(dtype=np.float64, copy=True)
    pd_lo = df["prev_d_lo"].to_numpy(dtype=np.float64, copy=True)
    pd_hi = df["prev_d_hi"].to_numpy(dtype=np.float64, copy=True)

    valid_atr = np.isfinite(atr_arr) & (atr_arr > 1e-12)
    safe_atr = np.where(valid_atr, atr_arr, 1.0)

    sr_cols: Dict[str, np.ndarray] = {}
    sr_cols["dist_pd_lo_atr"] = np.where(valid_atr & np.isfinite(pd_lo), (c_arr - pd_lo) / safe_atr, np.nan)
    sr_cols["dist_pd_hi_atr"] = np.where(valid_atr & np.isfinite(pd_hi), (pd_hi - c_arr) / safe_atr, np.nan)
    sr_cols["dist_sup_pw_atr"] = np.where(valid_atr & np.isfinite(pw_lo) & (c_arr >= pw_lo), (c_arr - pw_lo) / safe_atr, np.inf)
    sr_cols["dist_res_pw_atr"] = np.where(valid_atr & np.isfinite(pw_hi) & (c_arr <= pw_hi), (pw_hi - c_arr) / safe_atr, np.inf)

    d_pm_sup = np.where(valid_atr & np.isfinite(pm_lo) & (c_arr >= pm_lo), (c_arr - pm_lo) / safe_atr, np.inf)
    d_pm_res = np.where(valid_atr & np.isfinite(pm_hi) & (c_arr <= pm_hi), (pm_hi - c_arr) / safe_atr, np.inf)
    sr_cols["dist_sup_pwpm_atr"] = np.minimum(sr_cols["dist_sup_pw_atr"], d_pm_sup)
    sr_cols["dist_res_pwpm_atr"] = np.minimum(sr_cols["dist_res_pw_atr"], d_pm_res)

    sr_cols["dist_sup_d1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_d1_sup, "sup")
    sr_cols["dist_res_d1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_d1_res, "res")
    sr_cols["dist_sup_w1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_w1_sup, "sup")
    sr_cols["dist_res_w1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_w1_res, "res")
    sr_cols["dist_sup_dw_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_sup, "sup")
    sr_cols["dist_res_dw_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_res, "res")
    sr_cols["dist_sup_mt_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_mt_sup, "sup")
    sr_cols["dist_res_mt_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_mt_res, "res")
    sr_cols["abs_dist_dw_sup_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_sup, "abs")
    sr_cols["abs_dist_dw_res_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_res, "abs")

    # Liquidity sweep flags (wick pierces prior completed extreme & closes back inside)
    sw_pd_hi = (np.isfinite(pd_hi) & (h_arr > pd_hi) & (c_arr < pd_hi)).astype(np.int8)
    sw_pd_lo = (np.isfinite(pd_lo) & (l_arr < pd_lo) & (c_arr > pd_lo)).astype(np.int8)
    sr_cols["sweep_pd_hi"] = sw_pd_hi
    sr_cols["sweep_pd_lo"] = sw_pd_lo
    sr_cols["sweep_pw_hi"] = (np.isfinite(pw_hi) & (h_arr > pw_hi) & (c_arr < pw_hi)).astype(np.int8)
    sr_cols["sweep_pw_lo"] = (np.isfinite(pw_lo) & (l_arr < pw_lo) & (c_arr > pw_lo)).astype(np.int8)
    sr_cols["sweep_pd_hi_3b"] = (pd.Series(sw_pd_hi).rolling(3, min_periods=1).max() > 0).to_numpy(dtype=np.int8)
    sr_cols["sweep_pd_lo_3b"] = (pd.Series(sw_pd_lo).rolling(3, min_periods=1).max() > 0).to_numpy(dtype=np.int8)

    # Causal Asian Box (00:00-06:59 UTC) sweep during London/NY (>= 07:00 UTC)
    utc_date = df["time"].dt.strftime("%Y-%m-%d")
    utc_hr = df["time"].dt.hour
    in_asia = utc_hr < 7
    a_hi = pd.Series(h_arr).where(in_asia).groupby(utc_date, sort=False).cummax().groupby(utc_date, sort=False).ffill().to_numpy(dtype=np.float64, copy=True)
    a_lo = pd.Series(l_arr).where(in_asia).groupby(utc_date, sort=False).cummin().groupby(utc_date, sort=False).ffill().to_numpy(dtype=np.float64, copy=True)
    sr_cols["asian_hi"] = a_hi
    sr_cols["asian_lo"] = a_lo
    sr_cols["asian_rng_atr"] = np.where(valid_atr & np.isfinite(a_hi) & np.isfinite(a_lo), (a_hi - a_lo) / safe_atr, np.nan)
    post_asia = utc_hr.to_numpy(dtype=np.int32, copy=True) >= 7
    sw_as_hi = (post_asia & np.isfinite(a_hi) & (h_arr > a_hi) & (c_arr < a_hi)).astype(np.int8)
    sw_as_lo = (post_asia & np.isfinite(a_lo) & (l_arr < a_lo) & (c_arr > a_lo)).astype(np.int8)
    sr_cols["sweep_asian_hi"] = sw_as_hi
    sr_cols["sweep_asian_lo"] = sw_as_lo
    sr_cols["sweep_asian_hi_3b"] = (pd.Series(sw_as_hi).rolling(3, min_periods=1).max() > 0).to_numpy(dtype=np.int8)
    sr_cols["sweep_asian_lo_3b"] = (pd.Series(sw_as_lo).rolling(3, min_periods=1).max() > 0).to_numpy(dtype=np.int8)

    return pd.concat([df, pd.DataFrame(sr_cols, index=df.index)], axis=1)


def build_pair_features(
    sym: str,
    timeframe: str = "H1",
    end_utc: pd.Timestamp | str | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> pd.DataFrame:
    """
    Build strictly causal feature table for `sym` on `timeframe` (`M15`, `H1`, `H4`, `D1`).
    Filters ALL input frames strictly `time < end_utc` (`avail_time < end_utc`) BEFORE
    computing ANY indicator, rolling window, z-score, S/R, TPO, beta, or merge.
    """
    sym_u = sym.upper()
    tf_u = timeframe.upper()
    if sym_u not in PAIRS:
        raise ValueError(f"Unsupported symbol `{sym}`; expected one of {PAIRS}")
    if tf_u not in {"M15", "H1", "H4", "D1"}:
        raise ValueError(f"Unsupported timeframe `{timeframe}`; expected M15/H1/H4/D1")

    data_path = Path(data_dir)
    end_ts = _parse_end_utc(end_utc)

    # 1. Load target bars strictly < end_ts BEFORE ANY indicator computation
    df = _load_causal_parquet(data_path / f"{sym_u}_{tf_u}.parquet", time_col="time", end_ts=end_ts)
    if df.empty:
        raise ValueError(f"{sym_u}_{tf_u}.parquet is empty after cutoff {end_ts}")

    # Load M15 strictly < end_ts for exact TPO & M15 CLV*vol delta aggregation
    m15 = _load_causal_parquet(data_path / f"{sym_u}_M15.parquet", time_col="time", end_ts=end_ts)

    # Calendar & session metadata (NY 17:00 rollover defines sess_date)
    ts_utc = pd.to_datetime(df["time"], utc=True)
    ny_ts = ts_utc.dt.tz_convert(NY_TZ)
    ny7_ts = ny_ts + pd.Timedelta(hours=7)
    df["utc_hr"] = ts_utc.dt.hour.astype(np.int32)
    df["utc_wd"] = ts_utc.dt.weekday.astype(np.int32)
    df["ny_date"] = ny_ts.dt.strftime("%Y-%m-%d")
    df["ny_hr"] = ny_ts.dt.hour.astype(np.int32)
    df["ny_wd"] = ny_ts.dt.weekday.astype(np.int32)
    df["sess_date"] = ny7_ts.dt.strftime("%Y-%m-%d")
    sess_dt = pd.to_datetime(df["sess_date"])
    iso = sess_dt.dt.isocalendar()
    df["iso_week_key"] = (iso.year.astype(np.int64) * 100 + iso.week.astype(np.int64))
    df["ym_key"] = df["sess_date"].str.slice(0, 7)

    # Session & GEMINI.md operational flags
    df["is_asia"] = ((df["utc_hr"] >= 0) & (df["utc_hr"] < 7)).astype(np.int8)
    df["is_london_core"] = ((df["utc_hr"] >= 7) & (df["utc_hr"] < 13)).astype(np.int8)
    df["is_ny_core"] = ((df["utc_hr"] >= 13) & (df["utc_hr"] < 20)).astype(np.int8)
    df["is_rollover_hour"] = (df["utc_hr"] == 21).astype(np.int8)
    df["is_sunday_blackout"] = (df["utc_wd"] == 6).astype(np.int8)
    df["is_fri_liq"] = ((df["ny_wd"] == 4) & (df["ny_hr"] >= 15)).astype(np.int8)

    o = df["open"].to_numpy(dtype=np.float64, copy=True)
    h = df["high"].to_numpy(dtype=np.float64, copy=True)
    l = df["low"].to_numpy(dtype=np.float64, copy=True)
    c = df["close"].to_numpy(dtype=np.float64, copy=True)
    v = np.maximum(df["volume"].to_numpy(dtype=np.float64, copy=True), 1.0)
    log_c = np.log(np.maximum(c, 1e-12))

    # 2. Volatility & ATR14 / ATR100
    tr = _compute_true_range(h, l, c)
    tr_s = pd.Series(tr)
    atr14 = tr_s.rolling(14, min_periods=14).mean().to_numpy(dtype=np.float64, copy=True)
    atr20 = tr_s.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64, copy=True)
    atr100 = tr_s.rolling(100, min_periods=50).mean().to_numpy(dtype=np.float64, copy=True)
    df["atr14"] = atr14
    df["atr20"] = atr20
    df["atr100"] = atr100
    df["atr14_pct"] = atr14 / np.maximum(c, 1e-12)
    df["atr_ratio_14_100"] = atr14 / (atr100 + 1e-12)

    # 3. Returns & Vol-Normalized Kinematics
    r1 = pd.Series(log_c).diff(1)
    df["ret_1"] = r1.to_numpy(dtype=np.float64, copy=True)
    r_vol_140 = r1.rolling(140, min_periods=35).std()
    for lbl, k in [("1b", 1), ("4b", 4), ("12b", 12), ("24b", 24), ("72b", 72), ("120b", 120)]:
        rk = pd.Series(log_c) - pd.Series(log_c).shift(k)
        df[f"ret_{lbl}"] = rk.to_numpy(dtype=np.float64, copy=True)
        df[f"ret_{lbl}_z"] = (rk / (r_vol_140 * math.sqrt(float(k)) + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    # 4. Regime Detectors: VR(4h, 12h, 24h) over 480h, ER_20, CHOP_14, ADX_14, OU Half-Life
    bars_per_hr = {"M15": 4, "H1": 1}[tf_u] if tf_u in {"M15", "H1"} else None
    if bars_per_hr is not None:
        win_vr = 480 * bars_per_hr
        q4, q12, q24 = 4 * bars_per_hr, 12 * bars_per_hr, 24 * bars_per_hr
    elif tf_u == "H4":
        win_vr, q4, q12, q24 = 120, 1, 3, 6
    else:  # D1
        win_vr, q4, q12, q24 = 120, 2, 5, 10

    var_1 = r1.rolling(win_vr, min_periods=max(60, win_vr // 4)).var()
    for name_q, q_bars in [("vr_4h", q4), ("vr_12h", q12), ("vr_24h", q24)]:
        if q_bars <= 1:
            df[name_q] = 1.0
        else:
            rq = pd.Series(log_c) - pd.Series(log_c).shift(q_bars)
            vq = rq.rolling(win_vr, min_periods=max(60, win_vr // 4)).var()
            df[name_q] = (vq / (float(q_bars) * var_1 + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    # Efficiency Ratio (20 & 60)
    cs = pd.Series(c)
    for n_er in [20, 60]:
        dir_er = (cs - cs.shift(n_er)).abs()
        vol_er = cs.diff(1).abs().rolling(n_er, min_periods=n_er).sum()
        df[f"er_{n_er}"] = (dir_er / (vol_er + 1e-12)).clip(0.0, 1.0).to_numpy(dtype=np.float64, copy=True)

    # Choppiness Index (14 & 42)
    hs = pd.Series(h)
    ls = pd.Series(l)
    for n_ch in [14, 42]:
        sum_tr = tr_s.rolling(n_ch, min_periods=n_ch).sum()
        hh = hs.rolling(n_ch, min_periods=n_ch).max()
        ll = ls.rolling(n_ch, min_periods=n_ch).min()
        ratio_ch = np.maximum(sum_tr / np.maximum(hh - ll, 1e-12), 1.0)
        df[f"chop_{n_ch}"] = (100.0 * np.log10(ratio_ch) / math.log10(float(n_ch))).clip(0.0, 100.0).to_numpy(dtype=np.float64, copy=True)

    # Wilder ADX(14) + RSI(14)
    adx14, pdi14, mdi14, di_diff14 = _compute_adx_arrays(h, l, c, n=14)
    df["adx_14"] = adx14
    df["plus_di_14"] = pdi14
    df["minus_di_14"] = mdi14
    df["di_diff_14"] = di_diff14
    df["d_adx_14"] = pd.Series(adx14).diff(4).to_numpy(dtype=np.float64, copy=True)

    delta_c = cs.diff(1)
    gain = delta_c.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    loss = (-delta_c.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = gain / (loss + 1e-12)
    df["rsi_14"] = (100.0 - 100.0 / (1.0 + rs)).to_numpy(dtype=np.float64, copy=True)

    # Rolling AR(1) & Ornstein-Uhlenbeck Half-Life Proxy (dx = a + b * x_{t-1})
    x_s = pd.Series(log_c)
    dx_s = x_s.diff(1)
    x_lag = x_s.shift(1)
    win_ou = 240
    mp_ou = 80
    mx = x_lag.rolling(win_ou, min_periods=mp_ou).mean()
    mdx = dx_s.rolling(win_ou, min_periods=mp_ou).mean()
    cov_ou = (dx_s * x_lag).rolling(win_ou, min_periods=mp_ou).mean() - mdx * mx
    var_x = (x_lag * x_lag).rolling(win_ou, min_periods=mp_ou).mean() - mx * mx
    b_ou = (cov_ou / (var_x + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    phi_ou = np.clip(1.0 + b_ou, 1e-4, 1.5)
    hl_ou = np.where(b_ou < -1e-4, np.minimum(-math.log(2.0) / np.log(np.minimum(phi_ou, 0.9999)), 500.0), 500.0)
    df["ou_beta_240"] = b_ou
    df["ou_halflife_240"] = np.where(np.isfinite(b_ou), hl_ou, np.nan)
    x_sd = x_s.rolling(win_ou, min_periods=mp_ou).std()
    df["ou_z_240"] = ((x_s - x_s.rolling(win_ou, min_periods=mp_ou).mean()) / (x_sd + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    df["ar1_ret_120"] = r1.rolling(120, min_periods=40).corr(r1.shift(1)).to_numpy(dtype=np.float64, copy=True)

    # 5. Channels: Shifted Donchian 20/40/80, Keltner, Bollinger 20/32
    for n_dc in [20, 40, 80]:
        dc_hi = hs.shift(1).rolling(n_dc, min_periods=n_dc).max()
        dc_lo = ls.shift(1).rolling(n_dc, min_periods=n_dc).min()
        df[f"donch_{n_dc}_hi"] = dc_hi.to_numpy(dtype=np.float64, copy=True)
        df[f"donch_{n_dc}_lo"] = dc_lo.to_numpy(dtype=np.float64, copy=True)
        df[f"donch_{n_dc}_pos"] = ((cs - dc_lo) / np.maximum(dc_hi - dc_lo, 1e-12)).to_numpy(dtype=np.float64, copy=True)

    ema20 = cs.ewm(span=20, adjust=False, min_periods=20).mean()
    kc_hi = ema20 + 2.0 * pd.Series(atr20)
    kc_lo = ema20 - 2.0 * pd.Series(atr20)
    df["kc_mid"] = ema20.to_numpy(dtype=np.float64, copy=True)
    df["kc_hi"] = kc_hi.to_numpy(dtype=np.float64, copy=True)
    df["kc_lo"] = kc_lo.to_numpy(dtype=np.float64, copy=True)
    df["kc_z"] = ((cs - ema20) / (pd.Series(atr20) + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    for n_bb in [20, 32]:
        ma_b = cs.rolling(n_bb, min_periods=n_bb).mean()
        sd_b = cs.rolling(n_bb, min_periods=n_bb).std()
        bw_b = (4.0 * sd_b) / (ma_b + 1e-12)
        df[f"bb{n_bb}_z"] = ((cs - ma_b) / (sd_b + 1e-12)).to_numpy(dtype=np.float64, copy=True)
        df[f"bb{n_bb}_width"] = bw_b.to_numpy(dtype=np.float64, copy=True)
        bw_mu = bw_b.rolling(140, min_periods=35).mean()
        bw_sd = bw_b.rolling(140, min_periods=35).std()
        df[f"bb{n_bb}_width_z"] = ((bw_b - bw_mu) / (bw_sd + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    # 6. Tick-Volume, Microstructure, Daily/Weekly VWAP & M15-derived TPO Profile
    o_m = m15["open"].to_numpy(dtype=np.float64, copy=True)
    h_m = m15["high"].to_numpy(dtype=np.float64, copy=True)
    l_m = m15["low"].to_numpy(dtype=np.float64, copy=True)
    c_m = m15["close"].to_numpy(dtype=np.float64, copy=True)
    v_m = np.maximum(m15["volume"].to_numpy(dtype=np.float64, copy=True), 1.0)
    tp_m = (h_m + l_m + c_m) / 3.0
    rng_m = h_m - l_m
    clv_m = np.where(rng_m > 1e-12, (2.0 * c_m - h_m - l_m) / np.maximum(rng_m, 1e-12), 0.0)
    m15["tpv"] = tp_m * v_m
    m15["bar_delta"] = clv_m * v_m
    m15["vol_m15"] = v_m

    m15_ny7 = pd.to_datetime(m15["time"], utc=True).dt.tz_convert(NY_TZ) + pd.Timedelta(hours=7)
    m15["sess_date"] = m15_ny7.dt.strftime("%Y-%m-%d")
    m15_iso = pd.to_datetime(m15["sess_date"]).dt.isocalendar()
    m15["iso_week_key"] = (m15_iso.year.astype(np.int64) * 100 + m15_iso.week.astype(np.int64))

    # Prior-Day and Prior-Week TPO Value Area strictly shifted by 1 completed period
    d_prof_rows = []
    for sd, grp in m15.groupby("sess_date", sort=True):
        poc, vah, val = _compute_session_tpo_profile(
            grp["low"].to_numpy(dtype=np.float64, copy=True),
            grp["high"].to_numpy(dtype=np.float64, copy=True),
        )
        d_prof_rows.append({"sess_date": sd, "poc": poc, "vah": vah, "val": val})
    d_prof = pd.DataFrame(d_prof_rows).sort_values("sess_date").reset_index(drop=True)
    d_prof["prev_d_poc"] = d_prof["poc"].shift(1)
    d_prof["prev_d_vah"] = d_prof["vah"].shift(1)
    d_prof["prev_d_val"] = d_prof["val"].shift(1)

    w_prof_rows = []
    for wk, grp in m15.groupby("iso_week_key", sort=True):
        poc, vah, val = _compute_session_tpo_profile(
            grp["low"].to_numpy(dtype=np.float64, copy=True),
            grp["high"].to_numpy(dtype=np.float64, copy=True),
        )
        w_prof_rows.append({"iso_week_key": wk, "poc": poc, "vah": vah, "val": val})
    w_prof = pd.DataFrame(w_prof_rows).sort_values("iso_week_key").reset_index(drop=True)
    w_prof["prev_w_poc"] = w_prof["poc"].shift(1)
    w_prof["prev_w_vah"] = w_prof["vah"].shift(1)
    w_prof["prev_w_val"] = w_prof["val"].shift(1)

    df = df.merge(d_prof[["sess_date", "prev_d_poc", "prev_d_vah", "prev_d_val"]], on="sess_date", how="left")
    df = df.merge(w_prof[["iso_week_key", "prev_w_poc", "prev_w_vah", "prev_w_val"]], on="iso_week_key", how="left")

    df["dist_prev_d_poc_atr"] = (c - df["prev_d_poc"].to_numpy(dtype=np.float64, copy=True)) / (atr14 + 1e-12)
    df["dist_prev_w_poc_atr"] = (c - df["prev_w_poc"].to_numpy(dtype=np.float64, copy=True)) / (atr14 + 1e-12)
    df["in_prev_d_va"] = ((c >= df["prev_d_val"]) & (c <= df["prev_d_vah"])).astype(np.int8)
    df["in_prev_w_va"] = ((c >= df["prev_w_val"]) & (c <= df["prev_w_vah"])).astype(np.int8)
    df["tpo_va_pos_d"] = (c - df["prev_d_val"]) / np.maximum(df["prev_d_vah"] - df["prev_d_val"], 1e-12)

    # Bar-aligned M15 delta & TPV aggregation (exact for H1/H4/D1/M15)
    if tf_u == "M15":
        df["_tpv"] = m15["tpv"].to_numpy(dtype=np.float64, copy=True)
        df["bar_delta"] = m15["bar_delta"].to_numpy(dtype=np.float64, copy=True)
    else:
        if tf_u == "H1":
            m15["_bk"] = m15["time"].dt.floor("h")
            m15_agg = m15.groupby("_bk", sort=True).agg(_tpv=("tpv", "sum"), bar_delta=("bar_delta", "sum"), _m15_vol=("vol_m15", "sum")).reset_index().rename(columns={"_bk": "time"})
            df = df.merge(m15_agg, on="time", how="left")
        elif tf_u == "H4":
            m15["_bk"] = m15_ny7.dt.floor("4h").dt.strftime("%Y-%m-%d %H:%M:%S")
            m15_agg = m15.groupby("_bk", sort=True).agg(time=("time", "first"), _tpv=("tpv", "sum"), bar_delta=("bar_delta", "sum")).reset_index(drop=True)
            df = df.merge(m15_agg, on="time", how="left")
        else:  # D1
            m15_agg = m15.groupby("sess_date", sort=True).agg(_tpv=("tpv", "sum"), bar_delta=("bar_delta", "sum")).reset_index()
            df = df.merge(m15_agg, on="sess_date", how="left")
        if "_m15_vol" in df.columns:
            df.drop(columns=["_m15_vol"], inplace=True)

    # Fallback on bar OHLC if any missing sub-bar
    bar_rng = np.maximum(h - l, 1e-12)
    bar_clv = np.where((h - l) > 1e-12, (2.0 * c - h - l) / bar_rng, 0.0)
    bar_tpv_fb = ((h + l + c) / 3.0) * v
    df["_tpv"] = df["_tpv"].fillna(pd.Series(bar_tpv_fb, index=df.index))
    df["bar_delta"] = df["bar_delta"].fillna(pd.Series(bar_clv * v, index=df.index))

    # Daily & Weekly Anchored VWAP (strictly causal cumsum within session/week)
    cum_tpv_d = df.groupby("sess_date", sort=False)["_tpv"].cumsum()
    cum_v_d = df.groupby("sess_date", sort=False)["volume"].cumsum()
    df["d_vwap"] = (cum_tpv_d / np.maximum(cum_v_d, 1.0)).to_numpy(dtype=np.float64, copy=True)

    cum_tpv_w = df.groupby("iso_week_key", sort=False)["_tpv"].cumsum()
    cum_v_w = df.groupby("iso_week_key", sort=False)["volume"].cumsum()
    df["w_vwap"] = (cum_tpv_w / np.maximum(cum_v_w, 1.0)).to_numpy(dtype=np.float64, copy=True)

    df["d_vwap_dist_atr"] = (c - df["d_vwap"].to_numpy(dtype=np.float64, copy=True)) / (atr14 + 1e-12)
    df["w_vwap_dist_atr"] = (c - df["w_vwap"].to_numpy(dtype=np.float64, copy=True)) / (atr14 + 1e-12)
    df["w_vwap_slope"] = (df["w_vwap"] - df["w_vwap"].shift(4)) / (atr14 + 1e-12)
    df.drop(columns=["_tpv"], inplace=True)

    # Microstructure delta & wick ratios
    df["delta_ratio"] = df["bar_delta"].to_numpy(dtype=np.float64, copy=True) / v
    bd_s = df["bar_delta"].astype(np.float64)
    bd_sd = bd_s.rolling(140, min_periods=35).std()
    n_4h = 4 * bars_per_hr if bars_per_hr is not None else (1 if tf_u == "H4" else 1)
    n_24h = 24 * bars_per_hr if bars_per_hr is not None else (6 if tf_u == "H4" else 1)
    df["cvd_4h_z"] = (bd_s.rolling(n_4h, min_periods=n_4h).sum() / (bd_sd * math.sqrt(float(n_4h)) + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    df["cvd_24h_z"] = (bd_s.rolling(n_24h, min_periods=max(1, n_24h // 2)).sum() / (bd_sd * math.sqrt(float(n_24h)) + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    vs = pd.Series(v)
    df["vol_ratio_24"] = (vs / (vs.rolling(24, min_periods=6).mean() + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    df["vol_ratio_120"] = (vs / (vs.rolling(120, min_periods=24).mean() + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / bar_rng
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / bar_rng
    df["wick_imb"] = df["lower_wick_ratio"] - df["upper_wick_ratio"]
    df["body_ratio"] = (c - o) / bar_rng
    df = df.copy()

    # 7. Causal Daily & Weekly Support/Resistance & Liquidity Sweeps
    df = _add_causal_daily_weekly_sr(df, atr_col="atr14").copy()

    # 8. Cross-USD DXY Beta & Orthogonalized Pair Residual (Leave-One-Out USD Basket)
    peer_rets: List[pd.Series] = []
    for p_sym in PAIRS:
        if p_sym == sym_u:
            continue
        p_df = _load_causal_parquet(data_path / f"{p_sym}_{tf_u}.parquet", time_col="time", end_ts=end_ts)[["time", "close"]].rename(
            columns={"close": f"_c_{p_sym}"}
        )
        m_peer = pd.merge_asof(df[["time"]], p_df, on="time", direction="backward")
        pc = pd.Series(np.log(np.maximum(m_peer[f"_c_{p_sym}"].to_numpy(dtype=np.float64, copy=True), 1e-12)))
        peer_rets.append(USD_SIGN[p_sym] * pc.diff(1))

    r_usd_ex = pd.concat(peer_rets, axis=1).mean(axis=1)
    # Pair return in USD-signed direction for beta sign interpretability, and raw pair residual
    r_pair_raw = r1
    # Beta of r_pair_raw on r_usd_ex fit strictly on [t-140 .. t-1] via shift(1)
    win_b = 140
    mp_b = 40
    mu_p = r_pair_raw.rolling(win_b, min_periods=mp_b).mean()
    mu_u = r_usd_ex.rolling(win_b, min_periods=mp_b).mean()
    cov_pu = (r_pair_raw * r_usd_ex).rolling(win_b, min_periods=mp_b).mean() - mu_p * mu_u
    var_u = (r_usd_ex * r_usd_ex).rolling(win_b, min_periods=mp_b).mean() - mu_u * mu_u
    beta_prev = (cov_pu / (var_u + 1e-12)).shift(1).clip(-3.0, 3.0)

    df["r_usd_ex_sym"] = r_usd_ex.to_numpy(dtype=np.float64, copy=True)
    df["usd_beta_140"] = beta_prev.to_numpy(dtype=np.float64, copy=True)
    df["usd_corr_140"] = r_pair_raw.rolling(win_b, min_periods=mp_b).corr(r_usd_ex).to_numpy(dtype=np.float64, copy=True)

    pair_orth = r_pair_raw - beta_prev * r_usd_ex
    orth_sd = pair_orth.rolling(win_b, min_periods=mp_b).std()
    df["pair_orth_resid_1b"] = pair_orth.to_numpy(dtype=np.float64, copy=True)
    df["pair_resid_1b_z"] = (pair_orth / (orth_sd + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    df["pair_resid_4b_z"] = (pair_orth.rolling(n_4h, min_periods=n_4h).sum() / (orth_sd * math.sqrt(float(n_4h)) + 1e-12)).to_numpy(dtype=np.float64, copy=True)
    df["pair_resid_z"] = (pair_orth.rolling(n_24h, min_periods=max(1, n_24h // 2)).sum() / (orth_sd * math.sqrt(float(n_24h)) + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    # Full 4-pair USD basket 24h z-score
    r_usd_all = (USD_SIGN[sym_u] * r_pair_raw + 3.0 * r_usd_ex) / 4.0
    usd_all_sd = r_usd_all.rolling(win_b, min_periods=mp_b).std()
    df["usd_basket_24b_z"] = (r_usd_all.rolling(n_24h, min_periods=max(1, n_24h // 2)).sum() / (usd_all_sd * math.sqrt(float(n_24h)) + 1e-12)).to_numpy(dtype=np.float64, copy=True)

    # 9. Backward-Merged Macro, EIA Inventory & CFTC COT (strictly avail_time < end_ts)
    exog_path = data_path / "usd_macro_inventory_cot_2014_2026.parquet"
    if exog_path.exists():
        exog = _load_causal_parquet(exog_path, time_col="avail_time", end_ts=end_ts)
        if not exog.empty:
            ex_sub = exog.rename(columns={"avail_time": "_avail_exog"})
            df = pd.merge_asof(df, ex_sub, left_on="time", right_on="_avail_exog", direction="backward")
            v_ex = df["_avail_exog"].notna()
            assert bool((df.loc[v_ex, "_avail_exog"] <= df.loc[v_ex, "time"]).all()), "Exogenous avail_time lookahead detected!"
            df.drop(columns=["_avail_exog"], inplace=True)

            # Pair-specific convenience mappings
            ccy_map = {"EURUSD": "eur", "GBPUSD": "gbp", "AUDUSD": "aud", "USDCAD": "cad"}
            ccy = ccy_map[sym_u]
            pair_cot_cols = {
                f"pair_cot_{suf}": df[f"cot_{ccy}_{suf}"].to_numpy(dtype=np.float64, copy=True)
                for suf in ["nc_pct", "comm_pct", "idx52", "nc_z52", "comm_z52", "chg4w"]
                if f"cot_{ccy}_{suf}" in df.columns
            }
            if pair_cot_cols:
                df = pd.concat([df, pd.DataFrame(pair_cot_cols, index=df.index)], axis=1)

    df.drop(columns=["iso_week_key", "ym_key"], inplace=True)
    return df.copy().reset_index(drop=True)


def run_causality_audit(data_dir: str | Path = DEFAULT_DATA_DIR) -> Dict[str, float]:
    """
    Truncated causality verification across ALL 4 pairs (`EURUSD, GBPUSD, AUDUSD, USDCAD`):
    Compares `end_utc = 2023-06-30` vs `end_utc = 2024-07-01` across all overlapping rows
    and asserts `max|diff| < 1e-12` on EVERY numeric column.
    """
    t0 = time.time()
    short_cut = "2023-06-30 00:00:00+00:00"
    long_cut = "2024-07-01 00:00:00+00:00"
    print("=" * 100, flush=True)
    print(f"USD FEATURES CAUSALITY AUDIT: end_utc={short_cut} vs {long_cut}", flush=True)
    print("=" * 100, flush=True)

    results: Dict[str, float] = {}
    for sym in PAIRS:
        df_s = build_pair_features(sym, timeframe="H1", end_utc=short_cut, data_dir=data_dir)
        df_l = build_pair_features(sym, timeframe="H1", end_utc=long_cut, data_dir=data_dir)
        df_l_sub = df_l[df_l["time"] < pd.Timestamp(short_cut)].reset_index(drop=True)

        assert len(df_s) == len(df_l_sub), f"{sym}: length mismatch {len(df_s)} != {len(df_l_sub)}"
        assert (df_s["time"] == df_l_sub["time"]).all(), f"{sym}: timestamp mismatch!"

        num_cols = [col for col in df_s.columns if pd.api.types.is_numeric_dtype(df_s[col])]
        max_diff = 0.0
        worst_col = ""
        for col in num_cols:
            a = df_s[col].to_numpy(dtype=np.float64, copy=True)
            b = df_l_sub[col].to_numpy(dtype=np.float64, copy=True)
            nan_a = np.isnan(a)
            nan_b = np.isnan(b)
            if not np.array_equal(nan_a, nan_b):
                raise AssertionError(f"{sym} NaN mask mismatch on `{col}`!")
            # Compare finite values (and verify inf matches inf with same sign)
            inf_a = np.isinf(a)
            inf_b = np.isinf(b)
            if not np.array_equal(inf_a, inf_b) or not np.array_equal(np.sign(a[inf_a]), np.sign(b[inf_b])):
                raise AssertionError(f"{sym} Inf mismatch on `{col}`!")
            fin = np.isfinite(a)
            if fin.any():
                d = float(np.max(np.abs(a[fin] - b[fin])))
                if d > max_diff:
                    max_diff = d
                    worst_col = col
                if d >= 1e-12:
                    raise AssertionError(f"{sym} CAUSALITY FAILURE on `{col}`: max|diff|={d:.3e}")

        results[sym] = max_diff
        print(
            f"  [PASS] {sym:<7}: {len(df_s):6,} bars, {len(num_cols):3d} numeric cols | "
            f"max|diff| = {max_diff:.2e} (worst={worst_col or 'none'})",
            flush=True,
        )

    print(f"\nALL 4 PAIRS CAUSALITY AUDIT PASSED (< 1e-12) in {time.time() - t0:.2f}s.", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Multi-Pair USD Feature Builder & Audit")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--test-causality", action="store_true")
    args = parser.parse_args()

    if args.test_causality:
        run_causality_audit(args.data_dir)
    else:
        for sym in PAIRS:
            t0 = time.time()
            df = build_pair_features(sym, timeframe="H1", data_dir=args.data_dir)
            print(f"{sym} H1 features: {df.shape} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
