r"""
Phase 7 Dev Ablation: Causal Daily & Weekly Support/Resistance Clearance Gates
=============================================================================
Strictly Dev-only (`< 2024-07-01 UTC` firewall, zero Holdout peek) testing whether
objective, zero-lookahead Daily & Weekly Support/Resistance ("don't sell into
support / don't buy into resistance") clearance gates improve the Top 3 strategies:

  1. `GBPJPY` Purged Walk-Forward (`Magic 777490`: `GJ_WF_ShallowLGBM` + `GJ_VIX_Credit_Unwind`)
  2. `USO` Dual-Regime Shadow H1 Core (`sig_c1` Chop Fade & `sig_t1` Trend Coil)
  3. `Cross-Asset 80h`: 4 US ETFs (`VOO, XLK, TLT, USO`) + 3-CFD Control (`XAUUSD, USDJPY, EURJPY`)

Hard Governance & Protocol Invariants:
  - Strict Holdout Firewall (`< 2024-07-01 UTC`): Holdout bars NEVER loaded or used.
  - Truncation Causality Assertion (`2023-06-30` vs `2024-07-01`): `max|diff| < 1e-12` on `GBPJPY` & `USO`.
  - Baseline Parity Assertions: `0` trade/R diff vs `sim_gbpjpy_wf_plus_vix_unwind` and `p6` Dev `00_BASE`.
  - Permanent GEMINI.md rules: Zero breakeven, Sunday blackout (< Mon 00:00 UTC), Fri 15:45 NY auto-flat.
  - ZERO edits to live `trading/` or `scripts/`.

Run:
  python research/uso_dual_regime/p7_daily_weekly_sr_ablation_dev.py
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_p6a_walkforward_ml_ridge_and_regime_switch_2018_2026 import (  # noqa: E402
    ML_FEATURES_GJ,
    build_rich_h1_feature_frame,
)
from research.goal_p7_zero_swap_eurusd_and_walkforward_gbpjpy_2018_2026 import (  # noqa: E402
    sim_gbpjpy_wf_plus_vix_unwind,
)
from research.uso_dual_regime.p6_trend_vwap_tpo_delta_ablation_dev import (  # noqa: E402
    ASSET_SPECS,
    DEV_END_UTC,
    EVAL_START_UTC,
    _build_fri_1545_ref_from_m15,
    _compute_portfolio_daily_metrics,
    _extract_row,
    _load_m15_dev,
    build_asset_h1_with_auction,
)
from research.uso_dual_regime.uso_sim_core import (  # noqa: E402
    USOMarketData,
    prepare_uso_market_data,
    simulate_uso,
)

NY_TZ = ZoneInfo("America/New_York")
OUT_JSON = PROJECT_ROOT / "data" / "uso_dual_regime" / "p7_daily_weekly_sr_ablation_dev.json"

SR_VARIANTS: List[str] = [
    "00_BASE",
    "01_PW_HEADROOM_1ATR",
    "02_PW_HEADROOM_15ATR",
    "03_PW_PM_HEADROOM_15ATR",
    "04_D1_PIVOT_HEADROOM_1ATR",
    "05_D1_PIVOT_HEADROOM_15ATR",
    "06_W1_PIVOT_HEADROOM_15ATR",
    "07_DW_PIVOT_HEADROOM_15ATR",
    "08_DW_MULTITOUCH_15ATR",
    "09_DW_PIVOT_TP_CLEAR",
    "10_DW_ROLE_REVERSAL_15ATR",
]

SR_DIST_COLS: List[str] = [
    "dist_sup_pw_atr", "dist_res_pw_atr",
    "dist_sup_pwpm_atr", "dist_res_pwpm_atr",
    "dist_sup_d1_atr", "dist_res_d1_atr",
    "dist_sup_w1_atr", "dist_res_w1_atr",
    "dist_sup_dw_atr", "dist_res_dw_atr",
    "dist_sup_mt_atr", "dist_res_mt_atr",
    "dist_sup_rr_atr", "dist_res_rr_atr",
    "abs_dist_dw_sup_atr", "abs_dist_dw_res_atr",
]

ETF_4_SYMS: List[str] = ["VOO", "XLK", "TLT", "USO"]
CFD_3_SYMS: List[str] = ["XAUUSD", "USDJPY", "EURJPY"]


# ---------------------------------------------------------------------------
# Step 1: Strictly Causal Daily & Weekly Support/Resistance Feature Builder
# ---------------------------------------------------------------------------

def _nearest_below_above_dist(
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    day_idx_arr: np.ndarray,
    pool_by_day: List[np.ndarray],
    mode: str,
) -> np.ndarray:
    """
    Vectorized-per-bar nearest distance in H1 ATR units against causal day-level price pools.
    `mode`:
      - 'sup': nearest level <= close -> (close - level) / atr, else +inf
      - 'res': nearest level >= close -> (level - close) / atr, else +inf
      - 'abs': min(|close - level|) / atr, else +inf
    """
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
        else:
            raise ValueError(f"Unknown distance mode: {mode}")
    return out


def build_causal_daily_weekly_sr_features(df_h1: pd.DataFrame, atr_col: str, is_etf: bool) -> pd.DataFrame:
    """
    Builds strictly causal Daily, Weekly, and Monthly S/R clearance distances in H1 ATR units.
    Period highs/lows are strictly shifted by 1 completed period; D1 5-bar fractals (`k=2`)
    activate at day `j + 3`; W1 3-bar fractals (`k=1`) activate at week `w + 2`.
    """
    df = df_h1.copy().sort_values("time").reset_index(drop=True)
    ts_utc = pd.to_datetime(df["time"], utc=True)
    ny_ts = ts_utc.dt.tz_convert(NY_TZ)

    if is_etf:
        df["_sess_date"] = ny_ts.dt.strftime("%Y-%m-%d")
    else:
        df["_sess_date"] = (ny_ts + pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%d")

    sess_dt = pd.to_datetime(df["_sess_date"])
    iso = sess_dt.dt.isocalendar()
    df["_iso_week"] = iso.year.astype(np.int64) * 100 + iso.week.astype(np.int64)
    df["_ym_key"] = df["_sess_date"].str.slice(0, 7)

    # Aggregate completed D1, W1, M1 OHLC sorted strictly chronologically
    d1 = (
        df.groupby("_sess_date", sort=True)
        .agg(
            d_open=("open", "first"),
            d_high=("high", "max"),
            d_low=("low", "min"),
            d_close=("close", "last"),
            iso_week=("_iso_week", "first"),
            ym_key=("_ym_key", "first"),
        )
        .reset_index()
        .sort_values("_sess_date")
        .reset_index(drop=True)
    )
    w1 = (
        df.groupby("_iso_week", sort=True)
        .agg(w_high=("high", "max"), w_low=("low", "min"))
        .reset_index()
        .sort_values("_iso_week")
        .reset_index(drop=True)
    )
    m1 = (
        df.groupby("_ym_key", sort=True)
        .agg(m_high=("high", "max"), m_low=("low", "min"))
        .reset_index()
        .sort_values("_ym_key")
        .reset_index(drop=True)
    )

    # Causal D1 ATR(14) shifted strictly by 1 completed day
    d_prev_c = d1["d_close"].shift(1)
    d_tr = pd.concat(
        [d1["d_high"] - d1["d_low"], (d1["d_high"] - d_prev_c).abs(), (d1["d_low"] - d_prev_c).abs()],
        axis=1,
    ).max(axis=1)
    d1["d1_atr14_prev"] = d_tr.rolling(14, min_periods=5).mean().shift(1)
    d1["prev_d_lo"] = d1["d_low"].shift(1)
    d1["prev_d_hi"] = d1["d_high"].shift(1)
    d1["roll_20d_lo"] = d1["d_low"].shift(1).rolling(20, min_periods=5).min()
    d1["roll_20d_hi"] = d1["d_high"].shift(1).rolling(20, min_periods=5).max()

    w1["prev_w_lo"] = w1["w_low"].shift(1)
    w1["prev_w_hi"] = w1["w_high"].shift(1)
    m1["prev_m_lo"] = m1["m_low"].shift(1)
    m1["prev_m_hi"] = m1["m_high"].shift(1)

    d_map_idx = {sd: idx for idx, sd in enumerate(d1["_sess_date"].tolist())}
    w_map_idx = {int(wk): idx for idx, wk in enumerate(w1["_iso_week"].tolist())}

    d_hi_arr = d1["d_high"].to_numpy(dtype=np.float64)
    d_lo_arr = d1["d_low"].to_numpy(dtype=np.float64)
    d_atr_prev_arr = d1["d1_atr14_prev"].to_numpy(dtype=np.float64)
    w_hi_arr = w1["w_high"].to_numpy(dtype=np.float64)
    w_lo_arr = w1["w_low"].to_numpy(dtype=np.float64)
    n_d = len(d1)
    n_w = len(w1)

    # Confirmed Daily 5-bar fractal pivots (`j` active on day `j + 3`, trailing 90d)
    d1_sup_pivs: List[Tuple[int, int, float]] = []  # (avail_d_idx, occ_d_idx, price)
    d1_res_pivs: List[Tuple[int, int, float]] = []
    for j in range(2, max(2, n_d - 2)):
        win_lo = d_lo_arr[j - 2 : j + 3]
        win_hi = d_hi_arr[j - 2 : j + 3]
        if d_lo_arr[j] <= float(np.min(win_lo)) and d_lo_arr[j] < float(np.max(win_lo)):
            d1_sup_pivs.append((j + 3, j, float(d_lo_arr[j])))
        if d_hi_arr[j] >= float(np.max(win_hi)) and d_hi_arr[j] > float(np.min(win_hi)):
            d1_res_pivs.append((j + 3, j, float(d_hi_arr[j])))

    # Map each completed week `w` to the day index where its weekly low/high occurred
    w_low_occ_d: Dict[int, int] = {}
    w_high_occ_d: Dict[int, int] = {}
    for w_i, wk in enumerate(w1["_iso_week"].tolist()):
        rows_w = d1.index[d1["iso_week"] == wk].to_numpy()
        if len(rows_w) > 0:
            w_low_occ_d[w_i] = int(rows_w[int(np.argmin(d_lo_arr[rows_w]))])
            w_high_occ_d[w_i] = int(rows_w[int(np.argmax(d_hi_arr[rows_w]))])

    # Confirmed Weekly 3-bar fractal pivots (`w` active on week `w + 2`, trailing 52w)
    w1_sup_pivs: List[Tuple[int, int, int, float]] = []  # (avail_w_idx, occ_w_idx, occ_d_idx, price)
    w1_res_pivs: List[Tuple[int, int, int, float]] = []
    for w_i in range(1, max(1, n_w - 1)):
        win_lo = w_lo_arr[w_i - 1 : w_i + 2]
        win_hi = w_hi_arr[w_i - 1 : w_i + 2]
        if w_lo_arr[w_i] <= float(np.min(win_lo)) and w_lo_arr[w_i] < float(np.max(win_lo)):
            w1_sup_pivs.append((w_i + 2, w_i, w_low_occ_d.get(w_i, 0), float(w_lo_arr[w_i])))
        if w_hi_arr[w_i] >= float(np.max(win_hi)) and w_hi_arr[w_i] > float(np.min(win_hi)):
            w1_res_pivs.append((w_i + 2, w_i, w_high_occ_d.get(w_i, 0), float(w_hi_arr[w_i])))

    # Pre-build active causal S/R level pools per trading day `d_idx`
    d_w_idx_arr = np.array([w_map_idx[int(wk)] for wk in d1["iso_week"].tolist()], dtype=np.int64)
    pool_d1_sup: List[np.ndarray] = []
    pool_d1_res: List[np.ndarray] = []
    pool_w1_sup: List[np.ndarray] = []
    pool_w1_res: List[np.ndarray] = []
    pool_dw_sup: List[np.ndarray] = []
    pool_dw_res: List[np.ndarray] = []
    pool_mt_sup: List[np.ndarray] = []
    pool_mt_res: List[np.ndarray] = []
    pool_rr_all: List[np.ndarray] = []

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

        if len(arr_dws) > 0 and len(arr_dwr) > 0:
            arr_rr = np.concatenate([arr_dws, arr_dwr])
        elif len(arr_dws) > 0:
            arr_rr = arr_dws
        else:
            arr_rr = arr_dwr

        pool_d1_sup.append(arr_ds)
        pool_d1_res.append(arr_dr)
        pool_w1_sup.append(arr_ws)
        pool_w1_res.append(arr_wr)
        pool_dw_sup.append(arr_dws)
        pool_dw_res.append(arr_dwr)
        pool_mt_sup.append(arr_mts)
        pool_mt_res.append(arr_mtr)
        pool_rr_all.append(arr_rr)

    # Merge higher-TF extreme columns onto H1 bars
    df = df.merge(
        w1[["_iso_week", "prev_w_lo", "prev_w_hi"]], on="_iso_week", how="left"
    ).merge(
        m1[["_ym_key", "prev_m_lo", "prev_m_hi"]], on="_ym_key", how="left"
    ).merge(
        d1[["_sess_date", "prev_d_lo", "prev_d_hi", "roll_20d_lo", "roll_20d_hi"]], on="_sess_date", how="left"
    )

    c_arr = df["close"].to_numpy(dtype=np.float64)
    atr_arr = df[atr_col].to_numpy(dtype=np.float64)
    day_idx_h1 = np.array([d_map_idx[sd] for sd in df["_sess_date"].tolist()], dtype=np.int64)

    # Prior Week / Prior Month distances (H1 ATR units)
    pw_lo = df["prev_w_lo"].to_numpy(dtype=np.float64)
    pw_hi = df["prev_w_hi"].to_numpy(dtype=np.float64)
    pm_lo = df["prev_m_lo"].to_numpy(dtype=np.float64)
    pm_hi = df["prev_m_hi"].to_numpy(dtype=np.float64)

    valid_atr = np.isfinite(atr_arr) & (atr_arr > 1e-12)
    df["dist_sup_pw_atr"] = np.where(valid_atr & np.isfinite(pw_lo) & (c_arr >= pw_lo), (c_arr - pw_lo) / np.where(valid_atr, atr_arr, 1.0), np.inf)
    df["dist_res_pw_atr"] = np.where(valid_atr & np.isfinite(pw_hi) & (c_arr <= pw_hi), (pw_hi - c_arr) / np.where(valid_atr, atr_arr, 1.0), np.inf)

    d_pm_sup = np.where(valid_atr & np.isfinite(pm_lo) & (c_arr >= pm_lo), (c_arr - pm_lo) / np.where(valid_atr, atr_arr, 1.0), np.inf)
    d_pm_res = np.where(valid_atr & np.isfinite(pm_hi) & (c_arr <= pm_hi), (pm_hi - c_arr) / np.where(valid_atr, atr_arr, 1.0), np.inf)
    df["dist_sup_pwpm_atr"] = np.minimum(df["dist_sup_pw_atr"].to_numpy(dtype=np.float64), d_pm_sup)
    df["dist_res_pwpm_atr"] = np.minimum(df["dist_res_pw_atr"].to_numpy(dtype=np.float64), d_pm_res)

    df["dist_sup_d1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_d1_sup, "sup")
    df["dist_res_d1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_d1_res, "res")
    df["dist_sup_w1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_w1_sup, "sup")
    df["dist_res_w1_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_w1_res, "res")
    df["dist_sup_dw_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_sup, "sup")
    df["dist_res_dw_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_res, "res")
    df["dist_sup_mt_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_mt_sup, "sup")
    df["dist_res_mt_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_mt_res, "res")
    df["dist_sup_rr_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_rr_all, "sup")
    df["dist_res_rr_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_rr_all, "res")
    df["abs_dist_dw_sup_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_sup, "abs")
    df["abs_dist_dw_res_atr"] = _nearest_below_above_dist(c_arr, atr_arr, day_idx_h1, pool_dw_res, "abs")

    return df.drop(columns=["_sess_date", "_iso_week", "_ym_key"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: S/R Gate Masks & Trade Forensics Helpers
# ---------------------------------------------------------------------------

def build_sr_allow_masks(
    df: pd.DataFrame,
    vname: str,
    tp_atr_mult: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns `(allow_long, allow_short)` boolean masks for every bar in `df`.
    Veto SHORT when support clearance `<= K`; veto LONG when resistance clearance `<= K`.
    """
    n = len(df)
    all_ok = np.ones(n, dtype=bool)
    if vname == "00_BASE":
        return all_ok, all_ok

    def _gate_pair(sup_col: str, res_col: str, thr: Any) -> Tuple[np.ndarray, np.ndarray]:
        d_sup = df[sup_col].to_numpy(dtype=np.float64)
        d_res = df[res_col].to_numpy(dtype=np.float64)
        allow_s = ~(d_sup <= thr)
        allow_l = ~(d_res <= thr)
        return allow_l, allow_s

    if vname == "01_PW_HEADROOM_1ATR":
        return _gate_pair("dist_sup_pw_atr", "dist_res_pw_atr", 1.0)
    if vname == "02_PW_HEADROOM_15ATR":
        return _gate_pair("dist_sup_pw_atr", "dist_res_pw_atr", 1.5)
    if vname == "03_PW_PM_HEADROOM_15ATR":
        return _gate_pair("dist_sup_pwpm_atr", "dist_res_pwpm_atr", 1.5)
    if vname == "04_D1_PIVOT_HEADROOM_1ATR":
        return _gate_pair("dist_sup_d1_atr", "dist_res_d1_atr", 1.0)
    if vname == "05_D1_PIVOT_HEADROOM_15ATR":
        return _gate_pair("dist_sup_d1_atr", "dist_res_d1_atr", 1.5)
    if vname == "06_W1_PIVOT_HEADROOM_15ATR":
        return _gate_pair("dist_sup_w1_atr", "dist_res_w1_atr", 1.5)
    if vname == "07_DW_PIVOT_HEADROOM_15ATR":
        return _gate_pair("dist_sup_dw_atr", "dist_res_dw_atr", 1.5)
    if vname == "08_DW_MULTITOUCH_15ATR":
        return _gate_pair("dist_sup_mt_atr", "dist_res_mt_atr", 1.5)
    if vname == "09_DW_PIVOT_TP_CLEAR":
        assert tp_atr_mult is not None, "tp_atr_mult required for 09_DW_PIVOT_TP_CLEAR"
        req = 0.75 * np.asarray(tp_atr_mult, dtype=np.float64)
        d_sup = df["dist_sup_dw_atr"].to_numpy(dtype=np.float64)
        d_res = df["dist_res_dw_atr"].to_numpy(dtype=np.float64)
        return ~(d_res < req), ~(d_sup < req)
    if vname == "10_DW_ROLE_REVERSAL_15ATR":
        return _gate_pair("dist_sup_rr_atr", "dist_res_rr_atr", 1.5)
    if vname == "11_C1_AT_SR_CONFLUENCE":
        al = df["abs_dist_dw_sup_atr"].to_numpy(dtype=np.float64) <= 2.0
        as_ = df["abs_dist_dw_res_atr"].to_numpy(dtype=np.float64) <= 2.0
        return al, as_
    raise ValueError(f"Unknown S/R variant: {vname}")


def apply_sr_signal_filter(
    base_sig: np.ndarray,
    df: pd.DataFrame,
    vname: str,
    tp_atr_mult: Optional[np.ndarray] = None,
) -> np.ndarray:
    if vname == "00_BASE":
        return base_sig.copy()
    allow_l, allow_s = build_sr_allow_masks(df, vname, tp_atr_mult=tp_atr_mult)
    out = base_sig.copy()
    out[(base_sig > 0) & (~allow_l)] = 0
    out[(base_sig < 0) & (~allow_s)] = 0
    return out.astype(np.int8)


def _forensics_stats(sub_r: np.ndarray) -> Dict[str, Any]:
    if len(sub_r) == 0:
        return {"n": 0, "wr": 0.0, "avg_r": 0.0, "sum_r": 0.0}
    return {
        "n": int(len(sub_r)),
        "wr": round(float((sub_r > 0).mean() * 100.0), 1),
        "avg_r": round(float(np.mean(sub_r)), 4),
        "sum_r": round(float(np.sum(sub_r)), 2),
    }


def _compute_uso_blocked_forensics(
    df_uso: pd.DataFrame,
    base_tdf: pd.DataFrame,
    filt_sig: np.ndarray,
) -> Dict[str, Any]:
    """Matches each `00_BASE` trade at bar `t` (`entry_time`) to `filt_sig[t-1]`."""
    if base_tdf.empty:
        z = _forensics_stats(np.empty(0, dtype=np.float64))
        return {"blocked": z, "blocked_long": z, "blocked_short": z, "kept": z}

    ts_to_idx = {pd.Timestamp(ts): idx for idx, ts in enumerate(pd.to_datetime(df_uso["time"], utc=True))}
    entry_ts = pd.to_datetime(base_tdf["entry_time"], utc=True)
    is_blk = np.zeros(len(base_tdf), dtype=bool)
    for k, ets in enumerate(entry_ts):
        idx = ts_to_idx[ets]
        if int(filt_sig[idx - 1]) == 0:
            is_blk[k] = True

    r_vals = base_tdf["r_mult"].to_numpy(dtype=np.float64)
    dirs = base_tdf["direction"].to_numpy(dtype=np.int8)
    return {
        "blocked": _forensics_stats(r_vals[is_blk]),
        "blocked_long": _forensics_stats(r_vals[is_blk & (dirs > 0)]),
        "blocked_short": _forensics_stats(r_vals[is_blk & (dirs < 0)]),
        "kept": _forensics_stats(r_vals[~is_blk]),
    }


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float in JSON output: {v}")
        return v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Strategy 1: GBPJPY Purged Walk-Forward (`2018-01-01 .. 2024-06-30` Dev)
# ---------------------------------------------------------------------------

def fit_gbpjpy_purged_wf_dev(gj_dev: pd.DataFrame) -> np.ndarray:
    """Exact Dev-only copy of `fit_purged_wf_lgbm_custom_horizon(fwd_hours=24)` with pandas CoW-safe `copy=True`."""
    c = gj_dev["close"]
    r1 = np.log(c / c.shift(1)).fillna(0.0)
    rvol = r1.rolling(120, min_periods=40).std().bfill()
    y_all = ((np.log(c.shift(-24) / c) / (rvol * np.sqrt(24.0) + 1e-9)).clip(-4.0, 4.0)).to_numpy(dtype=np.float64, copy=True)
    X_all = np.nan_to_num(gj_dev[ML_FEATURES_GJ].to_numpy(dtype=np.float64, copy=True), copy=True, nan=0.0)
    ts = gj_dev["time"]
    preds_z = np.zeros(len(gj_dev), dtype=np.float64)

    wf_bounds = pd.date_range("2018-01-01", "2024-07-01", freq="6MS", tz="UTC")
    for k in range(len(wf_bounds) - 1):
        t0, t1 = wf_bounds[k], wf_bounds[k + 1]
        tr_m = (ts >= (t0 - pd.Timedelta(days=365 * 4))) & (ts < (t0 - pd.Timedelta(days=5))) & (~np.isnan(y_all))
        te_m = (ts >= t0) & (ts < t1)
        if int(tr_m.sum()) < 1000 or int(te_m.sum()) == 0:
            continue
        X_tr, y_tr = X_all[tr_m], y_all[tr_m]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        mdl = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=250, subsample=0.7, colsample_bytree=0.7, reg_lambda=30.0,
            random_state=42, verbose=-1, n_jobs=4,
        )
        mdl.fit((X_tr - mu) / sd, y_tr)
        p_tr = mdl.predict((X_tr - mu) / sd)
        p_te = mdl.predict((X_all[te_m] - mu) / sd)
        preds_z[te_m] = (p_te - float(np.mean(p_tr))) / (float(np.std(p_tr)) + 1e-8)
    return preds_z


def _compute_gbpjpy_raw_tp_mult(gj_dev: pd.DataFrame, wf_24h_z: np.ndarray) -> np.ndarray:
    """Returns per-bar TP ATR multiplier (`3.5` for VIX Unwind, `2.8` for WF LGBM) for `09_DW_PIVOT_TP_CLEAR`."""
    l = gj_dev["low"].to_numpy(dtype=np.float64)
    c = gj_dev["close"].to_numpy(dtype=np.float64)
    vx5 = gj_dev["vix_z5"].to_numpy(dtype=np.float64)
    cr5 = gj_dev["credit_hyg_ief_z5"].to_numpy(dtype=np.float64)
    gu4 = gj_dev["gu_z4"].to_numpy(dtype=np.float64)
    uj4 = gj_dev["uj_z4"].to_numpy(dtype=np.float64)
    lo24 = pd.Series(l).shift(1).rolling(24).min().bfill().to_numpy(dtype=np.float64)
    is_vix = (vx5 > 1.0) | (cr5 < -1.0)
    is_vix = is_vix & (c < lo24) & (gu4 < 0.0) & (uj4 < 0.0)
    out = np.full(len(gj_dev), 2.8, dtype=np.float64)
    out[is_vix] = 3.5
    return out


def sim_gbpjpy_with_sr_gate(
    gj_h1: pd.DataFrame,
    wf_24h_z: np.ndarray,
    cost_mult: float = 1.0,
    allow_long: Optional[np.ndarray] = None,
    allow_short: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Exact line-for-line mirror of `sim_gbpjpy_wf_plus_vix_unwind` with optional
    causal S/R `allow_long` / `allow_short` gate and daily MTM equity computation.
    """
    cost_px = 0.016 * cost_mult
    hc = cost_px / 2.0
    o = gj_h1["open"].to_numpy(dtype=np.float64)
    h = gj_h1["high"].to_numpy(dtype=np.float64)
    l = gj_h1["low"].to_numpy(dtype=np.float64)
    c = gj_h1["close"].to_numpy(dtype=np.float64)
    atr = gj_h1["atr20"].to_numpy(dtype=np.float64)
    hr = gj_h1["hr"].to_numpy(dtype=np.int32)
    wd = gj_h1["wd"].to_numpy(dtype=np.int32)
    fri_ex = gj_h1["is_fri_exit"].to_numpy(dtype=bool)
    vx5 = gj_h1["vix_z5"].to_numpy(dtype=np.float64)
    cr5 = gj_h1["credit_hyg_ief_z5"].to_numpy(dtype=np.float64)
    gu4 = gj_h1["gu_z4"].to_numpy(dtype=np.float64)
    uj4 = gj_h1["uj_z4"].to_numpy(dtype=np.float64)
    lo24 = pd.Series(l).shift(1).rolling(24).min().bfill().to_numpy(dtype=np.float64)
    ts = gj_h1["time"]
    ny_dates = pd.to_datetime(ts, utc=True).dt.tz_convert(NY_TZ).dt.strftime("%Y-%m-%d").tolist()

    start_i = int((ts >= pd.Timestamp("2018-01-01", tz="UTC")).to_numpy().argmax())
    n = len(gj_h1)

    al_arr = allow_long if allow_long is not None else np.ones(n, dtype=bool)
    as_arr = allow_short if allow_short is not None else np.ones(n, dtype=bool)

    trades: List[Dict[str, Any]] = []
    pos: Optional[Dict[str, Any]] = None
    eq = 100000.0
    daily_eq: Dict[str, float] = {}

    for i in range(start_i, n - 2):
        if pos is not None:
            d = pos["dir"]
            if hr[i] == 21 and not fri_ex[i]:
                pts = +0.30 if d == 1 else -2.20
                pos["sw"] += (3.0 if wd[i] == 2 else 1.0) * (pts * 0.001) / pos["sld"]
            ex_r = None
            if d == 1:
                if (l[i] - hc) <= pos["sl_p"]:
                    ex_r = -1.0 + pos["sw"]
                elif (h[i] - hc) >= pos["tp_p"]:
                    ex_r = (pos["tp_p"] - pos["ep"]) / pos["sld"] + pos["sw"]
            else:
                if (h[i] + hc) >= pos["sl_p"]:
                    ex_r = -1.0 + pos["sw"]
                elif (l[i] + hc) <= pos["tp_p"]:
                    ex_r = (pos["ep"] - pos["tp_p"]) / pos["sld"] + pos["sw"]
            if ex_r is None and (fri_ex[i] or (i - pos["ei"]) >= pos["mh"]):
                ex_p = (c[i] - hc) if d == 1 else (c[i] + hc)
                ex_r = d * (ex_p - pos["ep"]) / pos["sld"] + pos["sw"]
            if ex_r is not None:
                eq += pos["risk_usd"] * float(ex_r)
                trades.append({
                    "pair": "GBPJPY",
                    "sleeve": pos["slv"],
                    "decision_i": pos["dec_i"],
                    "entry_time": pos["et"],
                    "exit_time": ts.iloc[i],
                    "dir": d,
                    "r": float(ex_r),
                    "prio": 2,
                })
                pos = None

        if pos is None and not fri_ex[i] and wd[i] <= 3 and (6 <= hr[i] <= 16) and atr[i] > 0:
            sig = 0
            sl_m = 2.2
            tp_m = 2.8
            mh = 24
            slv = ""
            if (vx5[i] > 1.0 or cr5[i] < -1.0) and c[i] < lo24[i] and gu4[i] < 0 and uj4[i] < 0:
                sig = -1
                sl_m = 2.0
                tp_m = 3.5
                mh = 20
                slv = "GJ_VIX_Credit_Unwind"
            elif wf_24h_z[i] >= 1.30:
                sig = 1
                sl_m = 2.2
                tp_m = 2.8
                mh = 24
                slv = "GJ_WF_ShallowLGBM"
            elif wf_24h_z[i] <= -1.60:
                sig = -1
                sl_m = 2.2
                tp_m = 2.8
                mh = 20
                slv = "GJ_WF_ShallowLGBM"

            if sig == 1 and not bool(al_arr[i]):
                sig = 0
            elif sig == -1 and not bool(as_arr[i]):
                sig = 0

            if sig != 0:
                ep = o[i + 1] + hc if sig == 1 else o[i + 1] - hc
                sld = sl_m * atr[i]
                pos = {
                    "dir": sig, "ep": ep, "sld": sld, "sl_p": ep - sig * sld,
                    "tp_p": ep + sig * tp_m * atr[i], "sw": 0.0, "ei": i + 1,
                    "dec_i": i, "et": ts.iloc[i + 1], "mh": mh, "slv": slv,
                    "risk_usd": eq * 0.01,
                }

        # Mark-to-market daily equity snapshot (1% risk per trade)
        mtm = eq
        if pos is not None:
            ex_mtm = (c[i] - hc) if pos["dir"] == 1 else (c[i] + hc)
            mtm_r = pos["dir"] * (ex_mtm - pos["ep"]) / pos["sld"] + pos["sw"]
            mtm += pos["risk_usd"] * mtm_r
        daily_eq[ny_dates[i]] = mtm

    eq_ser = pd.Series(daily_eq)
    eq_ser.index = pd.to_datetime(eq_ser.index)
    eq_ser = eq_ser.sort_index()
    d_ret = eq_ser.pct_change().dropna()
    sharpe = (float(d_ret.mean()) / max(float(d_ret.std(ddof=1)), 1e-12)) * math.sqrt(252.0) if len(d_ret) > 10 else 0.0
    max_dd = float(-((eq_ser / eq_ser.cummax() - 1.0) * 100.0).min()) if len(eq_ser) > 0 else 0.0

    tdf = pd.DataFrame(trades)
    return {"trades_df": tdf, "sharpe": sharpe, "max_dd": max_dd}


def _summarize_gbpjpy_run(sim_out: Dict[str, Any], base_tr_count: int) -> Dict[str, Any]:
    tdf = sim_out["trades_df"]
    if tdf.empty:
        return {"tr": 0, "ret_pct": 0.0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "avg_r": 0.0, "sh": 0.0, "dd": 0.0, "pre20_r": 0.0, "post20_r": 0.0, "gj_wf_r": 0.0, "gj_vix_r": 0.0}
    r = tdf["r"].to_numpy(dtype=np.float64)
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    et = pd.to_datetime(tdf["entry_time"], utc=True)
    cut20 = pd.Timestamp("2020-05-01T00:00:00+00:00")
    wf_r = float(tdf.loc[tdf["sleeve"] == "GJ_WF_ShallowLGBM", "r"].sum())
    vx_r = float(tdf.loc[tdf["sleeve"] == "GJ_VIX_Credit_Unwind", "r"].sum())
    return {
        "tr": int(len(tdf)),
        "ret_pct": round((len(tdf) / max(base_tr_count, 1)) * 100.0, 1),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "pf": round(gp / max(gl, 1e-9), 2),
        "net_r": round(float(r.sum()), 2),
        "avg_r": round(float(r.mean()), 4),
        "sh": round(float(sim_out["sharpe"]), 2),
        "dd": round(float(sim_out["max_dd"]), 2),
        "pre20_r": round(float(tdf.loc[et < cut20, "r"].sum()), 2),
        "post20_r": round(float(tdf.loc[et >= cut20, "r"].sum()), 2),
        "gj_wf_r": round(wf_r, 2),
        "gj_vix_r": round(vx_r, 2),
    }


def _compute_gbpjpy_forensics(
    gj_dev: pd.DataFrame,
    base_tdf: pd.DataFrame,
    vname: str,
    tp_mult_arr: np.ndarray,
) -> Dict[str, Any]:
    if base_tdf.empty or vname == "00_BASE":
        z = _forensics_stats(base_tdf["r"].to_numpy(dtype=np.float64) if (not base_tdf.empty and vname != "00_BASE") else np.empty(0, dtype=np.float64))
        return {"blocked": _forensics_stats(np.empty(0, dtype=np.float64)), "blocked_long": _forensics_stats(np.empty(0, dtype=np.float64)), "blocked_short": _forensics_stats(np.empty(0, dtype=np.float64)), "kept": z}

    al, as_ = build_sr_allow_masks(gj_dev, vname, tp_atr_mult=tp_mult_arr)
    dec_i = base_tdf["decision_i"].to_numpy(dtype=np.int64)
    dirs = base_tdf["dir"].to_numpy(dtype=np.int8)
    r_vals = base_tdf["r"].to_numpy(dtype=np.float64)
    is_blk = np.where(dirs > 0, ~al[dec_i], ~as_[dec_i])
    return {
        "blocked": _forensics_stats(r_vals[is_blk]),
        "blocked_long": _forensics_stats(r_vals[is_blk & (dirs > 0)]),
        "blocked_short": _forensics_stats(r_vals[is_blk & (dirs < 0)]),
        "kept": _forensics_stats(r_vals[~is_blk]),
    }


# ---------------------------------------------------------------------------
# Strategy 2 Helper: USO Warmed H1 (`2013-01 .. 2024-06`) -> S/R on `dev_uso`
# ---------------------------------------------------------------------------

def build_uso_dev_with_sr(end_utc: pd.Timestamp = DEV_END_UTC) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Computes causal Daily & Weekly S/R on `USO_H1.parquet` (`2013-01-01 .. end_utc`) so
    90d/52w pivots are fully warmed before `2014-01-02`, then attaches onto `dev_h1_sleeve_signals.parquet`.
    """
    uso_h1 = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "USO_H1.parquet")
    uso_h1["time"] = pd.to_datetime(uso_h1["time"], utc=True)
    uso_h1 = uso_h1[(uso_h1["time"] >= pd.Timestamp("2013-01-01 00:00:00+00:00")) & (uso_h1["time"] < end_utc)].copy()
    uso_h1 = uso_h1.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    assert uso_h1["time"].max() < end_utc, "USO firewall violation!"

    dev_uso = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "dev_h1_sleeve_signals.parquet")
    dev_uso["time"] = pd.to_datetime(dev_uso["time"], utc=True)
    dev_uso = dev_uso[dev_uso["time"] < end_utc].sort_values("time").reset_index(drop=True)

    c = uso_h1["close"].astype(np.float64)
    h = uso_h1["high"].astype(np.float64)
    l = uso_h1["low"].astype(np.float64)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    uso_h1["atr14"] = tr.rolling(14, min_periods=14).mean()

    # Exact overwrite with dev_uso atr14 where overlapping so >= 2014 bars match 1:1
    atr_map = dev_uso.set_index("time")["atr14"]
    ov_mask = uso_h1["time"].isin(atr_map.index)
    uso_h1.loc[ov_mask, "atr14"] = uso_h1.loc[ov_mask, "time"].map(atr_map).astype(np.float64)

    sr_df = build_causal_daily_weekly_sr_features(uso_h1, atr_col="atr14", is_etf=True)
    keep_cols = ["time"] + SR_DIST_COLS + ["prev_d_lo", "prev_d_hi", "prev_w_lo", "prev_w_hi", "prev_m_lo", "prev_m_hi"]
    merged = dev_uso.merge(sr_df[keep_cols], on="time", how="left")
    assert len(merged) == len(dev_uso) and int(merged["prev_w_lo"].isna().sum()) == 0, "USO S/R merge gap!"

    f_ref_df = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "uso_fri_1545_ref.parquet")
    fri_ref = {str(r["ny_date"]): float(r["fri_1545_open"]) for _, r in f_ref_df.iterrows()}
    return merged.reset_index(drop=True), fri_ref


# ---------------------------------------------------------------------------
# Strategy 3 Helper: Pre-2014 Warmed H1 S/R -> Attach onto `p6` Cross-Asset DF
# ---------------------------------------------------------------------------

def build_asset_dev_with_sr(sym: str, uso_sr_cache: Tuple[pd.DataFrame, Dict[str, float]]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if sym == "USO":
        dev_uso, fref = uso_sr_cache
        df = dev_uso.copy()
        df["atr_sim"] = df["atr14"].astype(np.float64)
        df["sig_80h"] = df["sig_uso_80h"].astype(np.int8)
        return df, fref

    df_p6, fref = build_asset_h1_with_auction(sym, end_utc=DEV_END_UTC)
    sp = ASSET_SPECS[sym]
    is_etf = (sp["kind"] == "ETF")

    m15 = _load_m15_dev(sym, end_utc=DEV_END_UTC)
    h1_warm = (
        m15.groupby("h1_bucket", sort=False)
        .agg(
            time=("time", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        .reset_index(drop=True)
        .sort_values("time")
        .reset_index(drop=True)
    )
    c = h1_warm["close"].astype(np.float64)
    h = h1_warm["high"].astype(np.float64)
    l = h1_warm["low"].astype(np.float64)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_n = 14 if is_etf else 20
    h1_warm["atr_calc"] = tr.rolling(atr_n, min_periods=atr_n).mean()

    sr_warm = build_causal_daily_weekly_sr_features(h1_warm, atr_col="atr_calc", is_etf=is_etf)
    keep_cols = ["time"] + SR_DIST_COLS + ["prev_d_lo", "prev_d_hi", "prev_w_lo", "prev_w_hi", "prev_m_lo", "prev_m_hi"]
    merged = df_p6.merge(sr_warm[keep_cols], on="time", how="left")
    assert len(merged) == len(df_p6), f"S/R merge length mismatch on {sym}"
    return merged.reset_index(drop=True), fref


def _run_causality_assertions(gj_full: pd.DataFrame) -> Dict[str, float]:
    """Asserts exact `0.00e+00` truncation causality (`2023-06-30` vs `2024-07-01`) on both `GBPJPY` and `USO`."""
    trunc_utc = pd.Timestamp("2023-06-30 00:00:00+00:00")

    def _check_df(df_tr: pd.DataFrame, df_fl: pd.DataFrame, lbl: str) -> float:
        ov = df_fl.iloc[: len(df_tr)].reset_index(drop=True)
        assert bool((ov["time"].to_numpy() == df_tr["time"].to_numpy()).all()), f"Alignment error in {lbl} causality check!"
        mx = 0.0
        for col in SR_DIST_COLS:
            a = df_tr[col].to_numpy(dtype=np.float64)
            b = ov[col].to_numpy(dtype=np.float64)
            assert bool((np.isinf(a) == np.isinf(b)).all()), f"Inf mismatch on {lbl}.{col}"
            assert bool((np.isnan(a) == np.isnan(b)).all()), f"NaN mismatch on {lbl}.{col}"
            fin = np.isfinite(a)
            d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
            mx = max(mx, d)
            assert d < 1e-12, f"Causality failure on {lbl}.{col}: max|diff|={d}"
        return mx

    # 1. GBPJPY S/R truncation causality
    gj_dev_fl = build_causal_daily_weekly_sr_features(gj_full[gj_full["time"] < DEV_END_UTC].copy(), atr_col="atr20", is_etf=False)
    gj_dev_tr = build_causal_daily_weekly_sr_features(gj_full[gj_full["time"] < trunc_utc].copy(), atr_col="atr20", is_etf=False)
    mx_gj = _check_df(gj_dev_tr, gj_dev_fl, "GBPJPY")

    # 2. USO S/R truncation causality
    uso_fl, _ = build_uso_dev_with_sr(end_utc=DEV_END_UTC)
    uso_tr, _ = build_uso_dev_with_sr(end_utc=trunc_utc)
    mx_uso = _check_df(uso_tr, uso_fl, "USO")
    return {"gbpjpy_max_abs_diff": mx_gj, "uso_max_abs_diff": mx_uso}


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 124)
    print("PHASE 7 DEV ABLATION: CAUSAL DAILY & WEEKLY S/R GATES ACROSS TOP 3 STRATEGIES (< 2024-07-01 UTC)")
    print("=" * 124)

    # Load GBPJPY once (< 2024-07-01 UTC strictly enforced)
    gj_raw = build_rich_h1_feature_frame("GBPJPY")
    gj_dev_base = gj_raw[gj_raw["time"] < DEV_END_UTC].copy().reset_index(drop=True)
    assert gj_dev_base["time"].max() < DEV_END_UTC, "GBPJPY Holdout firewall breach!"

    # 1. Causality Truncation Assertions (`GBPJPY` & `USO`)
    caus_res = _run_causality_assertions(gj_raw)
    print(f"[PASS CAUSALITY] 2023-06-30 vs 2024-07-01 truncation: GBPJPY max|diff|={caus_res['gbpjpy_max_abs_diff']:.2e} | USO max|diff|={caus_res['uso_max_abs_diff']:.2e}")

    out: Dict[str, Any] = {
        "meta": {"dev_end_utc": str(DEV_END_UTC)},
        "causality": caus_res,
        "strategy_1_gbpjpy_wf": {},
        "strategy_2a_uso_sig_c1": {},
        "strategy_2b_uso_sig_t1": {},
        "strategy_3a_cross_etf4": {},
        "strategy_3a_per_etf_2x": {},
        "strategy_3b_cross_cfd3": {},
    }

    # =========================================================================
    # STRATEGY 1: GBPJPY Purged Walk-Forward (`2018-01 .. 2024-06`)
    # =========================================================================
    gj_preds = fit_gbpjpy_purged_wf_dev(gj_dev_base)
    gj_sr = build_causal_daily_weekly_sr_features(gj_dev_base, atr_col="atr20", is_etf=False)
    gj_tp_mult = _compute_gbpjpy_raw_tp_mult(gj_sr, gj_preds)

    # Mandatory baseline parity check vs `goal_p7.sim_gbpjpy_wf_plus_vix_unwind`
    ref_tdf = pd.DataFrame(sim_gbpjpy_wf_plus_vix_unwind(gj_dev_base, gj_preds, cost_mult=1.0))
    chk_sim = sim_gbpjpy_with_sr_gate(gj_sr, gj_preds, cost_mult=1.0)
    assert len(ref_tdf) == len(chk_sim["trades_df"]), "GBPJPY baseline trade count mismatch!"
    assert abs(float(ref_tdf["r"].sum()) - float(chk_sim["trades_df"]["r"].sum())) < 1e-10, "GBPJPY baseline NetR mismatch!"
    gj_base_2x_tdf = sim_gbpjpy_with_sr_gate(gj_sr, gj_preds, cost_mult=2.0)["trades_df"]
    gj_base_cnt_1x = len(ref_tdf)
    print(f"[PASS PARITY] GBPJPY Purged WF baseline exact match (`{gj_base_cnt_1x}` trades, 1x NetR={float(ref_tdf['r'].sum()):+.2f}R)")

    print("\n--- STRATEGY 1: GBPJPY PURGED WF + VIX UNWIND (2018-01 .. 2024-06 DEV, 1x=1.6p / 2x=3.2p + Live Swaps) ---")
    hdr1 = f"{'Variant':<26} | {'Tr':>4} {'Ret%':>5} | {'1xPF':>4} {'1xNetR':>7} {'1xSh':>5} | {'2xWR':>4} {'2xPF':>4} {'2xNetR':>7} {'2xAvgR':>7} {'2xSh':>5} {'2xDD':>5} | {'Pre/Post2x':>13} | {'Blk(n/WR/AvgR/SumR)'}"
    print(hdr1)
    print("-" * len(hdr1))
    for vname in SR_VARIANTS:
        al, as_ = build_sr_allow_masks(gj_sr, vname, tp_atr_mult=gj_tp_mult)
        s1 = sim_gbpjpy_with_sr_gate(gj_sr, gj_preds, cost_mult=1.0, allow_long=al, allow_short=as_)
        s2 = sim_gbpjpy_with_sr_gate(gj_sr, gj_preds, cost_mult=2.0, allow_long=al, allow_short=as_)
        m1 = _summarize_gbpjpy_run(s1, gj_base_cnt_1x)
        m2 = _summarize_gbpjpy_run(s2, len(gj_base_2x_tdf))
        fk = _compute_gbpjpy_forensics(gj_sr, gj_base_2x_tdf, vname, gj_tp_mult)
        b = fk["blocked"]
        out["strategy_1_gbpjpy_wf"][vname] = {"1x": m1, "2x": m2, "forensics_2x": fk}
        print(
            f"{vname:<26} | {m2['tr']:>4} {m2['ret_pct']:>5.1f} | {m1['pf']:>4.2f} {m1['net_r']:>+7.2f} {m1['sh']:>+5.2f} | "
            f"{m2['wr']:>4.1f} {m2['pf']:>4.2f} {m2['net_r']:>+7.2f} {m2['avg_r']:>+7.4f} {m2['sh']:>+5.2f} {m2['dd']:>5.2f} | "
            f"{m2['pre20_r']:>+5.1f}/{m2['post20_r']:>+6.1f} | {b['n']:>3} / {b['wr']:>4.1f}% / {b['avg_r']:>+6.3f} / {b['sum_r']:>+6.2f}R"
        )

    # =========================================================================
    # STRATEGY 2: USO Dual-Regime Shadow Core (`sig_c1` & `sig_t1`, 2014 .. 2024-06)
    # =========================================================================
    uso_sr, uso_fri = build_uso_dev_with_sr(end_utc=DEV_END_UTC)
    uso_md = prepare_uso_market_data(uso_sr, timeframe="H1", atr_col="atr14", fri_1545_ref=uso_fri)

    c1_cfg = dict(sl_atr_mult=2.0, tp_tiers=[(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], trail_mult=None, max_bars=7, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14")
    t1_cfg = dict(sl_atr_mult=2.5, tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)], trail_mult=4.0, max_bars=None, risk_pct=0.01, max_notional_frac=0.50, atr_col="atr14")

    uso_runs = [
        ("strategy_2a_uso_sig_c1", "USO SIG_C1 CHOP FADE (7-Bar Max, 3-Tier TP)", uso_sr["sig_c1"].to_numpy(dtype=np.int8), c1_cfg, np.full(len(uso_sr), 2.0), SR_VARIANTS + ["11_C1_AT_SR_CONFLUENCE"]),
        ("strategy_2b_uso_sig_t1", "USO SIG_T1 TREND COIL (Donch40 + 4x ATR Trail)", uso_sr["sig_t1"].to_numpy(dtype=np.int8), t1_cfg, np.full(len(uso_sr), 2.5), SR_VARIANTS),
    ]

    for key, title, base_sig, cfg, tp_arr, vlist in uso_runs:
        print(f"\n--- {title} (2014-01 .. 2024-06 DEV, Zero BE, 1x=5bps / 2x=10bps) ---")
        print(f"{'Variant':<26} | {'Tr':>4} {'Ret%':>5} | {'1xPF':>4} {'1xNetR':>7} {'1xSh':>5} | {'2xWR':>4} {'2xPF':>4} {'2xNetR':>7} {'2xAvgR':>7} {'2xSh':>5} {'2xDD':>5} | {'Pre/Post2x':>13} | {'Blk(n/WR/AvgR/SumR)'}")
        print("-" * 124)
        base_r2 = simulate_uso(uso_md, base_sig, init_equity=100000.0, cost_bps_rt=10.0, **cfg)
        base_tdf2 = base_r2["trades_df"]
        base_tr2 = len(base_tdf2)
        for vname in vlist:
            sv = apply_sr_signal_filter(base_sig, uso_sr, vname, tp_atr_mult=tp_arr)
            r1 = simulate_uso(uso_md, sv, init_equity=100000.0, cost_bps_rt=5.0, **cfg)
            r2 = simulate_uso(uso_md, sv, init_equity=100000.0, cost_bps_rt=10.0, **cfg)
            assert float(r1["reconcile_diff"]) < 1e-5 and float(r2["reconcile_diff"]) < 1e-5
            m1, m2 = _extract_row(r1), _extract_row(r2)
            m2["avg_r"] = round(float(r2["trades_df"]["r_mult"].mean()), 4) if len(r2["trades_df"]) else 0.0
            m2["ret_pct"] = round((m2["tr"] / max(base_tr2, 1)) * 100.0, 1)
            fk = _compute_uso_blocked_forensics(uso_sr, base_tdf2, sv)
            b = fk["blocked"]
            out[key][vname] = {"1x": m1, "2x": m2, "forensics_2x": fk}
            print(
                f"{vname:<26} | {m2['tr']:>4} {m2['ret_pct']:>5.1f} | {m1['pf']:>4.2f} {m1['net_r']:>+7.2f} {m1['sh']:>+5.2f} | "
                f"{m2['wr']:>4.1f} {m2['pf']:>4.2f} {m2['net_r']:>+7.2f} {m2['avg_r']:>+7.4f} {m2['sh']:>+5.2f} {m2['dd']:>5.2f} | "
                f"{m2['pre20_r']:>+5.1f}/{m2['post20_r']:>+6.1f} | {b['n']:>3} / {b['wr']:>4.1f}% / {b['avg_r']:>+6.3f} / {b['sum_r']:>+6.2f}R"
            )

    # =========================================================================
    # STRATEGY 3: Cross-Asset 80h — 4 US ETFs + 3-CFD Control (`2014-01 .. 2024-06`)
    # =========================================================================
    uso_cache = (uso_sr, uso_fri)
    ca_assets: Dict[str, Tuple[pd.DataFrame, USOMarketData]] = {}
    for sym in ETF_4_SYMS + CFD_3_SYMS:
        hdf, fref = build_asset_dev_with_sr(sym, uso_cache)
        md = prepare_uso_market_data(hdf, timeframe="H1", atr_col="atr_sim", fri_1545_ref=fref)
        ca_assets[sym] = (hdf, md)

    def _run_basket_sr(syms: List[str], out_key: str, title: str, record_per_sym: bool = False) -> None:
        print(f"\n--- {title} (2014-01 .. 2024-06 DEV, Zero BE, Fri 15:45 NY Flat) ---")
        print(f"{'Variant':<26} | {'Tr':>4} | {'1xPF':>4} {'1xNetR':>7} {'1xSh':>5} {'1xCAGR':>6} | {'2xPF':>4} {'2xNetR':>7} {'2xSh':>5} {'2xDD':>5} {'Pre/Post2x':>13} | {'ImpPF/Sh':>8} | {'Blk(n/WR/AvgR/SumR)'}")
        print("-" * 124)

        base_tdfs: Dict[str, pd.DataFrame] = {}
        base_m2: Dict[str, Dict[str, Any]] = {}
        for sym in syms:
            df_s, md_s = ca_assets[sym]
            sp = ASSET_SPECS[sym]
            mn = 0.18 if sp["kind"] == "ETF" else float(sp["max_not"])
            r_b = simulate_uso(md_s, df_s["sig_80h"].to_numpy(dtype=np.int8), sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=mn, cost_bps_rt=float(sp["cost_2x"]), atr_col="atr_sim")
            base_tdfs[sym] = r_b["trades_df"]
            base_m2[sym] = _extract_row(r_b)

        for vname in SR_VARIANTS:
            eqs1, ress1, eqs2, ress2 = [], [], [], []
            imp_pf, imp_sh, imp_nr = 0, 0, 0
            blk_r_all, blk_d_all, kpt_r_all = [], [], []
            for sym in syms:
                df_s, md_s = ca_assets[sym]
                sp = ASSET_SPECS[sym]
                mn = 0.18 if sp["kind"] == "ETF" else float(sp["max_not"])
                b_sig = df_s["sig_80h"].to_numpy(dtype=np.int8)
                tp_arr = np.full(len(df_s), 2.5, dtype=np.float64)
                sv = apply_sr_signal_filter(b_sig, df_s, vname, tp_atr_mult=tp_arr)

                r1 = simulate_uso(md_s, sv, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=mn, cost_bps_rt=float(sp["cost_1x"]), atr_col="atr_sim")
                r2 = simulate_uso(md_s, sv, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=mn, cost_bps_rt=float(sp["cost_2x"]), atr_col="atr_sim")
                eqs1.append(r1["eq_series"]); ress1.append(r1)
                eqs2.append(r2["eq_series"]); ress2.append(r2)

                m2_s = _extract_row(r2)
                if m2_s["pf"] > base_m2[sym]["pf"]:
                    imp_pf += 1
                if m2_s["sh"] > base_m2[sym]["sh"]:
                    imp_sh += 1
                if m2_s["net_r"] > base_m2[sym]["net_r"]:
                    imp_nr += 1
                if record_per_sym:
                    out["strategy_3a_per_etf_2x"].setdefault(sym, {})[vname] = m2_s

                # Blocked-trade forensics on this symbol
                tdf_b = base_tdfs[sym]
                if not tdf_b.empty:
                    ts_idx = {pd.Timestamp(ts): idx for idx, ts in enumerate(pd.to_datetime(df_s["time"], utc=True))}
                    ets = pd.to_datetime(tdf_b["entry_time"], utc=True)
                    is_blk = np.array([int(sv[ts_idx[et] - 1]) == 0 for et in ets], dtype=bool)
                    rv = tdf_b["r_mult"].to_numpy(dtype=np.float64)
                    dv = tdf_b["direction"].to_numpy(dtype=np.int8)
                    blk_r_all.append(rv[is_blk]); blk_d_all.append(dv[is_blk]); kpt_r_all.append(rv[~is_blk])

            p1 = _compute_portfolio_daily_metrics(eqs1, ress1)
            p2 = _compute_portfolio_daily_metrics(eqs2, ress2)
            br = np.concatenate(blk_r_all) if blk_r_all else np.empty(0, dtype=np.float64)
            bd = np.concatenate(blk_d_all) if blk_d_all else np.empty(0, dtype=np.int8)
            kr = np.concatenate(kpt_r_all) if kpt_r_all else np.empty(0, dtype=np.float64)
            fk = {
                "blocked": _forensics_stats(br),
                "blocked_long": _forensics_stats(br[bd > 0]) if len(br) else _forensics_stats(br),
                "blocked_short": _forensics_stats(br[bd < 0]) if len(br) else _forensics_stats(br),
                "kept": _forensics_stats(kr),
            }
            b = fk["blocked"]
            out[out_key][vname] = {
                "1x": p1, "2x": p2,
                "n_imp_pf": imp_pf, "n_imp_sh": imp_sh, "n_imp_net_r": imp_nr,
                "forensics_2x": fk,
            }
            print(
                f"{vname:<26} | {p2['tr']:>4} | {p1['pf_sum']:>4.2f} {p1['net_r']:>+7.2f} {p1['sh']:>+5.2f} {p1['cagr']:>+6.2f} | "
                f"{p2['pf_sum']:>4.2f} {p2['net_r']:>+7.2f} {p2['sh']:>+5.2f} {p2['dd']:>5.2f} {p2['pre20_r']:>+5.1f}/{p2['post20_r']:>+6.1f} | "
                f"{imp_pf}/{len(syms)} & {imp_sh}/{len(syms)} | {b['n']:>3} / {b['wr']:>4.1f}% / {b['avg_r']:>+6.3f} / {b['sum_r']:>+6.2f}R"
            )

    _run_basket_sr(ETF_4_SYMS, "strategy_3a_cross_etf4", "STRATEGY 3A: CROSS-ASSET 80h — 4 US ETFs (VOO, XLK, TLT, USO)", record_per_sym=True)
    _run_basket_sr(CFD_3_SYMS, "strategy_3b_cross_cfd3", "STRATEGY 3B: CROSS-ASSET 80h — 3-CFD CONTROL (XAUUSD, USDJPY, EURJPY)", record_per_sym=False)

    out["meta"]["runtime_sec"] = round(time.time() - t0, 2)
    clean_out = _sanitize_json(out)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean_out, fh, indent=2, allow_nan=False)
    print(f"\n[SAVED] {OUT_JSON} (zero NaN/Inf, elapsed {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
