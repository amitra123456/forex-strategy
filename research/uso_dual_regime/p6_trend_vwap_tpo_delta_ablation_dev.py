r"""
Phase 6 Dev Ablation: Anchored VWAP, True TPO Market Profile & M15/M5 Delta Flow
================================================================================
Strictly Dev-only (`< 2024-07-01 UTC` firewall) evaluation testing whether adding:
  1. Anchored VWAP (Daily, Weekly, Box-Anchor Swing VWAP & Weekly-VWAP failure exit)
  2. True Non-Parametric TPO Market Profile (Prior-Day & Prior-Week POC / VAH / VAL + migration)
  3. M15 / M5-derived CVD & Bar Delta Flow (scale-free CLV*vol ratios & z-scored CVD)
improves Trend Following (`USO sig_t1`, `USO 80h`, and the 7-Asset Cross-Asset 80h Desk)
across `1x` & `2x` transaction costs without merely starving trade count.

Hard Governance Invariants:
  - Strict Holdout Firewall (`< 2024-07-01 UTC`): Holdout bars are NEVER loaded or peeked.
  - Permanent GEMINI.md rules: Zero breakeven, Sunday blackout (< Mon 00:00 UTC),
    Mandatory Friday 15:45 NY auto-liquidation.
  - Zero edits to `trading/` or `scripts/`.

Run:
  python research/uso_dual_regime/p6_trend_vwap_tpo_delta_ablation_dev.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.uso_dual_regime.uso_sim_core import (  # noqa: E402
    TRADE_COLUMNS,
    USOMarketData,
    compute_sim_metrics,
    parse_tp_tiers,
    prepare_uso_market_data,
    simulate_uso,
    split_tranche_shares,
)
from research.uso_dual_regime.uso_sleeve_signals import deterministic_mon_thu_next_bar_mask  # noqa: E402

NY_TZ = ZoneInfo("America/New_York")
DEV_END_UTC = pd.Timestamp("2024-07-01 00:00:00+00:00")
EVAL_START_UTC = pd.Timestamp("2014-01-01 00:00:00+00:00")
OUT_JSON = PROJECT_ROOT / "data" / "uso_dual_regime" / "p6_trend_vwap_tpo_delta_dev.json"

ASSET_SPECS: Dict[str, Dict[str, Any]] = {
    "USO": {"kind": "ETF", "path": "data/uso_dual_regime/USO_M15.parquet", "vol_col": "tick_volume", "cost_1x": 5.0, "cost_2x": 10.0, "max_not": 0.50},
    "VOO": {"kind": "ETF", "path": "data/etf_strategy_study/VOO_M15.parquet", "vol_col": "tick_volume", "cost_1x": 5.0, "cost_2x": 10.0, "max_not": 0.18},
    "XLK": {"kind": "ETF", "path": "data/etf_strategy_study/XLK_M15.parquet", "vol_col": "tick_volume", "cost_1x": 5.0, "cost_2x": 10.0, "max_not": 0.18},
    "TLT": {"kind": "ETF", "path": "data/etf_strategy_study/TLT_M15.parquet", "vol_col": "tick_volume", "cost_1x": 5.0, "cost_2x": 10.0, "max_not": 0.18},
    "XAUUSD": {"kind": "CFD", "path": "data/historical_12y/XAUUSD_M15_12Y_2014_2026.parquet", "vol_col": "volume", "cost_1x": 2.0, "cost_2x": 4.0, "max_not": 20.0},
    "USDJPY": {"kind": "CFD", "path": "data/historical_12y/USDJPY_M15_12Y_2014_2026.parquet", "vol_col": "volume", "cost_1x": 2.0, "cost_2x": 4.0, "max_not": 20.0},
    "EURJPY": {"kind": "CFD", "path": "data/historical_12y/EURJPY_M15_12Y_2014_2026.parquet", "vol_col": "volume", "cost_1x": 2.0, "cost_2x": 4.0, "max_not": 20.0},
}


# ---------------------------------------------------------------------------
# True Non-Parametric TPO Market Profile (OHLC Histogram, Zero Volume)
# ---------------------------------------------------------------------------

def _compute_session_tpo_profile(lows: np.ndarray, highs: np.ndarray, n_bins: int = 40) -> Tuple[float, float, float]:
    """Computes Steidlmayer/CBOT 70% TPO Value Area (POC, VAH, VAL) purely from M15 [low, high]."""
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

    # Modal bin tie-break: closest to session midpoint
    top_bins = np.where(counts == max_cnt)[0]
    mid_bin = 0.5 * (n_bins - 1)
    poc_idx = int(top_bins[np.argmin(np.abs(top_bins - mid_bin))])
    poc_px = s_lo + (poc_idx + 0.5) * step

    # Expand outward from POC picking higher-count side until >= 70% of TPO prints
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
            # Exact tie: add whichever side is still available (or both if equal distance)
            if lo_i > 0:
                lo_i -= 1
                acc += float(counts[lo_i])
            if hi_i < n_bins - 1 and acc < target:
                hi_i += 1
                acc += float(counts[hi_i])

    val_px = s_lo + float(lo_i) * step
    vah_px = s_lo + float(hi_i + 1) * step
    return float(poc_px), float(vah_px), float(val_px)


# ---------------------------------------------------------------------------
# Strictly Causal M15 -> H1 Resampler + Anchored VWAP + TPO + Delta Flow
# ---------------------------------------------------------------------------

def _load_m15_dev(sym: str, end_utc: pd.Timestamp = DEV_END_UTC) -> pd.DataFrame:
    spec = ASSET_SPECS[sym]
    df = pd.read_parquet(PROJECT_ROOT / spec["path"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df[(df["time"] >= pd.Timestamp("2013-01-01 00:00:00+00:00")) & (df["time"] < end_utc)].copy()
    df = df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    assert df["time"].max() < end_utc, f"Holdout firewall violation on {sym}!"

    vcol = spec["vol_col"]
    df["vol"] = np.maximum(pd.to_numeric(df[vcol], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64), 1.0)
    ny_ts = df["time"].dt.tz_convert(NY_TZ)
    df["ny_date"] = ny_ts.dt.strftime("%Y-%m-%d")
    df["ny_wd"] = ny_ts.dt.weekday.astype(np.int32)
    df["ny_hr"] = ny_ts.dt.hour.astype(np.int32)
    df["ny_min"] = ny_ts.dt.minute.astype(np.int32)

    if spec["kind"] == "ETF":
        ny_m = df["ny_hr"] * 60 + df["ny_min"]
        df = df[(df["time"].dt.weekday < 5) & (df["ny_wd"] < 5) & (ny_m >= 570) & (ny_m < 960)].reset_index(drop=True)
        # Session key is US NY date
        df["sess_date"] = df["ny_date"]
        df["h1_bucket"] = df["ny_date"] + "_" + df["ny_hr"].astype(str).str.zfill(2)
    else:
        # 24h FX/Gold: NY 17:00 rollover defines cohesive Tokyo->London->NY session (`+7h NY`)
        fx_sess_ts = (df["time"].dt.tz_convert(NY_TZ) + pd.Timedelta(hours=7))
        df["sess_date"] = fx_sess_ts.dt.strftime("%Y-%m-%d")
        df["h1_bucket"] = df["time"].dt.floor("h")

    sess_dt = pd.to_datetime(df["sess_date"])
    iso = sess_dt.dt.isocalendar()
    df["iso_week_key"] = (iso.year.astype(np.int64) * 100 + iso.week.astype(np.int64))
    return df


def _build_fri_1545_ref_from_m15(m15: pd.DataFrame) -> Dict[str, float]:
    """Exact Friday 15:45 NY open (or last Friday bar on early close) for exact Friday auto-liquidation."""
    fri = m15[m15["ny_wd"] == 4].copy()
    if fri.empty:
        return {}
    f1545 = fri[(fri["ny_hr"] == 15) & (fri["ny_min"] == 45)].groupby("ny_date")["open"].first()
    flast = fri.groupby("ny_date")["open"].last()
    comb = f1545.combine_first(flast)
    return {str(k): float(v) for k, v in comb.items() if math.isfinite(float(v))}


def build_asset_h1_with_auction(sym: str, end_utc: pd.Timestamp = DEV_END_UTC) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Resamples M15 -> H1, builds exact live `80h` (or `USO sig_t1` / `sig_uso_80h`) signals,
    and attaches strictly causal Anchored VWAP, shifted True TPO Profile, and M15 CVD / Delta Flow.
    """
    spec = ASSET_SPECS[sym]
    is_etf = (spec["kind"] == "ETF")
    m15 = _load_m15_dev(sym, end_utc=end_utc)
    fri_ref = _build_fri_1545_ref_from_m15(m15)

    # M15 typical price * vol and M15 CLV * vol (delta proxy)
    o_m = m15["open"].to_numpy(dtype=np.float64)
    h_m = m15["high"].to_numpy(dtype=np.float64)
    l_m = m15["low"].to_numpy(dtype=np.float64)
    c_m = m15["close"].to_numpy(dtype=np.float64)
    v_m = m15["vol"].to_numpy(dtype=np.float64)
    tp_m = (h_m + l_m + c_m) / 3.0
    rng_m = h_m - l_m
    clv_m = np.where(rng_m > 1e-12, (2.0 * c_m - h_m - l_m) / np.maximum(rng_m, 1e-12), 0.0)
    m15["tpv"] = tp_m * v_m
    m15["bar_delta"] = clv_m * v_m

    # Aggregate M15 -> H1 causally
    h1 = (
        m15.groupby("h1_bucket", sort=False)
        .agg(
            time=("time", "first"),
            ny_date=("ny_date", "first"),
            ny_wd=("ny_wd", "first"),
            ny_hr=("ny_hr", "first"),
            sess_date=("sess_date", "first"),
            iso_week_key=("iso_week_key", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            vol=("vol", "sum"),
            tpv=("tpv", "sum"),
            h1_delta=("bar_delta", "sum"),
        )
        .reset_index(drop=True)
        .sort_values("time")
        .reset_index(drop=True)
    )

    # For USO: enforce exact 1:1 timestamps, OHLC, atr14, sig_t1, sig_uso_80h from Stage 3 `dev_h1_sleeve_signals.parquet`
    if sym == "USO":
        dev_uso = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "dev_h1_sleeve_signals.parquet")
        dev_uso["time"] = pd.to_datetime(dev_uso["time"], utc=True)
        dev_uso = dev_uso[dev_uso["time"] < end_utc].sort_values("time").reset_index(drop=True)
        # Keep auction columns aggregated from M15 matched by exact (ny_date, ny_hr) / time
        auc_cols = ["time", "sess_date", "iso_week_key", "vol", "tpv", "h1_delta"]
        h1_full = h1.copy()
        # Note: compute cumulative VWAPs and TPO on full 2013..end_utc H1/M15 first, then join onto dev_uso (`>=2014`)
        h1_work = h1_full
    else:
        h1_work = h1

    # 1. Causal Session & Weekly Anchored VWAPs (strictly forward inside session/week)
    cum_tpv_d = h1_work.groupby("sess_date", sort=False)["tpv"].cumsum()
    cum_v_d = h1_work.groupby("sess_date", sort=False)["vol"].cumsum()
    d_vwap = cum_tpv_d / np.maximum(cum_v_d, 1e-9)

    cum_tpv_w = h1_work.groupby("iso_week_key", sort=False)["tpv"].cumsum()
    cum_v_w = h1_work.groupby("iso_week_key", sort=False)["vol"].cumsum()
    w_vwap = cum_tpv_w / np.maximum(cum_v_w, 1e-9)

    # 2. Causal Box-Anchor Swing VWAP (anchored to prior N-bar lowest-low / highest-high `[i-chan .. i-1]`)
    chan_n = 24 if is_etf else 80
    tpv_arr = h1_work["tpv"].to_numpy(dtype=np.float64)
    vol_arr = h1_work["vol"].to_numpy(dtype=np.float64)
    hi_arr = h1_work["high"].to_numpy(dtype=np.float64)
    lo_arr = h1_work["low"].to_numpy(dtype=np.float64)
    pref_tpv = np.concatenate([[0.0], np.cumsum(tpv_arr)])
    pref_vol = np.concatenate([[0.0], np.cumsum(vol_arr)])
    n_h1 = len(h1_work)
    avwap_long = np.full(n_h1, np.nan, dtype=np.float64)
    avwap_short = np.full(n_h1, np.nan, dtype=np.float64)
    for i in range(chan_n, n_h1):
        start_w = i - chan_n
        j_lo = start_w + int(np.argmin(lo_arr[start_w:i]))
        j_hi = start_w + int(np.argmax(hi_arr[start_w:i]))
        vl = pref_vol[i + 1] - pref_vol[j_lo]
        vs = pref_vol[i + 1] - pref_vol[j_hi]
        avwap_long[i] = (pref_tpv[i + 1] - pref_tpv[j_lo]) / max(vl, 1e-9)
        avwap_short[i] = (pref_tpv[i + 1] - pref_tpv[j_hi]) / max(vs, 1e-9)

    # 3. True TPO Market Profile (Computed on COMPLETED M15 sessions/weeks and strictly shifted by 1!)
    d_prof_rows: List[Dict[str, Any]] = []
    for sd, grp in m15.groupby("sess_date", sort=True):
        poc, vah, val = _compute_session_tpo_profile(grp["low"].to_numpy(dtype=np.float64), grp["high"].to_numpy(dtype=np.float64))
        d_prof_rows.append({"sess_date": sd, "poc": poc, "vah": vah, "val": val})
    d_prof = pd.DataFrame(d_prof_rows).sort_values("sess_date").reset_index(drop=True)
    d_prof["prev_d_poc"] = d_prof["poc"].shift(1)
    d_prof["prev_d_vah"] = d_prof["vah"].shift(1)
    d_prof["prev_d_val"] = d_prof["val"].shift(1)
    d_prof["prev_2d_poc"] = d_prof["poc"].shift(2)

    w_prof_rows: List[Dict[str, Any]] = []
    for wk, grp in m15.groupby("iso_week_key", sort=True):
        poc, vah, val = _compute_session_tpo_profile(grp["low"].to_numpy(dtype=np.float64), grp["high"].to_numpy(dtype=np.float64))
        w_prof_rows.append({"iso_week_key": wk, "poc": poc, "vah": vah, "val": val})
    w_prof = pd.DataFrame(w_prof_rows).sort_values("iso_week_key").reset_index(drop=True)
    w_prof["prev_w_poc"] = w_prof["poc"].shift(1)
    w_prof["prev_w_vah"] = w_prof["vah"].shift(1)
    w_prof["prev_w_val"] = w_prof["val"].shift(1)

    h1_work["d_vwap"] = d_vwap
    h1_work["w_vwap"] = w_vwap
    h1_work["avwap_swing_long"] = avwap_long
    h1_work["avwap_swing_short"] = avwap_short
    h1_work = h1_work.merge(d_prof[["sess_date", "prev_d_poc", "prev_d_vah", "prev_d_val", "prev_2d_poc"]], on="sess_date", how="left")
    h1_work = h1_work.merge(w_prof[["iso_week_key", "prev_w_poc", "prev_w_vah", "prev_w_val"]], on="iso_week_key", how="left")

    # 4. Causal ATR, Trend z-score & M15 CVD / Delta Flow
    c = h1_work["close"].astype(np.float64)
    h = h1_work["high"].astype(np.float64)
    l = h1_work["low"].astype(np.float64)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_n = 14 if is_etf else 20
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    h1_work["atr_calc"] = atr

    h1_work["d_vwap_dist_atr"] = (c - h1_work["d_vwap"]) / (atr + 1e-9)
    h1_work["w_vwap_dist_atr"] = (c - h1_work["w_vwap"]) / (atr + 1e-9)
    h1_work["w_vwap_slope"] = (h1_work["w_vwap"] - h1_work["w_vwap"].shift(4)) / (atr + 1e-9)

    h1_delta_s = h1_work["h1_delta"].astype(np.float64)
    h1_work["delta_ratio_h1"] = h1_delta_s / np.maximum(h1_work["vol"].astype(np.float64), 1e-9)
    delta_sd = h1_delta_s.rolling(140, min_periods=35).std()
    h1_work["cvd_4h_z"] = h1_delta_s.rolling(4, min_periods=4).sum() / (delta_sd * math.sqrt(4.0) + 1e-9)
    k_1d = 7 if is_etf else 24
    h1_work["cvd_24h_z"] = h1_delta_s.rolling(k_1d, min_periods=k_1d).sum() / (delta_sd * math.sqrt(float(k_1d)) + 1e-9)

    # 5. Exact Strategy Baseline Signals (`sig_80h` and `sig_t1` for USO)
    if sym == "USO":
        dev_ny = pd.to_datetime(dev_uso["time"], utc=True).dt.tz_convert(NY_TZ)
        dev_uso["ny_key"] = dev_ny.dt.strftime("%Y-%m-%d") + "_" + dev_ny.dt.hour.astype(str).str.zfill(2)
        h1_work["ny_key"] = h1_work["ny_date"].astype(str) + "_" + h1_work["ny_hr"].astype(int).astype(str).str.zfill(2)
        keep_auc = [
            "ny_key", "d_vwap", "w_vwap", "avwap_swing_long", "avwap_swing_short",
            "d_vwap_dist_atr", "w_vwap_dist_atr", "w_vwap_slope",
            "prev_d_poc", "prev_d_vah", "prev_d_val", "prev_2d_poc",
            "prev_w_poc", "prev_w_vah", "prev_w_val",
            "h1_delta", "delta_ratio_h1", "cvd_4h_z", "cvd_24h_z",
        ]
        merged = dev_uso.merge(h1_work[keep_auc], on="ny_key", how="left")
        assert len(merged) == len(dev_uso) and int(merged["w_vwap"].isna().sum()) == 0, "USO H1 auction merge gap!"
        merged["atr_sim"] = merged["atr14"]
        merged["sig_80h"] = merged["sig_uso_80h"].astype(np.int8)
        # Keep exact Stage 3 USO fri_1545_ref
        f_ref_df = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "uso_fri_1545_ref.parquet")
        fri_ref_uso = {str(r["ny_date"]): float(r["fri_1545_open"]) for _, r in f_ref_df.iterrows()}
        return merged.reset_index(drop=True), fri_ref_uso

    # Non-USO assets: match `cross_asset_80h_breakout_bot.py` parameters (`ETF` vs `CFD`)
    m20_n = 140 if is_etf else 480
    m60_n = 420 if is_etf else 1440
    log_c = np.log(np.maximum(c, 1e-9))
    r_vol = log_c.diff(1).rolling(atr_n * 5, min_periods=atr_n * 2).std()
    m20_z = (log_c - log_c.shift(m20_n)) / (r_vol * math.sqrt(float(m20_n)) + 1e-9)
    m60_z = (log_c - log_c.shift(m60_n)) / (r_vol * math.sqrt(float(m60_n)) + 1e-9)
    trend_z = 0.5 * m20_z + 0.5 * m60_z

    hi_ch = h.shift(1).rolling(chan_n, min_periods=chan_n).max().to_numpy(dtype=np.float64)
    lo_ch = l.shift(1).rolling(chan_n, min_periods=chan_n).min().to_numpy(dtype=np.float64)
    c_arr = c.to_numpy(dtype=np.float64)
    tz_arr = trend_z.to_numpy(dtype=np.float64)

    if is_etf:
        win_mask = deterministic_mon_thu_next_bar_mask(h1_work)
    else:
        # 24H CFDs: bar t decision executes on bar t+1 open in Mon-Thu 06:00-16:00 UTC
        nxt_ts = h1_work["time"].shift(-1)
        nxt_wd = nxt_ts.dt.weekday.fillna(6).to_numpy(dtype=np.int32)
        nxt_hr = nxt_ts.dt.hour.fillna(0).to_numpy(dtype=np.int32)
        win_mask = (nxt_wd < 4) & (nxt_hr >= 6) & (nxt_hr <= 16)

    sig_80h = np.zeros(n_h1, dtype=np.int8)
    sig_80h[np.isfinite(hi_ch) & np.isfinite(tz_arr) & (c_arr > hi_ch) & (tz_arr > 0.30) & win_mask] = 1
    sig_80h[np.isfinite(lo_ch) & np.isfinite(tz_arr) & (c_arr < lo_ch) & (tz_arr < -0.30) & win_mask] = -1

    h1_work["atr_sim"] = h1_work["atr_calc"]
    h1_work["sig_80h"] = sig_80h
    h1_work = h1_work[h1_work["time"] >= EVAL_START_UTC].copy().reset_index(drop=True)
    return h1_work, fri_ref


# ---------------------------------------------------------------------------
# Filter & Exit Variant Builder
# ---------------------------------------------------------------------------

FILTER_NAMES = [
    "00_BASE",
    "01_DVWAP_ALIGN",
    "02_WVWAP_ALIGN",
    "03_WVWAP_ALIGN_SLOPE",
    "04_WVWAP_NO_OVEREXT",
    "05_AVWAP_SWING",
    "06_TPO_DAY_VA",
    "07_TPO_WEEK_VA",
    "08_TPO_POC_MIG",
    "09_TPO_DAY_OR_POC",
    "10_DELTA_BAR_POS",
    "11_CVD_1D_ALIGN",
    "12_CVD_4H_ALIGN",
    "13_VOTE_2OF3",
    "14_ALL_3OF3",
]


def apply_filter(df: pd.DataFrame, base_sig: np.ndarray, fname: str) -> np.ndarray:
    if fname == "00_BASE":
        return base_sig.copy()

    d = base_sig.astype(np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    dvwap = df["d_vwap_dist_atr"].to_numpy(dtype=np.float64)
    wvwap = df["w_vwap_dist_atr"].to_numpy(dtype=np.float64)
    wslope = df["w_vwap_slope"].to_numpy(dtype=np.float64)
    av_l = df["avwap_swing_long"].to_numpy(dtype=np.float64)
    av_s = df["avwap_swing_short"].to_numpy(dtype=np.float64)

    p_dvah = df["prev_d_vah"].to_numpy(dtype=np.float64)
    p_dval = df["prev_d_val"].to_numpy(dtype=np.float64)
    p_wvah = df["prev_w_vah"].to_numpy(dtype=np.float64)
    p_wval = df["prev_w_val"].to_numpy(dtype=np.float64)
    p_dpoc = df["prev_d_poc"].to_numpy(dtype=np.float64)
    p_2dpoc = df["prev_2d_poc"].to_numpy(dtype=np.float64)

    drat = df["delta_ratio_h1"].to_numpy(dtype=np.float64)
    cvd4 = df["cvd_4h_z"].to_numpy(dtype=np.float64)
    cvd24 = df["cvd_24h_z"].to_numpy(dtype=np.float64)

    m_wvwap = np.isfinite(wvwap) & ((d * wvwap) >= 0.0)
    m_tpo_d = ((d > 0) & np.isfinite(p_dvah) & (cl > p_dvah)) | ((d < 0) & np.isfinite(p_dval) & (cl < p_dval))
    m_cvd_1d = np.isfinite(cvd24) & ((d * cvd24) >= 0.0)

    if fname == "01_DVWAP_ALIGN":
        keep = np.isfinite(dvwap) & ((d * dvwap) >= 0.0)
    elif fname == "02_WVWAP_ALIGN":
        keep = m_wvwap
    elif fname == "03_WVWAP_ALIGN_SLOPE":
        keep = m_wvwap & np.isfinite(wslope) & ((d * wslope) >= 0.0)
    elif fname == "04_WVWAP_NO_OVEREXT":
        keep = np.isfinite(wvwap) & ((d * wvwap) >= 0.0) & ((d * wvwap) <= 3.0)
    elif fname == "05_AVWAP_SWING":
        keep = ((d > 0) & np.isfinite(av_l) & (cl >= av_l)) | ((d < 0) & np.isfinite(av_s) & (cl <= av_s))
    elif fname == "06_TPO_DAY_VA":
        keep = m_tpo_d
    elif fname == "07_TPO_WEEK_VA":
        keep = ((d > 0) & np.isfinite(p_wvah) & (cl > p_wvah)) | ((d < 0) & np.isfinite(p_wval) & (cl < p_wval))
    elif fname == "08_TPO_POC_MIG":
        keep = np.isfinite(p_dpoc) & np.isfinite(p_2dpoc) & ((d * (p_dpoc - p_2dpoc)) >= 0.0)
    elif fname == "09_TPO_DAY_OR_POC":
        m_poc = np.isfinite(p_dpoc) & np.isfinite(p_2dpoc) & ((d * (p_dpoc - p_2dpoc)) >= 0.0)
        keep = m_tpo_d | m_poc
    elif fname == "10_DELTA_BAR_POS":
        keep = np.isfinite(drat) & ((d * drat) >= 0.15)
    elif fname == "11_CVD_1D_ALIGN":
        keep = m_cvd_1d
    elif fname == "12_CVD_4H_ALIGN":
        keep = np.isfinite(cvd4) & ((d * cvd4) >= 0.25)
    elif fname == "13_VOTE_2OF3":
        votes = m_wvwap.astype(np.int32) + m_tpo_d.astype(np.int32) + m_cvd_1d.astype(np.int32)
        keep = votes >= 2
    elif fname == "14_ALL_3OF3":
        keep = m_wvwap & m_tpo_d & m_cvd_1d
    else:
        raise ValueError(f"Unknown filter: {fname}")

    return np.where((base_sig != 0) & keep, base_sig, 0).astype(np.int8)


def simulate_with_optional_dir_exit(
    md: USOMarketData,
    signals: np.ndarray,
    *,
    sl_atr_mult: float,
    tp_tiers: Optional[Sequence[Tuple[Optional[float], float]]],
    trail_mult: Optional[float],
    risk_pct: float,
    max_notional_frac: float,
    cost_bps_rt: float,
    atr_col: str,
    dir_exit_ref: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Reuses `uso_sim_core.simulate_uso` directly when `dir_exit_ref is None`.
    When `dir_exit_ref` (`w_vwap` or `prev_d_poc`) is given, executes the exact same rules
    plus directional exit at `t` open if `pos.d * (close[t-1] - dir_exit_ref[t-1]) < 0` (`bars_held >= 1`).
    """
    if dir_exit_ref is None:
        return simulate_uso(
            md,
            signals,
            sl_atr_mult=sl_atr_mult,
            tp_tiers=tp_tiers,
            trail_mult=trail_mult,
            risk_pct=risk_pct,
            max_notional_frac=max_notional_frac,
            init_equity=100000.0,
            cost_bps_rt=cost_bps_rt,
            atr_col=atr_col,
        )

    # Direction-aware exit simulation mirroring `uso_sim_core.simulate_uso` bar loop
    half_cost = (float(cost_bps_rt) * 0.5) / 10000.0
    parsed = parse_tp_tiers(tp_tiers=tp_tiers)
    tier_w = [w for _, _, w in parsed]
    eff_trail = float(trail_mult) if (trail_mult and trail_mult > 0.0) else 0.0

    n = md.n
    sig_l = np.asarray(signals, dtype=np.int8).tolist()
    atr_l = md.df_cols[atr_col].tolist()
    ref_l = np.asarray(dir_exit_ref, dtype=np.float64).tolist()
    o_l, h_l, l_l, c_l = md.o, md.h, md.l, md.c
    times_l, ny_dates_l = md.times_list, md.ny_dates_str
    ny_wd_l, ny_hr_l, utc_wd_l = md.ny_wd, md.ny_hr, md.utc_wd
    last_b_l, fri_b_l, pre_w_l, fri_ref_l = md.is_last_of_day, md.is_fri_liq, md.is_pre_wknd_holiday, md.fri_ref_px

    eq = 100000.0
    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    daily_mtm: Dict[str, float] = {}
    tid = 0

    def _close_tr(p: Dict[str, Any], tier_idx: int, sh: int, raw_px: float, ts: pd.Timestamp, rsn: str) -> float:
        d = p["d"]
        ex = raw_px * (1.0 - d * half_cost)
        gr = d * sh * (raw_px - p["raw_entry_px"])
        cs = sh * (p["raw_entry_px"] + raw_px) * half_cost
        nt = d * sh * (ex - p["entry_px"])
        p["rem_shares"] -= sh
        p["fills"].append({"tier_idx": tier_idx, "shares": sh, "exit_px": ex, "gross_pnl": gr, "cost_usd": cs, "net_pnl": nt, "reason": rsn})
        return nt

    def _close_all(p: Dict[str, Any], raw_px: float, ts: pd.Timestamp, rsn: str) -> float:
        rem = p["rem_shares"]
        if rem <= 0:
            return 0.0
        ft = 0
        for tr in p["tranches"]:
            if tr["shares"] > 0:
                if ft == 0:
                    ft = tr["tier_idx"]
                tr["shares"] = 0
        return _close_tr(p, ft, rem, raw_px, ts, rsn)

    def _fin(p: Dict[str, Any], ts: pd.Timestamp, d_str: str) -> Dict[str, Any]:
        tot = p["total_shares"]
        gr = sum(f["gross_pnl"] for f in p["fills"])
        cs = sum(f["cost_usd"] for f in p["fills"])
        nt = sum(f["net_pnl"] for f in p["fills"])
        ru = p["risk_usd"]
        return {
            "trade_id": p["trade_id"],
            "entry_time": p["entry_time"],
            "exit_time": ts,
            "entry_ny_date": p["entry_ny_date"],
            "exit_ny_date": d_str,
            "direction": p["d"],
            "raw_entry_px": p["raw_entry_px"],
            "entry_px": p["entry_px"],
            "sl_px": p["init_sl_px"],
            "final_sl_px": p["sl_px"],
            "actual_risk_pct": p["actual_risk_pct"],
            "gross_pnl": gr,
            "cost_usd": cs,
            "net_pnl": nt,
            "r_mult": nt / ru if ru > 1e-12 else 0.0,
            "budget_r": nt / p["target_risk_usd"] if p["target_risk_usd"] > 1e-12 else 0.0,
            "hold_bars": p["bars_held"],
            "exit_reason": "+".join(f["reason"] for f in p["fills"]),
            "tp1_hit": any(f["tier_idx"] == 1 and f["reason"].startswith("TP") for f in p["fills"]),
            "tp2_hit": any(f["tier_idx"] == 2 and f["reason"].startswith("TP") for f in p["fills"]),
            "tp3_hit": any(f["tier_idx"] == 3 and f["reason"].startswith("TP") for f in p["fills"]),
        }

    for t in range(n):
        op, hi, lo, cl = o_l[t], h_l[t], l_l[t], c_l[t]
        ts_t, d_str = times_l[t], ny_dates_l[t]
        wd, hr, u_wd = ny_wd_l[t], ny_hr_l[t], utc_wd_l[t]
        is_last_b, is_fri_b, is_pre_w = last_b_l[t], fri_b_l[t], pre_w_l[t]
        was_flat = (pos is None)

        if pos is not None:
            d, sl = pos["d"], pos["sl_px"]
            trailed = (sl != pos["init_sl_px"])
            if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                eq += _close_all(pos, op, ts_t, "TRAIL_GAP" if trailed else "SL_GAP")
                trades.append(_fin(pos, ts_t, d_str))
                pos = None
            else:
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and op >= tp_px) or (d == -1 and op <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            eq += _close_tr(pos, tr["tier_idx"], sh, op, ts_t, f"TP{tr['tier_idx']}_GAP")
                if pos["rem_shares"] == 0:
                    trades.append(_fin(pos, ts_t, d_str))
                    pos = None
                elif t >= 1 and pos["bars_held"] >= 1:
                    rv = ref_l[t - 1]
                    if math.isfinite(rv) and (d * (c_l[t - 1] - rv) < 0.0):
                        eq += _close_all(pos, op, ts_t, "DIR_EXIT")
                        trades.append(_fin(pos, ts_t, d_str))
                        pos = None

        if pos is None and t >= 1 and was_flat:
            sv = sig_l[t - 1]
            if sv != 0 and (u_wd < 5 and wd < 5) and (not is_fri_b) and (not is_pre_w) and op > 0 and eq > 0:
                d = 1 if sv > 0 else -1
                atr_e = atr_l[t - 1]
                entry_px = op * (1.0 + d * half_cost)
                if math.isfinite(atr_e) and atr_e > 1e-9:
                    sl_dist = sl_atr_mult * atr_e
                    sl_px = entry_px - d * sl_dist
                    if sl_px > 0:
                        tot_sh = min(int(math.floor((eq * risk_pct) / sl_dist)), int(math.floor((eq * max_notional_frac) / entry_px)))
                        if tot_sh >= 1:
                            shs = split_tranche_shares(tot_sh, tier_w)
                            trs = [
                                {"tier_idx": ti, "tp_px": (None if m is None else max(0.01, entry_px + d * m * sl_dist)), "shares": s}
                                for (ti, m, _), s in zip(parsed, shs)
                            ]
                            pos = {
                                "trade_id": tid, "d": d, "entry_time": ts_t, "entry_ny_date": d_str,
                                "raw_entry_px": op, "entry_px": entry_px, "init_sl_px": sl_px, "sl_px": sl_px,
                                "atr_entry": atr_e, "best_p": op, "total_shares": tot_sh, "rem_shares": tot_sh,
                                "risk_usd": tot_sh * sl_dist, "target_risk_usd": eq * risk_pct,
                                "actual_risk_pct": (tot_sh * sl_dist / eq) * 100.0,
                                "tranches": trs, "fills": [], "bars_held": 0,
                            }
                            tid += 1

        if pos is not None:
            pos["bars_held"] += 1
            d, sl = pos["d"], pos["sl_px"]
            trailed = (sl != pos["init_sl_px"])
            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                eq += _close_all(pos, sl, ts_t, "TRAIL" if trailed else "SL")
                trades.append(_fin(pos, ts_t, d_str))
                pos = None
            elif is_fri_b:
                rp = fri_ref_l[t]
                eq += _close_all(pos, rp if math.isfinite(rp) else cl, ts_t, "FRI_1545")
                trades.append(_fin(pos, ts_t, d_str))
                pos = None
            else:
                for tr in pos["tranches"]:
                    if tr["shares"] > 0 and tr["tp_px"] is not None:
                        tp_px = tr["tp_px"]
                        if (d == 1 and hi >= tp_px) or (d == -1 and lo <= tp_px):
                            sh = tr["shares"]
                            tr["shares"] = 0
                            eq += _close_tr(pos, tr["tier_idx"], sh, tp_px, ts_t, f"TP{tr['tier_idx']}")
                if pos["rem_shares"] == 0:
                    trades.append(_fin(pos, ts_t, d_str))
                    pos = None
                elif (wd == 4 and is_last_b) or is_pre_w or (t == n - 1):
                    rsn = "FRI_HALF_EOD" if (wd == 4 and is_last_b) else ("WKND_HOLIDAY_EOD" if is_pre_w else "END_SAMPLE")
                    eq += _close_all(pos, cl, ts_t, rsn)
                    trades.append(_fin(pos, ts_t, d_str))
                    pos = None
                elif eff_trail > 0.0:
                    if d == 1:
                        pos["best_p"] = max(pos["best_p"], hi)
                        pos["sl_px"] = max(pos["sl_px"], pos["best_p"] - eff_trail * pos["atr_entry"])
                    else:
                        pos["best_p"] = min(pos["best_p"], lo)
                        pos["sl_px"] = min(pos["sl_px"], pos["best_p"] + eff_trail * pos["atr_entry"])

        unrl = (pos["d"] * pos["rem_shares"] * (cl - pos["entry_px"])) if pos is not None else 0.0
        daily_mtm[d_str] = eq + unrl

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(columns=TRADE_COLUMNS)
    if daily_mtm:
        eq_series = pd.Series(
            list(daily_mtm.values()),
            index=pd.DatetimeIndex(pd.to_datetime(list(daily_mtm.keys()))),
            name="equity",
            dtype=np.float64,
        ).sort_index()
    else:
        eq_series = pd.Series(dtype=np.float64, name="equity")
    metrics = compute_sim_metrics(trades_df, eq_series, init_equity=100000.0)
    return {"trades_df": trades_df, "eq_series": eq_series, "metrics": metrics}


def _extract_row(res: Dict[str, Any]) -> Dict[str, Any]:
    m = res["metrics"]
    tdf = res["trades_df"]
    pre_r = float(tdf.loc[pd.to_datetime(tdf["entry_time"], utc=True) < pd.Timestamp("2020-05-01T00:00:00+00:00"), "r_mult"].sum()) if len(tdf) > 0 else 0.0
    post_r = float(tdf.loc[pd.to_datetime(tdf["entry_time"], utc=True) >= pd.Timestamp("2020-05-01T00:00:00+00:00"), "r_mult"].sum()) if len(tdf) > 0 else 0.0
    return {
        "tr": int(m["trades"]),
        "wr": round(float(m["win_rate_pct"]), 1),
        "pf": round(float(m["pf"]), 2),
        "net_r": round(float(m["net_r"]), 2),
        "cagr": round(float(m["cagr_pct"]), 2),
        "sh": round(float(m["sharpe"]), 2),
        "cal": round(float(m["calmar"]), 2),
        "dd": round(float(m["max_dd_pct"]), 2),
        "wk": round(float(m["mean_wk_pct"]), 3),
        "pre20_r": round(pre_r, 2),
        "post20_r": round(post_r, 2),
    }


def _compute_portfolio_daily_metrics(per_asset_eqs: List[pd.Series], per_asset_res: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combines equal-risk per-asset daily return series (matching 1/N equal-risk sleeve aggregation)."""
    rets = []
    tot_tr = 0
    tot_r = 0.0
    pre_r = 0.0
    post_r = 0.0
    wins_usd = 0.0
    loss_usd = 0.0
    for eq_ser, res in zip(per_asset_eqs, per_asset_res):
        s = eq_ser.sort_index().pct_change().dropna()
        rets.append(s)
        tdf = res["trades_df"]
        tot_tr += len(tdf)
        if len(tdf) > 0:
            tot_r += float(tdf["r_mult"].sum())
            et = pd.to_datetime(tdf["entry_time"], utc=True)
            pre_r += float(tdf.loc[et < pd.Timestamp("2020-05-01T00:00:00+00:00"), "r_mult"].sum())
            post_r += float(tdf.loc[et >= pd.Timestamp("2020-05-01T00:00:00+00:00"), "r_mult"].sum())
            npnl = tdf["net_pnl"].to_numpy(dtype=np.float64)
            wins_usd += float(npnl[npnl > 0].sum())
            loss_usd += float(-npnl[npnl < 0].sum())

    # Sum individual ~1%-risk sleeve returns (typical 7-asset simultaneous risk budget) / OR average across 7 sleeves
    ret_mat = pd.concat(rets, axis=1).fillna(0.0)
    port_daily_ret = ret_mat.sum(axis=1)  # Sum of 1%-risk sleeves across 7 markets (matches multi-market 80h desk)
    eq_curve = 100000.0 * (1.0 + port_daily_ret).cumprod()
    n_days = len(eq_curve)
    yrs = n_days / 252.0
    cagr = ((float(eq_curve.iloc[-1]) / 100000.0) ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    mu = float(port_daily_ret.mean())
    sd = float(port_daily_ret.std(ddof=1))
    sharpe = (mu / max(sd, 1e-12)) * math.sqrt(252.0)
    dd_ser = (eq_curve / eq_curve.cummax() - 1.0) * 100.0
    max_dd = float(-dd_ser.min())
    calmar = cagr / max(max_dd, 1e-6)

    eq_ts = eq_curve.copy()
    eq_ts.index = pd.to_datetime(eq_ts.index)
    wk_rets = eq_ts.resample("W-FRI").last().pct_change().dropna() * 100.0
    mean_wk = float(wk_rets.mean()) if len(wk_rets) > 0 else 0.0
    pf_r = wins_usd / max(loss_usd, 1e-9)

    return {
        "tr": int(tot_tr),
        "pf_sum": round(pf_r, 2),
        "net_r": round(tot_r, 2),
        "cagr": round(cagr, 2),
        "sh": round(sharpe, 2),
        "cal": round(calmar, 2),
        "dd": round(max_dd, 2),
        "wk": round(mean_wk, 3),
        "pre20_r": round(pre_r, 2),
        "post20_r": round(post_r, 2),
    }


def main() -> None:
    t0 = time.time()
    print("=" * 116)
    print("PHASE 6 DEV ABLATION: ANCHORED VWAP + TRUE TPO MARKET PROFILE + M15/M5 DELTA FLOW (< 2024-07-01 UTC)")
    print("=" * 116)

    # 1. Causality Truncation Assertion on USO (`2023-06-30` vs `2024-07-01`)
    uso_full, uso_fri = build_asset_h1_with_auction("USO", end_utc=DEV_END_UTC)
    uso_trunc, _ = build_asset_h1_with_auction("USO", end_utc=pd.Timestamp("2023-06-30 00:00:00+00:00"))
    uso_ov = uso_full.iloc[: len(uso_trunc)].reset_index(drop=True)
    assert bool((uso_ov["time"] == uso_trunc["time"]).all()), "USO truncation alignment error!"
    check_cols = [
        "d_vwap", "w_vwap", "avwap_swing_long", "avwap_swing_short",
        "prev_d_poc", "prev_d_vah", "prev_d_val", "prev_w_poc", "prev_w_vah", "prev_w_val",
        "delta_ratio_h1", "cvd_4h_z", "cvd_24h_z",
    ]
    max_caus = 0.0
    for col in check_cols:
        a = uso_trunc[col].to_numpy(dtype=np.float64)
        b = uso_ov[col].to_numpy(dtype=np.float64)
        assert bool((np.isnan(a) == np.isnan(b)).all()), f"NaN mismatch on {col}"
        fin = ~np.isnan(a)
        d = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
        max_caus = max(max_caus, d)
        assert d < 1e-12, f"Causality failure on {col}: max|diff|={d}"
    print(f"[PASS CAUSALITY] USO auction feature truncation (`2023-06-30` vs `2024-07-01`, {len(uso_trunc):,} bars): max|diff| = {max_caus:.2e}")

    # 2. M5 vs M15 Delta Flow Correlation on USO (2022-04 .. 2024-06 Dev)
    m5_uso = pd.read_parquet(PROJECT_ROOT / "data" / "uso_dual_regime" / "USO_M5.parquet")
    m5_uso["time"] = pd.to_datetime(m5_uso["time"], utc=True)
    m5_uso = m5_uso[m5_uso["time"] < DEV_END_UTC].copy().reset_index(drop=True)
    ny5 = m5_uso["time"].dt.tz_convert(NY_TZ)
    m5_uso["h1_bucket"] = ny5.dt.strftime("%Y-%m-%d") + "_" + ny5.dt.hour.astype(str).str.zfill(2)
    m5_rng = m5_uso["high"] - m5_uso["low"]
    m5_clv = np.where(m5_rng > 1e-12, (2.0 * m5_uso["close"] - m5_uso["high"] - m5_uso["low"]) / np.maximum(m5_rng, 1e-12), 0.0)
    m5_uso["v5"] = np.maximum(m5_uso["tick_volume"].to_numpy(dtype=np.float64), 1.0)
    m5_uso["d5"] = m5_clv * m5_uso["v5"]
    h1_m5 = m5_uso.groupby("h1_bucket", sort=False).agg(time=("time", "first"), v5=("v5", "sum"), d5=("d5", "sum")).reset_index(drop=True)
    # Round first bar time down to hour start for ETF merge
    h1_m5["ny_key"] = pd.to_datetime(h1_m5["time"], utc=True).dt.tz_convert(NY_TZ).dt.strftime("%Y-%m-%d_%H")
    uso_full["ny_key"] = pd.to_datetime(uso_full["time"], utc=True).dt.tz_convert(NY_TZ).dt.strftime("%Y-%m-%d_%H")
    j_m5 = uso_full.merge(h1_m5[["ny_key", "v5", "d5"]], on="ny_key", how="inner")
    j_m5["dr_m5"] = j_m5["d5"] / np.maximum(j_m5["v5"], 1e-9)
    d5_sd = j_m5["d5"].rolling(140, min_periods=35).std()
    j_m5["cvd_1d_m5"] = j_m5["d5"].rolling(7, min_periods=7).sum() / (d5_sd * math.sqrt(7.0) + 1e-9)
    sub_corr = j_m5[["delta_ratio_h1", "dr_m5", "cvd_24h_z", "cvd_1d_m5"]].dropna()
    corr_bar = float(sub_corr["delta_ratio_h1"].corr(sub_corr["dr_m5"]))
    corr_1d = float(sub_corr["cvd_24h_z"].corr(sub_corr["cvd_1d_m5"]))
    print(f"[M5 vs M15 DELTA CORR on USO Dev 2022-24 (N={len(sub_corr):,})] bar_delta_ratio corr={corr_bar:+.4f} | cvd_1d_z corr={corr_1d:+.4f}")

    # 3. Load all 7 Cross-Asset datasets (strict Dev < 2024-07-01)
    assets_data: Dict[str, Tuple[pd.DataFrame, USOMarketData]] = {}
    assets_data["USO"] = (
        uso_full,
        prepare_uso_market_data(uso_full, timeframe="H1", atr_col="atr_sim", fri_1545_ref=uso_fri),
    )
    for sym in ["VOO", "XLK", "TLT", "XAUUSD", "USDJPY", "EURJPY"]:
        hdf, fref = build_asset_h1_with_auction(sym, end_utc=DEV_END_UTC)
        assert hdf["time"].max() < DEV_END_UTC, f"Firewall error on {sym}"
        md = prepare_uso_market_data(hdf, timeframe="H1", atr_col="atr_sim", fri_1545_ref=fref)
        assets_data[sym] = (hdf, md)

    # Assert custom dir_exit loop parity vs `uso_sim_core.simulate_uso` on USO 00_BASE
    uso_df, uso_md = assets_data["USO"]
    sig_t1_base = uso_df["sig_t1"].to_numpy(dtype=np.int8)
    r_core = simulate_uso(uso_md, sig_t1_base, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)], trail_mult=4.0, risk_pct=0.01, max_notional_frac=0.50, cost_bps_rt=10.0, atr_col="atr_sim")
    r_chk = simulate_with_optional_dir_exit(uso_md, sig_t1_base, sl_atr_mult=2.5, tp_tiers=[(1.0, 0.50), (2.0, 0.25), (None, 0.25)], trail_mult=4.0, risk_pct=0.01, max_notional_frac=0.50, cost_bps_rt=10.0, atr_col="atr_sim", dir_exit_ref=np.full(len(uso_df), np.nan))
    assert abs(r_core["metrics"]["net_r"] - r_chk["metrics"]["net_r"]) < 1e-6, "Exit loop parity mismatch!"

    # 4. Run Part A: USO `sig_t1` & `USO 80h`
    out_summary: Dict[str, Any] = {
        "causality_max_abs_diff": max_caus,
        "m5_vs_m15_delta_corr": {"n_bars": len(sub_corr), "bar_delta_ratio": round(corr_bar, 4), "cvd_1d_z": round(corr_1d, 4)},
        "uso_sig_t1": {},
        "uso_80h": {},
        "cross_asset_80h_portfolio": {},
        "per_asset_80h_base_vs_best": {},
    }

    t1_tp = [(1.0, 0.50), (2.0, 0.25), (None, 0.25)]
    runs_cfg = [
        ("uso_sig_t1", uso_df["sig_t1"].to_numpy(dtype=np.int8), t1_tp, 4.0, 0.50),
        ("uso_80h", uso_df["sig_80h"].to_numpy(dtype=np.int8), None, 4.0, 0.50),
    ]

    all_variants = FILTER_NAMES + ["X1_WVWAP_EXIT", "X2_TPO_POC_FAIL_EXIT"]
    for run_lbl, base_s, tp_t, tr_m, m_not in runs_cfg:
        print(f"\n--- PART A: {run_lbl.upper()} DEV ABLATION (2014-01 .. 2024-06, Zero BE, 1x=5bps / 2x=10bps) ---")
        print(f"{'Variant':<22} | {'Tr':>4} | {'1x PF':>5} | {'1x NetR':>7} | {'1x Sh':>5} | {'2x PF':>5} | {'2x NetR':>7} | {'2x Sh':>5} | {'2x DD':>5} | {'2x Wk%':>6} | {'Pre/Post2x'}")
        print("-" * 116)
        for vname in all_variants:
            if vname.startswith("X"):
                sig_v = base_s
                ref_col = "w_vwap" if vname == "X1_WVWAP_EXIT" else "prev_d_poc"
                d_exit = uso_df[ref_col].to_numpy(dtype=np.float64)
            else:
                sig_v = apply_filter(uso_df, base_s, vname)
                d_exit = None
            res1 = simulate_with_optional_dir_exit(uso_md, sig_v, sl_atr_mult=2.5, tp_tiers=tp_t, trail_mult=tr_m, risk_pct=0.01, max_notional_frac=m_not, cost_bps_rt=5.0, atr_col="atr_sim", dir_exit_ref=d_exit)
            res2 = simulate_with_optional_dir_exit(uso_md, sig_v, sl_atr_mult=2.5, tp_tiers=tp_t, trail_mult=tr_m, risk_pct=0.01, max_notional_frac=m_not, cost_bps_rt=10.0, atr_col="atr_sim", dir_exit_ref=d_exit)
            r1, r2 = _extract_row(res1), _extract_row(res2)
            out_summary[run_lbl][vname] = {"1x": r1, "2x": r2}
            print(
                f"{vname:<22} | {r2['tr']:4d} | {r1['pf']:5.2f} | {r1['net_r']:+7.2f} | {r1['sh']:+5.2f} | "
                f"{r2['pf']:5.2f} | {r2['net_r']:+7.2f} | {r2['sh']:+5.2f} | {r2['dd']:5.1f} | {r2['wk']:+6.3f} | "
                f"{r2['pre20_r']:+5.1f} / {r2['post20_r']:+5.1f}"
            )

    # 5. Run Part B: 7-Asset Cross-Asset 80h Desk Generalization
    print("\n--- PART B: 7-ASSET CROSS-ASSET 80H DESK GENERALIZATION (XAUUSD, USDJPY, EURJPY, VOO, XLK, TLT, USO) ---")
    print(f"{'Variant':<22} | {'Tr':>4} | {'1x Sh':>5} | {'1x CAGR':>7} | {'2x PF':>5} | {'2x NetR':>7} | {'2x Sh':>5} | {'2x DD':>5} | {'Pre/Post2xR':>14} | {'Imp(Sh/PF)'}")
    print("-" * 116)

    base_2x_by_sym: Dict[str, Dict[str, Any]] = {}
    asset_order = ["XAUUSD", "USDJPY", "EURJPY", "VOO", "XLK", "TLT", "USO"]
    per_asset_variants: Dict[str, Dict[str, Any]] = {s: {} for s in asset_order}

    for vname in all_variants:
        eqs1, ress1, eqs2, ress2 = [], [], [], []
        n_sh_imp, n_pf_imp = 0, 0
        for sym in asset_order:
            df_s, md_s = assets_data[sym]
            sp = ASSET_SPECS[sym]
            base_s = df_s["sig_80h"].to_numpy(dtype=np.int8)
            if vname.startswith("X"):
                sig_v = base_s
                ref_col = "w_vwap" if vname == "X1_WVWAP_EXIT" else "prev_d_poc"
                d_exit = df_s[ref_col].to_numpy(dtype=np.float64)
            else:
                sig_v = apply_filter(df_s, base_s, vname)
                d_exit = None

            m_not = 0.18 if sp["kind"] == "ETF" else sp["max_not"]
            r1 = simulate_with_optional_dir_exit(md_s, sig_v, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=m_not, cost_bps_rt=sp["cost_1x"], atr_col="atr_sim", dir_exit_ref=d_exit)
            r2 = simulate_with_optional_dir_exit(md_s, sig_v, sl_atr_mult=2.5, tp_tiers=None, trail_mult=4.0, risk_pct=0.01, max_notional_frac=m_not, cost_bps_rt=sp["cost_2x"], atr_col="atr_sim", dir_exit_ref=d_exit)
            eqs1.append(r1["eq_series"])
            ress1.append(r1)
            eqs2.append(r2["eq_series"])
            ress2.append(r2)

            er2 = _extract_row(r2)
            per_asset_variants[sym][vname] = er2
            if vname == "00_BASE":
                base_2x_by_sym[sym] = er2
            else:
                if er2["sh"] > base_2x_by_sym[sym]["sh"]:
                    n_sh_imp += 1
                if er2["pf"] > base_2x_by_sym[sym]["pf"]:
                    n_pf_imp += 1

        pm1 = _compute_portfolio_daily_metrics(eqs1, ress1)
        pm2 = _compute_portfolio_daily_metrics(eqs2, ress2)
        out_summary["cross_asset_80h_portfolio"][vname] = {
            "1x": pm1,
            "2x": pm2,
            "n_assets_sharpe_improved_2x": n_sh_imp,
            "n_assets_pf_improved_2x": n_pf_imp,
        }
        imp_str = "Base" if vname == "00_BASE" else f"{n_sh_imp}/7 / {n_pf_imp}/7"
        print(
            f"{vname:<22} | {pm2['tr']:4d} | {pm1['sh']:+5.2f} | {pm1['cagr']:+6.2f}% | {pm2['pf_sum']:5.2f} | "
            f"{pm2['net_r']:+7.2f} | {pm2['sh']:+5.2f} | {pm2['dd']:5.1f} | {pm2['pre20_r']:+5.1f} / {pm2['post20_r']:+5.1f} | {imp_str}"
        )

    out_summary["per_asset_80h_base_vs_best"] = per_asset_variants
    OUT_JSON.write_text(json.dumps(out_summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.1f}s. ZERO NaN/Inf. Holdout <2024-07-01 enforced.")


if __name__ == "__main__":
    main()
