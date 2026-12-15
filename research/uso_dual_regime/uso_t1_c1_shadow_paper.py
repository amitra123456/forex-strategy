r"""
Option 2: Forward Shadow / Paper Incubation Engine — Dual-Regime H1 Core (`sig_t1` + `sig_c1`)
=============================================================================================
Zero-order read-only shadow & paper-trading incubator for the 2-sleeve Dual-Regime USO H1 Core:
  - `sig_t1` (TREND): Donchian-40 breakout out of Chop-coil + `uso_80h_trend_z` + 4-factor causal macro veto
                      (`SL = 2.5x ATR14`, `TP1/TP2/Runner` = `50% @ 1R`, `25% @ 2R`, `25% @ 4.0x ATR` Chandelier)
  - `sig_c1` (CHOP) : Chop gate (`er_20 < 0.25 | chop_14 > 55`) + `|c1_core_score|` fade (`uso_xop_z20`,
                      140-bar Ridge Jacobian `orth_resid_1d_z`, 8-factor macro/partial-diff score)
                      (`SL = 2.0x ATR14`, `TP1/TP2/TP3` = `34/33/33 @ 1R/2R/3R`, `max_bars = 7`)

Tracks TWO parallel `$100,000` virtual paper books side-by-side (`1x` live/5bps & `2x` 10bps cost tiers):
  1. `CORE_EXACT_075`      : Exact Stage 2/5 rules (`|c1_core_score| >= 0.75` at `1.00%` risk)
  2. `CORE_RAMP_65_75_85`  : Smoothed 3-band Chop risk ramp (`0.65..0.75 -> 0.50%`, `0.75..0.85 -> 0.75%`, `>=0.85 -> 1.00%`)

Hard Safety & Governance Invariants:
  - READ-ONLY MT5 USAGE ONLY: Zero order-sending imports or API calls (`trading/` remains 100% untouched).
  - Permanent `GEMINI.md` rules: Zero breakeven protection, Global Sunday Blackout (`< Mon 00:00 UTC`),
    Mandatory Friday Auto-Liquidation (`15:45 NY`, or `12:45 NY` on NYSE early-close Fridays).
  - Strict caps: `risk_pct <= 1.0%` per trade, unified `gross_notional <= 50.0%` equity,
    `codirectional_capped` routing (`TREND > CHOP`, zero opposite-direction hedging).

CLI:
  python research/uso_dual_regime/uso_t1_c1_shadow_paper.py --verify-parity
  python research/uso_dual_regime/uso_t1_c1_shadow_paper.py --once
  python research/uso_dual_regime/uso_t1_c1_shadow_paper.py --status
  python research/uso_dual_regime/uso_t1_c1_shadow_paper.py --daemon
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import os
import sys
import time
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import yfinance as yf

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from trading.mt5_feed import initialize_mt5, shutdown_mt5  # noqa: E402
from research.uso_dual_regime.uso_features import (  # noqa: E402
    DEFAULT_DATA_DIR,
    _build_causal_daily_vol_table,
    _compute_adx,
    _compute_choppiness,
    _compute_efficiency_ratio,
    _compute_true_range,
    _rolling_ridge_jacobian,
    _rolling_zscore,
)
from research.uso_dual_regime.uso_sim_core import split_tranche_shares  # noqa: E402
from research.uso_dual_regime.uso_sleeve_signals import (  # noqa: E402
    _NYSE_HOLIDAYS,
    add_derived_h1_chop_features,
    deterministic_mon_thu_next_bar_mask,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
NY_TZ = ZoneInfo("America/New_York")
EU_TZ = ZoneInfo("Europe/Athens")
EU_DST_SWITCH_TS = pd.Timestamp("2024-10-27 00:00:00")

SHADOW_DIR = DEFAULT_DATA_DIR / "paper_shadow"
STATE_PATH = SHADOW_DIR / "shadow_state.json"
TRADES_CSV_PATH = SHADOW_DIR / "shadow_trades.csv"
SNAPSHOTS_CSV_PATH = SHADOW_DIR / "shadow_bar_snapshots.csv"
PID_PATH = SHADOW_DIR / "shadow.pid"
MACRO_LIVE_PATH = SHADOW_DIR / "macro_daily_live.parquet"
COT_LIVE_PATH = SHADOW_DIR / "cftc_wti_cot_live.parquet"
LOG_PATH = PROJECT_ROOT / "logs" / "uso_dual_regime_shadow.log"

CORE_ETFS = ["USO", "BNO", "UGA", "XOP", "XLE"]
MACRO_TICKERS = [
    "USO", "CL=F", "BZ=F", "RB=F", "HO=F",
    "^OVX", "^VIX", "DX-Y.NYB", "^TNX",
    "TIP", "IEF", "HYG", "HG=F", "GC=F",
]

INIT_EQUITY = 100000.0
MAX_RISK_PCT_CAP = 0.01
MAX_GROSS_NOTIONAL_FRAC = 0.50
MIN_HEADROOM_FRAC = 0.05
BASE_HALF_COST_FRAC = 2.5 / 10000.0   # 5 bps RT default 1x
STRESS_HALF_COST_FRAC = 5.0 / 10000.0 # 10 bps RT stress 2x

BOOK_NAMES = ("CORE_EXACT_075", "CORE_RAMP_65_75_85")
EARLY_CLOSE_DATES = {"2024-11-29", "2025-11-28", "2026-11-27", "2027-11-26"}


def log(msg: str) -> None:
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] [USO_SHADOW] {msg}"
    if sys.stdout is not None:
        try:
            print(line, flush=True)
        except Exception:
            pass
    try:
        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# MT5 Server Timestamp & Read-Only Feed Helpers
# ---------------------------------------------------------------------------

def mt5_etf_server_ts_to_utc(ts_seconds: Any) -> pd.Series:
    """
    Matches `p1_build_uso_master_dataset.py` bit-for-bit:
    Pre-2024-10-27 server time uses US DST (NY+7h); from 2024-10-27 onward uses EU DST (Europe/Athens).
    """
    s_ts = pd.Series(ts_seconds).astype(np.int64)
    raw_dt = pd.to_datetime(s_ts, unit="s")
    is_eu = raw_dt >= EU_DST_SWITCH_TS
    out = pd.Series(pd.NaT, index=raw_dt.index, dtype="datetime64[ns, UTC]")
    if (~is_eu).any():
        us_loc = (raw_dt.loc[~is_eu] - pd.Timedelta(hours=7)).dt.tz_localize(
            NY_TZ, ambiguous="NaT", nonexistent="shift_forward"
        )
        fallback_us = pd.to_datetime(s_ts.loc[~is_eu] - 7200, unit="s", utc=True)
        out.loc[~is_eu] = us_loc.dt.tz_convert("UTC").fillna(fallback_us).astype("datetime64[ns, UTC]").to_numpy()
    if is_eu.any():
        eu_loc = raw_dt.loc[is_eu].dt.tz_localize(EU_TZ, ambiguous="NaT", nonexistent="shift_forward")
        fallback_eu = pd.to_datetime(s_ts.loc[is_eu] - 7200, unit="s", utc=True)
        out.loc[is_eu] = eu_loc.dt.tz_convert("UTC").fillna(fallback_eu).astype("datetime64[ns, UTC]").to_numpy()
    return out


UnionSeq = Any


def connect_mt5_readonly() -> bool:
    for _ in range(5):
        if initialize_mt5():
            return True
        time.sleep(0.4)
    return False


def fetch_completed_mt5_bars(
    sym: str,
    tf: int,
    count: int,
    now_utc: pd.Timestamp,
) -> Optional[pd.DataFrame]:
    """Read-only fetch of MT5 RTH bars strictly completed (`bar_time + delta <= now_utc`) & Sunday-blackout clean."""
    if not mt5.symbol_select(sym, True):
        return None
    rates = mt5.copy_rates_from_pos(sym, tf, 0, count)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)[["time", "open", "high", "low", "close", "tick_volume", "spread"]].copy()
    df["time"] = mt5_etf_server_ts_to_utc(df["time"])
    df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)

    delta = pd.Timedelta(hours=1) if tf == mt5.TIMEFRAME_H1 else pd.Timedelta(minutes=5)
    df = df[(df["time"] + delta) <= now_utc].copy()

    ny_ts = df["time"].dt.tz_convert(NY_TZ)
    utc_wd = df["time"].dt.weekday
    ny_wd = ny_ts.dt.weekday
    ny_min = ny_ts.dt.hour * 60 + ny_ts.dt.minute
    if tf == mt5.TIMEFRAME_H1:
        rth_mask = (utc_wd < 5) & (ny_wd < 5) & (ny_ts.dt.hour >= 9) & (ny_ts.dt.hour <= 15)
    else:
        rth_mask = (utc_wd < 5) & (ny_wd < 5) & (ny_min >= 570) & (ny_min < 960)
    df = df[rth_mask].reset_index(drop=True)
    ny_ts = df["time"].dt.tz_convert(NY_TZ)
    df["ny_date"] = ny_ts.dt.strftime("%Y-%m-%d")
    df["ny_wd"] = ny_ts.dt.weekday.astype(np.int32)
    df["ny_hr"] = ny_ts.dt.hour.astype(np.int32)
    df["ny_min"] = ny_ts.dt.minute.astype(np.int32)
    for col in ["open", "high", "low", "close", "tick_volume"]:
        df[col] = df[col].astype(np.float64)
    df["spread"] = df["spread"].astype(np.int64)
    return df[["time", "open", "high", "low", "close", "tick_volume", "spread", "ny_date", "ny_wd", "ny_hr", "ny_min"]]


def load_stitched_h1_bars(sym: str, now_utc: pd.Timestamp, live_count: int = 1000) -> pd.DataFrame:
    """
    Stitches archived split-adjusted `{sym}_H1.parquet` (`2013..archive_max`) with live MT5 H1 bars
    strictly after `archive_max`, preserving full split adjustment and >10y warmup with zero parquet writes.
    """
    arch_path = DEFAULT_DATA_DIR / f"{sym}_H1.parquet"
    keep_cols = ["time", "open", "high", "low", "close", "tick_volume", "spread", "ny_date", "ny_wd", "ny_hr", "ny_min"]
    arch = pd.read_parquet(arch_path)[keep_cols].copy()
    arch["time"] = pd.to_datetime(arch["time"], utc=True)
    arch = arch[(arch["time"] + pd.Timedelta(hours=1)) <= now_utc].sort_values("time").reset_index(drop=True)

    live = fetch_completed_mt5_bars(sym, mt5.TIMEFRAME_H1, live_count, now_utc)
    if live is None or live.empty:
        return arch

    arch_max = arch["time"].max()
    newer = live[live["time"] > arch_max].copy()
    if newer.empty:
        return arch

    # Check seam continuity vs archived split-adjusted prices (safety guard against unadjusted future splits)
    overlap = arch.merge(live[["time", "close"]], on="time", suffixes=("_arch", "_live")).tail(5)
    if len(overlap) > 0:
        ratio = float((overlap["close_arch"] / np.maximum(overlap["close_live"], 1e-9)).median())
        if not (0.95 <= ratio <= 1.05):
            log(f"WARNING: {sym} seam price ratio arch/live={ratio:.4f}; scaling historical archive to match live quotes.")
            for col in ["open", "high", "low", "close"]:
                arch[col] = arch[col] / ratio
            arch["tick_volume"] = arch["tick_volume"] * ratio

    comb = pd.concat([arch, newer[keep_cols]], ignore_index=True)
    comb = comb.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    return comb


# ---------------------------------------------------------------------------
# Causal Live Daily Macro & CFTC COT Refresh (With Clean Cache Fallbacks)
# ---------------------------------------------------------------------------

def _trading_dates_union(h1_dates: Sequence[str], macro_dates: Sequence[str]) -> List[str]:
    ny_dates = pd.bdate_range("2012-06-01", (pd.Timestamp.now(NY_TZ) + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    cal = [d.strftime("%Y-%m-%d") for d in ny_dates if d.strftime("%Y-%m-%d") not in _NYSE_HOLIDAYS]
    return sorted(set(h1_dates) | set(macro_dates) | set(cal))


def refresh_macro_daily_live(now_utc: pd.Timestamp, h1_dates: Sequence[str]) -> pd.DataFrame:
    """Seeds from archive macro parquet; refreshes daily once if stale while enforcing `macro_date < today_ny`."""
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    seed_path = MACRO_LIVE_PATH if MACRO_LIVE_PATH.exists() else (DEFAULT_DATA_DIR / "macro_daily_2013_2026.parquet")
    cached = pd.read_parquet(seed_path)
    cached["avail_time"] = pd.to_datetime(cached["avail_time"], utc=True)

    today_ny = now_utc.tz_convert(NY_TZ).strftime("%Y-%m-%d")
    max_avail = cached["avail_time"].max()
    # Skip unnecessary network download if cached avail_time already reaches today_ny or file updated <12h ago
    recently_synced = MACRO_LIVE_PATH.exists() and (time.time() - MACRO_LIVE_PATH.stat().st_mtime < 12 * 3600)
    if recently_synced or (cached["macro_date"].max() >= (pd.Timestamp(today_ny) - pd.offsets.BDay(1)).strftime("%Y-%m-%d") and max_avail >= pd.Timestamp(f"{today_ny} 00:00:00", tz=NY_TZ).tz_convert("UTC")):
        if not MACRO_LIVE_PATH.exists():
            cached.to_parquet(MACRO_LIVE_PATH)
        return cached

    try:
        end_str = (pd.Timestamp(today_ny) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        dl = yf.download(MACRO_TICKERS, start="2025-01-01", end=end_str, auto_adjust=False, progress=False)["Close"]
        if dl is None or len(dl) == 0:
            raise ValueError("Empty yfinance download")
        dl.index = pd.to_datetime(dl.index).tz_localize(None).strftime("%Y-%m-%d")
        dl = dl.sort_index()
        # Keep strictly completed prior trading days (< today_ny)
        dl = dl[dl.index < today_ny].copy()
        if dl.empty or dl.index.max() <= cached["macro_date"].max():
            if not MACRO_LIVE_PATH.exists():
                cached.to_parquet(MACRO_LIVE_PATH)
            return cached

        # Reconstruct raw close table from 2012-2026 cache + new rows, then recompute exact Stage-1 Ridge Jacobian
        ren = {
            "USO": "yf_uso", "CL=F": "cl_close", "BZ=F": "bz_close", "RB=F": "rb_close",
            "HO=F": "ho_close", "^OVX": "ovx", "^VIX": "vix", "DX-Y.NYB": "dxy",
            "^TNX": "tnx", "TIP": "tip", "IEF": "ief", "HYG": "hyg", "HG=F": "copper", "GC=F": "gold",
        }
        base_cols = ["macro_date"] + list(ren.values())
        hist_raw = cached[base_cols].copy()
        new_part = pd.DataFrame({"macro_date": dl.index})
        for yf_k, col in ren.items():
            if yf_k in dl.columns:
                new_part[col] = pd.to_numeric(dl[yf_k], errors="coerce").to_numpy()
        comb_raw = (
            pd.concat([hist_raw, new_part], ignore_index=True)
            .drop_duplicates("macro_date", keep="last")
            .sort_values("macro_date")
            .reset_index(drop=True)
        )
        for col in ren.values():
            comb_raw[col] = comb_raw[col].ffill()

        df = comb_raw.copy()
        df["cl_raw"] = df["cl_close"].astype(np.float64)
        df["cl_pos"] = np.maximum(df["cl_close"].astype(np.float64), 1.0)
        df["brent_wti_spread"] = df["bz_close"] - df["cl_raw"]
        df["crack_321"] = (2.0 * 42.0 * df["rb_close"] + 1.0 * 42.0 * df["ho_close"] - 3.0 * df["cl_raw"]) / 3.0
        df["log_uso_cl_ratio"] = np.log(np.maximum(df["yf_uso"], 0.01) / df["cl_pos"])

        def zd(s: pd.Series, lb: int, vlb: int = 60) -> pd.Series:
            sd = s.diff(1).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
            return (s.diff(lb) / (sd + 1e-9)).clip(-4.0, 4.0)

        def zr(s: pd.Series, lb: int, vlb: int = 60) -> pd.Series:
            sp = np.maximum(s.astype(np.float64), 1e-6)
            lr = np.log(sp / sp.shift(lb))
            sd = np.log(sp / sp.shift(1)).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
            return (lr / (sd + 1e-9)).clip(-4.0, 4.0)

        df["macro_brent_wti_z20"] = zd(df["brent_wti_spread"], 20)
        df["macro_crack_321_z5"] = zd(df["crack_321"], 5)
        df["macro_crack_321_z20"] = zd(df["crack_321"], 20)
        df["macro_roll_yield_5d"] = zd(df["log_uso_cl_ratio"], 5)
        df["macro_roll_yield_20d"] = zd(df["log_uso_cl_ratio"], 20)
        df["macro_roll_yield_60d"] = zd(df["log_uso_cl_ratio"], 60)
        df["macro_ovx_level"] = df["ovx"].astype(np.float64)
        df["macro_ovx_z5"] = zd(df["ovx"], 5)
        df["macro_ovx_z20"] = zd(df["ovx"], 20)
        df["macro_vix_z5"] = zd(df["vix"], 5)
        df["macro_dxy_z5"] = zr(df["dxy"], 5)
        df["macro_dxy_z20"] = zr(df["dxy"], 20)
        df["macro_tnx_z20"] = zd(df["tnx"], 20)
        df["macro_breakeven_z20"] = zr(df["tip"] / np.maximum(df["ief"], 1e-6), 20)
        df["macro_credit_hyg_ief_z5"] = zr(df["hyg"] / np.maximum(df["ief"], 1e-6), 5)
        df["macro_credit_hyg_ief_z20"] = zr(df["hyg"] / np.maximum(df["ief"], 1e-6), 20)
        df["macro_cu_au_z20"] = zr(df["copper"] / np.maximum(df["gold"], 1e-6), 20)

        df["d_r1_uso"] = np.log(np.maximum(df["yf_uso"], 0.01) / np.maximum(df["yf_uso"].shift(1), 0.01))
        df["d_r1_bz"] = np.log(np.maximum(df["bz_close"], 0.01) / np.maximum(df["bz_close"].shift(1), 0.01))
        df["d_r1_rb"] = np.log(np.maximum(df["rb_close"], 0.01) / np.maximum(df["rb_close"].shift(1), 0.01))
        df["d_r1_ho"] = np.log(np.maximum(df["ho_close"], 0.01) / np.maximum(df["ho_close"].shift(1), 0.01))
        df["d_chg_ovx"] = df["ovx"].diff(1) / 100.0
        df["d_r1_dxy"] = np.log(np.maximum(df["dxy"], 0.01) / np.maximum(df["dxy"].shift(1), 0.01))
        df["d_r1_cr"] = np.log(np.maximum(df["hyg"] / df["ief"], 1e-4) / np.maximum((df["hyg"] / df["ief"]).shift(1), 1e-4))
        df["d_r1_crack"] = (df["d_r1_rb"] * 0.67 + df["d_r1_ho"] * 0.33) - df["d_r1_bz"]

        x_cols = ["d_r1_bz", "d_r1_crack", "d_chg_ovx", "d_r1_dxy", "d_r1_cr"]
        X = df[x_cols].fillna(0.0).to_numpy(dtype=np.float64)
        y = df["d_r1_uso"].fillna(0.0).to_numpy(dtype=np.float64)
        n_d = len(df)
        betas = np.full((n_d, len(x_cols)), np.nan)
        resid = np.full(n_d, np.nan)
        win, reg = 60, 1e-4 * np.eye(len(x_cols))
        for t in range(win, n_d):
            Xw_t, yw_t = X[t - win + 1 : t + 1], y[t - win + 1 : t + 1]
            try:
                betas[t] = np.linalg.solve(Xw_t.T @ Xw_t + reg, Xw_t.T @ yw_t)
            except Exception:
                betas[t] = betas[t - 1] if t > win and np.all(np.isfinite(betas[t - 1])) else np.zeros(len(x_cols))
            if t > win and np.all(np.isfinite(betas[t - 1])):
                resid[t] = y[t] - float(X[t] @ betas[t - 1])
        for j, nm in enumerate(["pd_d_bz", "pd_d_crack", "pd_d_ovx", "pd_d_dxy", "pd_d_cr"]):
            df[nm] = pd.Series(betas[:, j], index=df.index).fillna(0.0).clip(-5.0, 5.0)
        df["pd_d_ovx_chg5"] = df["pd_d_ovx"].diff(5).fillna(0.0)
        res_s = pd.Series(resid, index=df.index)
        res_vol = res_s.rolling(60, min_periods=20).std()
        df["macro_orth_resid_1d_z"] = (res_s / (res_vol + 1e-9)).clip(-4.0, 4.0)
        df["macro_orth_resid_5d_z"] = (res_s.rolling(5).sum() / (res_vol * np.sqrt(5.0) + 1e-9)).clip(-4.0, 4.0)

        all_days = _trading_dates_union(h1_dates, df["macro_date"].tolist())
        next_map = {
            d: (all_days[i + 1] if i + 1 < len(all_days) else (pd.Timestamp(d) + pd.offsets.BDay(1)).strftime("%Y-%m-%d"))
            for i, d in enumerate(all_days)
        }
        df["avail_time"] = pd.to_datetime([next_map[d] + " 09:00:00" for d in df["macro_date"]]).tz_localize(NY_TZ).tz_convert("UTC")
        df["avail_time"] = df["avail_time"].astype("datetime64[ns, UTC]")
        tmp = MACRO_LIVE_PATH.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(MACRO_LIVE_PATH)
        log(f"Refreshed macro_daily_live.parquet through {df['macro_date'].max()}")
        return df
    except Exception as exc:
        log(f"Macro refresh fallback to cache ({exc})")
        if not MACRO_LIVE_PATH.exists():
            cached.to_parquet(MACRO_LIVE_PATH)
        return cached


def refresh_cot_live(now_utc: pd.Timestamp) -> pd.DataFrame:
    """Seeds from archive CFTC COT parquet; refreshes weekly on Fri >= 15:35 NY or >7d stale."""
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    seed_path = COT_LIVE_PATH if COT_LIVE_PATH.exists() else (DEFAULT_DATA_DIR / "cftc_wti_disagg_cot_2013_2026.parquet")
    cached = pd.read_parquet(seed_path)
    cached["report_tuesday"] = pd.to_datetime(cached["report_tuesday"])
    cached["avail_time"] = pd.to_datetime(cached["avail_time"], utc=True)

    recently_synced = COT_LIVE_PATH.exists() and (time.time() - COT_LIVE_PATH.stat().st_mtime < 24 * 3600)
    age_days = (now_utc - cached["avail_time"].max()).total_seconds() / 86400.0
    if recently_synced or age_days < 6.8:
        if not COT_LIVE_PATH.exists():
            cached.to_parquet(COT_LIVE_PATH)
        return cached

    try:
        req = urllib.request.Request("https://www.cftc.gov/dea/newcot/f_disagg.txt", headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=20).read()
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        if "CFTC_Contract_Market_Code" in df.columns:
            code_s = df["CFTC_Contract_Market_Code"].astype(str).str.strip().str.zfill(6)
            sub = df[code_s == "067651"].copy()
        else:
            mcol = [c for c in df.columns if "Market" in c and "Exchange" in c][0]
            sub = df[df[mcol].astype(str).str.upper().str.contains("WTI-PHYSICAL|CRUDE OIL, LIGHT SWEET")].copy()
        if sub.empty:
            raise ValueError("No WTI rows in CFTC live file")
        dcol = [c for c in sub.columns if "Report_Date" in c][0]
        sw_s_col = [c for c in sub.columns if "Swap" in c and "Short" in c and c.endswith("_All")][0]
        new_rows = pd.DataFrame({
            "report_tuesday": pd.to_datetime(sub[dcol]),
            "oi": pd.to_numeric(sub["Open_Interest_All"], errors="coerce"),
            "pm_l": pd.to_numeric(sub["Prod_Merc_Positions_Long_All"], errors="coerce"),
            "pm_s": pd.to_numeric(sub["Prod_Merc_Positions_Short_All"], errors="coerce"),
            "sw_l": pd.to_numeric(sub["Swap_Positions_Long_All"], errors="coerce"),
            "sw_s": pd.to_numeric(sub[sw_s_col], errors="coerce"),
            "mm_l": pd.to_numeric(sub["M_Money_Positions_Long_All"], errors="coerce"),
            "mm_s": pd.to_numeric(sub["M_Money_Positions_Short_All"], errors="coerce"),
        }).dropna()

        base_cols = ["report_tuesday", "oi", "pm_l", "pm_s", "sw_l", "sw_s", "mm_l", "mm_s"]
        cdf = (
            pd.concat([cached[base_cols], new_rows], ignore_index=True)
            .drop_duplicates("report_tuesday", keep="last")
            .sort_values("report_tuesday")
            .reset_index(drop=True)
        )
        oi = np.maximum(cdf["oi"].to_numpy(dtype=np.float64), 1.0)
        cdf["cot_mm_net_pct"] = (cdf["mm_l"] - cdf["mm_s"]) / oi * 100.0
        cdf["cot_pm_net_pct"] = (cdf["pm_l"] - cdf["pm_s"]) / oi * 100.0
        cdf["cot_swap_net_pct"] = (cdf["sw_l"] - cdf["sw_s"]) / oi * 100.0
        for col in ["cot_mm_net_pct", "cot_pm_net_pct", "cot_swap_net_pct"]:
            mu = cdf[col].rolling(52, min_periods=20).mean()
            sd = cdf[col].rolling(52, min_periods=20).std()
            cdf[f"{col.replace('_net_pct', '')}_z52"] = ((cdf[col] - mu) / (sd + 1e-9)).clip(-4.0, 4.0)
            cdf[f"{col.replace('_net_pct', '')}_chg4w"] = cdf[col].diff(4)
        days_to_fri = (4 - cdf["report_tuesday"].dt.weekday) % 7
        fri_naive = cdf["report_tuesday"] + pd.to_timedelta(days_to_fri, unit="D") + pd.Timedelta(hours=15, minutes=30)
        cdf["avail_time"] = fri_naive.dt.tz_localize(NY_TZ).dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        cdf = cdf[cdf["avail_time"] <= now_utc].reset_index(drop=True)
        tmp = COT_LIVE_PATH.with_suffix(".parquet.tmp")
        cdf.to_parquet(tmp, index=False)
        tmp.replace(COT_LIVE_PATH)
        log(f"Refreshed cftc_wti_cot_live.parquet (reports={len(cdf)})")
        return cdf
    except Exception as exc:
        log(f"COT refresh fallback to cache ({exc})")
        if not COT_LIVE_PATH.exists():
            cached.to_parquet(COT_LIVE_PATH)
        return cached


# ---------------------------------------------------------------------------
# Exact `sig_t1` + `sig_c1` Feature & Signal Builder (1:1 Phase 2 / Stage 3A)
# ---------------------------------------------------------------------------

def compute_live_h1_t1_c1_signals(
    h1_by_sym: Dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    cot_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Computes exact `build_uso_h1_features` + `add_derived_h1_chop_features` + `sig_t1` + `sig_c1`
    purely in memory from stitched H1 DataFrames and causal Macro/COT tables.
    """
    df = h1_by_sym["USO"].copy().sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)

    m_use = macro_df.copy()
    m_use["avail_time"] = pd.to_datetime(m_use["avail_time"], utc=True)
    m_use = m_use[m_use["avail_time"] <= df["time"].max()].sort_values("avail_time").reset_index(drop=True)

    c_use = cot_df.copy()
    c_use["avail_time"] = pd.to_datetime(c_use["avail_time"], utc=True)
    c_use = c_use[c_use["avail_time"] <= df["time"].max()].sort_values("avail_time").reset_index(drop=True)

    c = df["close"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    log_c = np.log(np.maximum(c, 1e-9))

    r1 = log_c.diff(1)
    df["r1_uso"] = r1
    r_vol_70 = r1.rolling(70, min_periods=28).std()

    # USO 80h trend z-score
    m20_80h = (log_c - log_c.shift(140)) / (r_vol_70 * np.sqrt(140.0) + 1e-9)
    m60_80h = (log_c - log_c.shift(420)) / (r_vol_70 * np.sqrt(420.0) + 1e-9)
    df["uso_80h_trend_z"] = 0.5 * m20_80h + 0.5 * m60_80h

    tr = _compute_true_range(h, l, c)
    df["atr14"] = tr.rolling(14, min_periods=14).mean()

    daily_vol = _build_causal_daily_vol_table(df, m_use)
    df = df.merge(daily_vol, on="ny_date", how="left")

    # Cross-asset energy differentials (`BNO`, `UGA`, `XOP`, `XLE`)
    peer_r1: Dict[str, pd.Series] = {}
    for sym in ["BNO", "UGA", "XOP", "XLE"]:
        pdf = h1_by_sym[sym][["time", "close"]].copy()
        pdf["time"] = pd.to_datetime(pdf["time"], utc=True)
        pdf = pdf.sort_values("time").rename(columns={"close": f"_close_{sym}"})
        df = pd.merge_asof(df, pdf, on="time", direction="backward")
        pc = df[f"_close_{sym}"].astype(np.float64)
        peer_r1[sym] = np.log(np.maximum(pc, 1e-9) / np.maximum(pc.shift(1), 1e-9))

    df["log_bno_uso"] = np.log(np.maximum(df["_close_BNO"], 1e-9) / np.maximum(c, 1e-9))
    df["bno_uso_z20"] = _rolling_zscore(df["log_bno_uso"], window=140, min_periods=35)
    df["log_uga_uso"] = np.log(np.maximum(df["_close_UGA"], 1e-9) / np.maximum(c, 1e-9))
    df["uga_uso_z20"] = _rolling_zscore(df["log_uga_uso"], window=140, min_periods=35)
    df["log_uso_xop"] = np.log(np.maximum(c, 1e-9) / np.maximum(df["_close_XOP"], 1e-9))
    df["uso_xop_z20"] = _rolling_zscore(df["log_uso_xop"], window=140, min_periods=35)
    df.drop(columns=[col for col in df.columns if col.startswith("_close_")], inplace=True)

    # 140-bar causal Ridge Jacobian orthogonal residual
    jac_syms = ["BNO", "UGA", "XOP", "XLE"]
    X_mat = np.column_stack([peer_r1[s].to_numpy(dtype=np.float64) for s in jac_syms])
    _, orth_res = _rolling_ridge_jacobian(r1.to_numpy(dtype=np.float64), X_mat, window=140, ridge=1e-4, clip_beta=5.0)
    df["orth_resid_1h"] = orth_res
    orth_vol = df["orth_resid_1h"].rolling(140, min_periods=35).std()
    df["orth_resid_4h_z"] = df["orth_resid_1h"].rolling(4, min_periods=4).sum() / (orth_vol * np.sqrt(4.0) + 1e-9)
    df["orth_resid_1d_z"] = df["orth_resid_1h"].rolling(7, min_periods=7).sum() / (orth_vol * np.sqrt(7.0) + 1e-9)
    df["orth_resid_5d_z"] = df["orth_resid_1h"].rolling(35, min_periods=35).sum() / (orth_vol * np.sqrt(35.0) + 1e-9)

    # Merge causal daily macro & COT strictly backward on `avail_time <= time`
    macro_keep = [col for col in m_use.columns if col.startswith(("macro_", "pd_d_")) and col != "macro_date"]
    df = pd.merge_asof(df, m_use[["avail_time"] + macro_keep].rename(columns={"avail_time": "_am"}), left_on="time", right_on="_am", direction="backward")
    valid_m = df["_am"].notna()
    assert bool((df.loc[valid_m, "_am"] <= df.loc[valid_m, "time"]).all())
    df.drop(columns=["_am"], inplace=True)

    cot_keep = [col for col in c_use.columns if col.startswith("cot_")]
    df = pd.merge_asof(df, c_use[["avail_time"] + cot_keep].rename(columns={"avail_time": "_ac"}), left_on="time", right_on="_ac", direction="backward")
    valid_c = df["_ac"].notna()
    assert bool((df.loc[valid_c, "_ac"] <= df.loc[valid_c, "time"]).all())
    df.drop(columns=["_ac"], inplace=True)

    df["xint_crack_cot"] = df["macro_crack_321_z20"] * df["cot_mm_z52"]
    df["er_20"] = _compute_efficiency_ratio(c, 20)
    df["chop_14"] = _compute_choppiness(h, l, c, 14)
    adx14, _ = _compute_adx(h, l, c, 14)
    df["adx_14"] = adx14

    df = add_derived_h1_chop_features(df)

    # Filter >= 2014-01-01 when generating signals (or keep full if short history)
    df_ev = df[df["ny_date"] >= "2014-01-01"].copy().reset_index(drop=True) if (df["ny_date"] >= "2014-01-01").any() else df.copy().reset_index(drop=True)
    c_ev = df_ev["close"].to_numpy(dtype=np.float64)
    donch40_hi = df_ev["high"].shift(1).rolling(40, min_periods=40).max().to_numpy(dtype=np.float64)
    donch40_lo = df_ev["low"].shift(1).rolling(40, min_periods=40).min().to_numpy(dtype=np.float64)
    er20_p = df_ev["er_20"].shift(1).to_numpy(dtype=np.float64)
    chop14_p = df_ev["chop_14"].shift(1).to_numpy(dtype=np.float64)
    chop_coiled = (er20_p < 0.28) | (chop14_p > 52.0)
    tr_z = df_ev["uso_80h_trend_z"].to_numpy(dtype=np.float64)
    mon_thu = deterministic_mon_thu_next_bar_mask(df_ev)

    dxy_z = np.clip(df_ev["macro_dxy_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    ovx_pd_c5 = np.clip(df_ev["pd_d_ovx_chg5"].fillna(0.0).to_numpy(dtype=np.float64) / 0.20, -3.0, 3.0)
    uso_xop_z = np.clip(df_ev["uso_xop_z20"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    cot_pm_z = np.clip(df_ev["cot_pm_z52"].fillna(0.0).to_numpy(dtype=np.float64), -3.0, 3.0)
    macro_core = (-dxy_z - ovx_pd_c5 - uso_xop_z + cot_pm_z) / 4.0

    sig_t1 = np.zeros(len(df_ev), dtype=np.int8)
    sig_t1[np.isfinite(donch40_hi) & (c_ev > donch40_hi) & chop_coiled & np.isfinite(tr_z) & (tr_z > 0.30) & (macro_core >= -0.25) & mon_thu] = 1
    sig_t1[np.isfinite(donch40_lo) & (c_ev < donch40_lo) & chop_coiled & np.isfinite(tr_z) & (tr_z < -0.30) & (macro_core <= 0.25) & mon_thu] = -1

    chop_gate = ((df_ev["er_20"] < 0.25) | (df_ev["chop_14"] > 55.0)).to_numpy(dtype=bool)
    c1_sc = np.nan_to_num(df_ev["c1_core_score"].to_numpy(dtype=np.float64), nan=0.0)
    sig_c1 = np.where(chop_gate & (c1_sc >= 0.75), 1, np.where(chop_gate & (c1_sc <= -0.75), -1, 0)).astype(np.int8)
    sig_c1_ramp = np.where(chop_gate & (c1_sc >= 0.65), 1, np.where(chop_gate & (c1_sc <= -0.65), -1, 0)).astype(np.int8)

    df_ev["macro_core"] = macro_core
    df_ev["chop_coiled"] = chop_coiled
    df_ev["chop_gate"] = chop_gate
    df_ev["mon_thu_ok"] = mon_thu
    df_ev["donch40_hi"] = donch40_hi
    df_ev["donch40_lo"] = donch40_lo
    df_ev["sig_t1"] = sig_t1
    df_ev["sig_c1"] = sig_c1
    df_ev["sig_c1_ramp"] = sig_c1_ramp
    return df_ev


# ---------------------------------------------------------------------------
# Dual-Cost Paper Book Simulator (1x Live/5bps & 2x 10bps Stress, Zero BE)
# ---------------------------------------------------------------------------

def _is_friday_liq_bar(ny_wd: int, ny_mins: int, ny_date: str) -> bool:
    if ny_wd != 4:
        return False
    liq_min = (12 * 60 + 45) if ny_date in EARLY_CLOSE_DATES else (15 * 60 + 45)
    return ny_mins >= liq_min


def _book_spec_for_sleeve(book_name: str, sleeve_key: str, abs_score: float) -> Tuple[float, float, List[Tuple[Optional[float], float]], float, Optional[int]]:
    if sleeve_key == "sig_t1":
        return 0.01, 2.5, [(1.0, 0.50), (2.0, 0.25), (None, 0.25)], 4.0, None
    # sig_c1
    if book_name == "CORE_EXACT_075":
        r_pct = 0.01
    else:
        if abs_score >= 0.85:
            r_pct = 0.0100
        elif abs_score >= 0.75:
            r_pct = 0.0075
        else:
            r_pct = 0.0050
    return r_pct, 2.0, [(1.0, 0.34), (2.0, 0.33), (3.0, 0.33)], 0.0, 7


def _open_shadow_position(
    book: Dict[str, Any],
    book_name: str,
    sleeve_key: str,
    d: int,
    bar_ts_iso: str,
    entry_ny_date: str,
    raw_entry_px: float,
    atr_e: float,
    abs_score: float,
    half_cost_1x: float,
    op_mtm_px: float,
) -> Optional[Dict[str, Any]]:
    if not (math.isfinite(atr_e) and atr_e > 1e-9 and raw_entry_px > 0.0):
        return None
    if book["positions"]:
        if any(p["sleeve"] == sleeve_key for p in book["positions"]):
            return None
        if book["positions"][0]["d"] != d:
            return None

    r_pct, sl_mult, tp_tiers, trail_mult, max_bars = _book_spec_for_sleeve(book_name, sleeve_key, abs_score)
    r_pct = min(r_pct, MAX_RISK_PCT_CAP)

    # Use conservative 1x cost-adjusted entry equity as sizing basis
    eq1x = float(book["realized_eq_1x"]) + sum(
        p["d"] * p["rem_shares"] * (op_mtm_px - p["entry_px_1x"]) for p in book["positions"]
    )
    if eq1x <= 0.0:
        return None
    existing_gross = sum(p["rem_shares"] * max(op_mtm_px, p["entry_px_1x"]) for p in book["positions"])
    headroom = max(0.0, MAX_GROSS_NOTIONAL_FRAC * eq1x - existing_gross)
    if headroom < MIN_HEADROOM_FRAC * eq1x:
        return None

    entry_1x = raw_entry_px * (1.0 + d * half_cost_1x)
    entry_2x = raw_entry_px * (1.0 + d * STRESS_HALF_COST_FRAC)
    sl_dist = sl_mult * atr_e
    sl_px = entry_1x - d * sl_dist
    if sl_dist <= 1e-9 or sl_px <= 0.0:
        return None

    px_denom = max(raw_entry_px, entry_1x)
    sh_risk = int(math.floor((eq1x * r_pct) / sl_dist))
    sh_cap = int(math.floor(headroom / px_denom))
    tot_sh = min(sh_risk, sh_cap)
    if tot_sh < 1:
        return None

    # Verify invariants: risk <= 1.0%, total notional <= 50% equity
    new_gross_frac = (existing_gross + tot_sh * px_denom) / eq1x
    assert new_gross_frac <= MAX_GROSS_NOTIONAL_FRAC + 1e-6, f"Notional cap breached: {new_gross_frac}"
    risk_usd = tot_sh * sl_dist
    actual_risk_pct = (risk_usd / eq1x) * 100.0
    assert actual_risk_pct <= 1.0001, f"Risk cap breached: {actual_risk_pct}"

    sh_splits = split_tranche_shares(tot_sh, [w for _, w in tp_tiers])
    tranches = []
    for idx, ((mult, w), sh) in enumerate(zip(tp_tiers, sh_splits), start=1):
        tp_px = None if mult is None else max(0.01, entry_1x + d * mult * sl_dist)
        tranches.append({"tier_idx": idx, "mult": mult, "weight": w, "shares": int(sh), "tp_px": tp_px})

    tid = int(book["next_trade_id"])
    book["next_trade_id"] = tid + 1
    return {
        "trade_id": tid,
        "book": book_name,
        "sleeve": sleeve_key,
        "d": int(d),
        "entry_time": bar_ts_iso,
        "entry_ny_date": entry_ny_date,
        "raw_entry_px": float(raw_entry_px),
        "entry_px_1x": float(entry_1x),
        "entry_px_2x": float(entry_2x),
        "half_cost_1x": float(half_cost_1x),
        "init_sl_px": float(sl_px),
        "sl_px": float(sl_px),
        "sl_dist": float(sl_dist),
        "atr_entry": float(atr_e),
        "trail_mult": float(trail_mult),
        "best_p": float(raw_entry_px),
        "cur_h1_hi": -1e18,
        "cur_h1_lo": 1e18,
        "max_bars": max_bars,
        "bars_held": 0,
        "total_shares": int(tot_sh),
        "rem_shares": int(tot_sh),
        "risk_usd": float(risk_usd),
        "target_risk_pct": float(r_pct * 100.0),
        "actual_risk_pct": float(actual_risk_pct),
        "breakeven_enabled": False,
        "tranches": tranches,
        "fills": [],
    }


def _close_tranche_shadow(
    pos: Dict[str, Any],
    shares: int,
    raw_exit_px: float,
    exit_ts_iso: str,
    reason: str,
    tier_idx: int,
) -> Tuple[float, float]:
    d = pos["d"]
    hc1 = pos["half_cost_1x"]
    ex1 = raw_exit_px * (1.0 - d * hc1)
    ex2 = raw_exit_px * (1.0 - d * STRESS_HALF_COST_FRAC)
    net1 = d * shares * (ex1 - pos["entry_px_1x"])
    net2 = d * shares * (ex2 - pos["entry_px_2x"])
    pos["rem_shares"] -= shares
    pos["fills"].append({
        "tier_idx": int(tier_idx),
        "shares": int(shares),
        "raw_exit_px": float(raw_exit_px),
        "exit_time": exit_ts_iso,
        "reason": str(reason),
        "net_pnl_1x": float(net1),
        "net_pnl_2x": float(net2),
    })
    return net1, net2


def _close_all_shadow(
    pos: Dict[str, Any],
    raw_exit_px: float,
    exit_ts_iso: str,
    reason: str,
) -> Tuple[float, float]:
    rem = int(pos["rem_shares"])
    if rem <= 0:
        return 0.0, 0.0
    first_tier = 0
    for tr in pos["tranches"]:
        if tr["shares"] > 0:
            if first_tier == 0:
                first_tier = tr["tier_idx"]
            tr["shares"] = 0
    return _close_tranche_shadow(pos, rem, raw_exit_px, exit_ts_iso, reason, first_tier)


def _record_closed_trade(book: Dict[str, Any], pos: Dict[str, Any], exit_ts_iso: str, exit_ny_date: str) -> Dict[str, Any]:
    fills = pos["fills"]
    assert sum(int(f["shares"]) for f in fills) == int(pos["total_shares"]), "Shadow share conservation error!"
    assert pos["breakeven_enabled"] is False
    net1 = sum(float(f["net_pnl_1x"]) for f in fills)
    net2 = sum(float(f["net_pnl_2x"]) for f in fills)
    ru = float(pos["risk_usd"])
    r1 = net1 / ru if ru > 1e-12 else 0.0
    r2 = net2 / ru if ru > 1e-12 else 0.0
    reason = "+".join(str(f["reason"]) for f in fills)
    rec = {
        "book": pos["book"],
        "trade_id": pos["trade_id"],
        "sleeve": pos["sleeve"],
        "direction": pos["d"],
        "entry_time": pos["entry_time"],
        "exit_time": exit_ts_iso,
        "entry_ny_date": pos["entry_ny_date"],
        "exit_ny_date": exit_ny_date,
        "total_shares": pos["total_shares"],
        "raw_entry_px": round(pos["raw_entry_px"], 4),
        "init_sl_px": round(pos["init_sl_px"], 4),
        "final_sl_px": round(pos["sl_px"], 4),
        "atr_entry": round(pos["atr_entry"], 4),
        "target_risk_pct": round(pos["target_risk_pct"], 2),
        "actual_risk_pct": round(pos["actual_risk_pct"], 3),
        "hold_h1_bars": pos["bars_held"],
        "exit_reason": reason,
        "net_pnl_1x": round(net1, 2),
        "net_pnl_2x": round(net2, 2),
        "r_mult_1x": round(r1, 4),
        "r_mult_2x": round(r2, 4),
    }
    book["closed_trades"].append(rec)
    book["n_closed"] = len(book["closed_trades"])
    return rec


def step_book_on_subbar(
    book: Dict[str, Any],
    book_name: str,
    bar_ts: pd.Timestamp,
    op: float,
    hi: float,
    lo: float,
    cl: float,
    ny_date: str,
    ny_wd: int,
    ny_hr: int,
    ny_mins: int,
    utc_wd: int,
    is_h1_close: bool,
    h1_decisions_at_open: Optional[Dict[str, Any]],
    half_cost_1x: float,
) -> List[Dict[str, Any]]:
    """
    Processes one completed 5m (or 1h fallback) USO bar on a virtual paper book with exact Phase-3 priority:
      1. Bar OPEN: SL_GAP -> FRI_1545 -> TP_GAP
      2. Bar OPEN Entries: Sunday & Friday blackout enforced; `sig_t1` then `sig_c1` (`codirectional_capped`)
      3. Intrabar `[lo, hi, cl]`: SL strictly BEFORE TP -> TP1/TP2/TP3 (ZERO BE) -> TIME (`max_bars`) -> H1 Chandelier
    """
    ts_iso = bar_ts.isoformat()
    closed_now: List[Dict[str, Any]] = []
    fri_liq = _is_friday_liq_bar(ny_wd, ny_mins, ny_date)
    prev_open_sleeves = {p["sleeve"] for p in book["positions"]}

    # Safety: if previous week somehow rolled over a weekend gap (calendar holiday), close at open
    if book["positions"]:
        survivors: List[Dict[str, Any]] = []
        for pos in book["positions"]:
            d = pos["d"]
            sl = pos["sl_px"]
            trailed = sl != pos["init_sl_px"]
            en_ts = pd.Timestamp(pos["entry_time"])
            wknd_roll = en_ts.isocalendar()[:2] != bar_ts.isocalendar()[:2]
            if wknd_roll:
                n1, n2 = _close_all_shadow(pos, op, ts_iso, "FRI_GAP_GUARD")
                book["realized_eq_1x"] += n1
                book["realized_eq_2x"] += n2
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue
            if (d == 1 and op <= sl) or (d == -1 and op >= sl):
                n1, n2 = _close_all_shadow(pos, op, ts_iso, "TRAIL_GAP" if trailed else "SL_GAP")
                book["realized_eq_1x"] += n1
                book["realized_eq_2x"] += n2
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue
            if fri_liq:
                n1, n2 = _close_all_shadow(pos, op, ts_iso, "FRI_1545")
                book["realized_eq_1x"] += n1
                book["realized_eq_2x"] += n2
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue
            for tr in pos["tranches"]:
                if tr["shares"] > 0 and tr["tp_px"] is not None:
                    tp = tr["tp_px"]
                    if (d == 1 and op >= tp) or (d == -1 and op <= tp):
                        sh = tr["shares"]
                        tr["shares"] = 0
                        n1, n2 = _close_tranche_shadow(pos, sh, op, ts_iso, f"TP{tr['tier_idx']}_GAP", tr["tier_idx"])
                        book["realized_eq_1x"] += n1
                        book["realized_eq_2x"] += n2
            if pos["rem_shares"] == 0:
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue
            survivors.append(pos)
        book["positions"] = survivors

    # Step 2: Entries at H1 hour open (Mon-Thu governance via signal + blackout guards)
    sunday_or_wknd = (utc_wd >= 5) or (ny_wd >= 5)
    fri_entry_blk = fri_liq or (ny_wd == 4 and ny_hr >= 15)
    if (not sunday_or_wknd) and (not fri_entry_blk) and h1_decisions_at_open is not None:
        atr_e = float(h1_decisions_at_open["atr14"])
        abs_sc = abs(float(h1_decisions_at_open["c1_core_score"]))
        t1_d = int(h1_decisions_at_open["sig_t1"])
        c1_d = int(h1_decisions_at_open["sig_c1"] if book_name == "CORE_EXACT_075" else h1_decisions_at_open["sig_c1_ramp"])
        # Exact TREND > CHOP priority order
        for s_key, s_dir in [("sig_t1", t1_d), ("sig_c1", c1_d)]:
            if s_dir == 0 or s_key in prev_open_sleeves:
                continue
            raw_fill = float(h1_decisions_at_open.get("tick_entry_px_" + ("buy" if s_dir == 1 else "sell"), op))
            pos = _open_shadow_position(
                book=book, book_name=book_name, sleeve_key=s_key, d=s_dir,
                bar_ts_iso=ts_iso, entry_ny_date=ny_date, raw_entry_px=raw_fill,
                atr_e=atr_e, abs_score=abs_sc, half_cost_1x=half_cost_1x, op_mtm_px=op,
            )
            if pos is not None:
                book["positions"].append(pos)

    # Step 3: Intrabar management (SL strictly before TP, ZERO breakeven)
    if book["positions"]:
        survivors = []
        for pos in book["positions"]:
            pos["cur_h1_hi"] = max(pos["cur_h1_hi"], hi)
            pos["cur_h1_lo"] = min(pos["cur_h1_lo"], lo)
            if is_h1_close:
                pos["bars_held"] += 1

            d = pos["d"]
            sl = pos["sl_px"]
            trailed = sl != pos["init_sl_px"]
            if (d == 1 and lo <= sl) or (d == -1 and hi >= sl):
                n1, n2 = _close_all_shadow(pos, sl, ts_iso, "TRAIL" if trailed else "SL")
                book["realized_eq_1x"] += n1
                book["realized_eq_2x"] += n2
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue

            for tr in pos["tranches"]:
                if tr["shares"] > 0 and tr["tp_px"] is not None:
                    tp = tr["tp_px"]
                    if (d == 1 and hi >= tp) or (d == -1 and lo <= tp):
                        sh = tr["shares"]
                        tr["shares"] = 0
                        n1, n2 = _close_tranche_shadow(pos, sh, tp, ts_iso, f"TP{tr['tier_idx']}", tr["tier_idx"])
                        book["realized_eq_1x"] += n1
                        book["realized_eq_2x"] += n2
            if pos["rem_shares"] == 0:
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue

            if pos["max_bars"] is not None and is_h1_close and pos["bars_held"] >= int(pos["max_bars"]):
                n1, n2 = _close_all_shadow(pos, cl, ts_iso, "TIME")
                book["realized_eq_1x"] += n1
                book["realized_eq_2x"] += n2
                closed_now.append(_record_closed_trade(book, pos, ts_iso, ny_date))
                continue

            if pos["trail_mult"] > 0.0 and is_h1_close:
                if d == 1:
                    pos["best_p"] = max(pos["best_p"], pos["cur_h1_hi"])
                    cand = pos["best_p"] - pos["trail_mult"] * pos["atr_entry"]
                    if cand > pos["sl_px"]:
                        pos["sl_px"] = cand
                else:
                    pos["best_p"] = min(pos["best_p"], pos["cur_h1_lo"])
                    cand = pos["best_p"] + pos["trail_mult"] * pos["atr_entry"]
                    if cand < pos["sl_px"]:
                        pos["sl_px"] = cand

            if is_h1_close:
                pos["cur_h1_hi"] = -1e18
                pos["cur_h1_lo"] = 1e18
            survivors.append(pos)
        book["positions"] = survivors

    return closed_now


# ---------------------------------------------------------------------------
# State Persistence (Atomic JSON & CSVs)
# ---------------------------------------------------------------------------

def _new_empty_book(name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "init_equity": INIT_EQUITY,
        "realized_eq_1x": INIT_EQUITY,
        "realized_eq_2x": INIT_EQUITY,
        "next_trade_id": 1,
        "n_closed": 0,
        "positions": [],
        "closed_trades": [],
    }


def load_shadow_state() -> Dict[str, Any]:
    if STATE_PATH.exists():
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_shadow_state(state: Dict[str, Any]) -> None:
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    tmp.replace(STATE_PATH)


def append_trades_csv(trades: Sequence[Dict[str, Any]]) -> None:
    if not trades:
        return
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(trades[0].keys())
    write_hdr = not TRADES_CSV_PATH.exists()
    with open(TRADES_CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_hdr:
            w.writeheader()
        for row in trades:
            w.writerow(row)


def append_snapshot_csv(snap: Dict[str, Any]) -> None:
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(snap.keys())
    if SNAPSHOTS_CSV_PATH.exists():
        # Avoid duplicating identical H1 bar_time row on repeat --once runs
        try:
            tail_df = pd.read_csv(SNAPSHOTS_CSV_PATH).tail(5)
            if str(snap["h1_bar_time"]) in set(tail_df["h1_bar_time"].astype(str)):
                return
        except Exception:
            pass
    write_hdr = not SNAPSHOTS_CSV_PATH.exists()
    with open(SNAPSHOTS_CSV_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_hdr:
            w.writeheader()
        w.writerow(snap)


# ---------------------------------------------------------------------------
# Live Cycle Orchestration (`--once` & `--daemon`)
# ---------------------------------------------------------------------------

def run_live_cycle() -> Dict[str, Any]:
    now_utc = pd.Timestamp.now("UTC")
    if not connect_mt5_readonly():
        raise RuntimeError("Failed to connect read-only to local MetaTrader 5 terminal.")

    try:
        h1_by_sym: Dict[str, pd.DataFrame] = {}
        for sym in CORE_ETFS:
            df_s = load_stitched_h1_bars(sym, now_utc=now_utc, live_count=1000)
            if df_s.empty:
                raise RuntimeError(f"Missing H1 bars for {sym}")
            h1_by_sym[sym] = df_s

        m5_live = fetch_completed_mt5_bars("USO", mt5.TIMEFRAME_M5, count=1500, now_utc=now_utc)
        tick = mt5.symbol_info_tick("USO")
        live_bid = float(tick.bid) if (tick and tick.bid > 0) else float(h1_by_sym["USO"]["close"].iloc[-1])
        live_ask = float(tick.ask) if (tick and tick.ask > 0) else float(h1_by_sym["USO"]["close"].iloc[-1])
        live_mid = 0.5 * (live_bid + live_ask)
        live_spread_bps = ((live_ask - live_bid) / max(live_mid, 1e-9)) * 10000.0
        eff_half_cost_1x = (
            max(0.5 / 10000.0, min(12.5 / 10000.0, 0.5 * live_spread_bps / 10000.0))
            if (tick and 0.5 <= live_spread_bps <= 25.0)
            else BASE_HALF_COST_FRAC
        )
    finally:
        shutdown_mt5()

    uso_dates = h1_by_sym["USO"]["ny_date"].astype(str).tolist()
    macro_df = refresh_macro_daily_live(now_utc, uso_dates)
    cot_df = refresh_cot_live(now_utc)

    sig_df = compute_live_h1_t1_c1_signals(h1_by_sym, macro_df, cot_df)
    latest = sig_df.iloc[-1]
    latest_h1_time = pd.Timestamp(latest["time"])
    latest_h1_iso = latest_h1_time.isoformat()

    # Load or initialize paper shadow state (no retroactive backfill prior to incubation start!)
    state = load_shadow_state()
    if not state:
        init_m5_iso = (
            pd.Timestamp(m5_live["time"].iloc[-1]).isoformat()
            if (m5_live is not None and not m5_live.empty)
            else latest_h1_iso
        )
        state = {
            "incubation_start_utc": now_utc.isoformat(),
            "last_processed_m5_time": init_m5_iso,
            "last_h1_bar_time": latest_h1_iso,
            "last_poll_utc": now_utc.isoformat(),
            "books": {b: _new_empty_book(b) for b in BOOK_NAMES},
        }
        log(f"Initialized fresh shadow state at {state['incubation_start_utc']} (M5 watermark={init_m5_iso}).")

    # Determine H1 decisions mapped cleanly to the execution M5 bar at H1[i+1] open
    h1_times = pd.DatetimeIndex(pd.to_datetime(sig_df["time"], utc=True))
    last_m5_wm = pd.Timestamp(state["last_processed_m5_time"])

    # Step through any newly completed M5 bars strictly after last watermark
    new_closed_all: List[Dict[str, Any]] = []
    if m5_live is not None and not m5_live.empty:
        pending_m5 = m5_live[m5_live["time"] > last_m5_wm].sort_values("time").reset_index(drop=True)
        # Compute which M5 bars are true H1 closes (last M5 bar inside an actually-completed (ny_date, ny_hr) hour)
        m5_all = m5_live.sort_values("time").reset_index(drop=True)
        next_same_hr = (m5_all["ny_date"] == m5_all["ny_date"].shift(-1)) & (m5_all["ny_hr"] == m5_all["ny_hr"].shift(-1))
        m5_ny_ts = pd.DatetimeIndex(pd.to_datetime(m5_all["time"], utc=True)).tz_convert(NY_TZ)
        hr_end_utc = (m5_ny_ts.floor("h") + pd.Timedelta(hours=1)).tz_convert("UTC")
        hr_completed = np.asarray(hr_end_utc <= now_utc, dtype=bool) | (
            (m5_all.index.to_numpy() < len(m5_all) - 1) & (~next_same_hr.to_numpy(dtype=bool))
        )
        m5_all["is_h1_close"] = (~next_same_hr.to_numpy(dtype=bool)) & hr_completed
        h1_close_set = set(pd.DatetimeIndex(m5_all.loc[m5_all["is_h1_close"], "time"]).tolist())

        # Pre-map completed H1 decisions -> next H1 execution hour (including latest completed H1[-1] into newly opened hour!)
        h1_exec_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for i in range(len(sig_df)):
            r_cur = sig_df.iloc[i]
            if r_cur["sig_t1"] == 0 and r_cur["sig_c1_ramp"] == 0:
                continue
            if i < len(sig_df) - 1:
                t_next = h1_times[i + 1]
                key = (str(sig_df["ny_date"].iloc[i + 1]), int(sig_df["ny_hr"].iloc[i + 1]))
            else:
                # Pending decision from latest completed H1 bar enters on the first M5 bar >= t_cur + 1h
                after = m5_all[m5_all["time"] >= (h1_times[i] + pd.Timedelta(hours=1))]
                if after.empty:
                    continue
                t_next = pd.Timestamp(after["time"].iloc[0])
                key = (str(after["ny_date"].iloc[0]), int(after["ny_hr"].iloc[0]))
            if t_next > last_m5_wm:
                h1_exec_map[key] = {
                    "atr14": float(r_cur["atr14"]),
                    "c1_core_score": float(r_cur["c1_core_score"]),
                    "sig_t1": int(r_cur["sig_t1"]),
                    "sig_c1": int(r_cur["sig_c1"]),
                    "sig_c1_ramp": int(r_cur["sig_c1_ramp"]),
                }

        opened_hour_keys: set[Tuple[str, int]] = set()
        for idx_m in range(len(pending_m5)):
            rm = pending_m5.iloc[idx_m]
            bt = pd.Timestamp(rm["time"])
            hk = (str(rm["ny_date"]), int(rm["ny_hr"]))
            dec = h1_exec_map.get(hk) if hk not in opened_hour_keys else None
            if hk in h1_exec_map:
                opened_hour_keys.add(hk)
                # If bar is very fresh (<15m old) during open session, incorporate live bid/ask quote
                if dec is not None and (now_utc - bt) <= pd.Timedelta(minutes=15):
                    dec = dict(dec)
                    dec["tick_entry_px_buy"] = live_ask
                    dec["tick_entry_px_sell"] = live_bid

            is_h1_c = bt in h1_close_set
            for b_name in BOOK_NAMES:
                closed = step_book_on_subbar(
                    book=state["books"][b_name], book_name=b_name, bar_ts=bt,
                    op=float(rm["open"]), hi=float(rm["high"]), lo=float(rm["low"]), cl=float(rm["close"]),
                    ny_date=str(rm["ny_date"]), ny_wd=int(rm["ny_wd"]), ny_hr=int(rm["ny_hr"]),
                    ny_mins=int(rm["ny_hr"]) * 60 + int(rm["ny_min"]), utc_wd=int(bt.weekday()),
                    is_h1_close=is_h1_c, h1_decisions_at_open=dec, half_cost_1x=eff_half_cost_1x,
                )
                new_closed_all.extend(closed)
            state["last_processed_m5_time"] = bt.isoformat()

    # Check immediate Friday 15:45 NY / early-close liquidation using live tick if RTH deadline passed before M5 close
    now_ny = now_utc.tz_convert(NY_TZ)
    now_ny_date = now_ny.strftime("%Y-%m-%d")
    now_ny_mins = now_ny.hour * 60 + now_ny.minute
    if _is_friday_liq_bar(now_ny.weekday(), now_ny_mins, now_ny_date):
        for b_name in BOOK_NAMES:
            bk = state["books"][b_name]
            for pos in list(bk["positions"]):
                exit_raw = live_bid if pos["d"] == 1 else live_ask
                n1, n2 = _close_all_shadow(pos, exit_raw, now_utc.isoformat(), "FRI_1545_TICK")
                bk["realized_eq_1x"] += n1
                bk["realized_eq_2x"] += n2
                new_closed_all.append(_record_closed_trade(bk, pos, now_utc.isoformat(), now_ny_date))
            bk["positions"] = []

    append_trades_csv(new_closed_all)
    for rec in new_closed_all:
        log(f"CLOSED [{rec['book']}] #{rec['trade_id']} {rec['sleeve']} dir={rec['direction']:+d} {rec['exit_reason']} 1x=${rec['net_pnl_1x']:+.2f} ({rec['r_mult_1x']:+.2f}R) | 2x=${rec['net_pnl_2x']:+.2f}")

    # Persist latest radar snapshot + state
    radar = {
        "poll_utc": now_utc.isoformat(),
        "h1_bar_time": latest_h1_iso,
        "ny_date": str(latest["ny_date"]),
        "ny_hr": int(latest["ny_hr"]),
        "uso_close": round(float(latest["close"]), 4),
        "live_bid": round(live_bid, 4),
        "live_ask": round(live_ask, 4),
        "live_spread_bps": round(live_spread_bps, 2),
        "atr14": round(float(latest["atr14"]), 4),
        "er_20": round(float(latest["er_20"]), 4),
        "chop_14": round(float(latest["chop_14"]), 2),
        "adx_14": round(float(latest["adx_14"]), 2),
        "chop_gate": bool(latest["chop_gate"]),
        "chop_coiled_prev": bool(latest["chop_coiled"]),
        "uso_80h_trend_z": round(float(latest["uso_80h_trend_z"]), 4),
        "macro_core": round(float(latest["macro_core"]), 4),
        "uso_xop_z20": round(float(latest["uso_xop_z20"]), 4),
        "orth_resid_1d_z": round(float(latest["orth_resid_1d_z"]), 4),
        "chop_macro_score": round(float(latest["chop_macro_score"]), 4),
        "c1_core_score": round(float(latest["c1_core_score"]), 4),
        "mon_thu_ok": bool(latest["mon_thu_ok"]),
        "donch40_hi": round(float(latest["donch40_hi"]), 4),
        "donch40_lo": round(float(latest["donch40_lo"]), 4),
        "sig_t1": int(latest["sig_t1"]),
        "sig_c1": int(latest["sig_c1"]),
        "sig_c1_ramp": int(latest["sig_c1_ramp"]),
        "macro_latest_date": str(macro_df["macro_date"].max()),
        "cot_latest_date": pd.Timestamp(cot_df["report_tuesday"].max()).strftime("%Y-%m-%d"),
    }
    state["last_h1_bar_time"] = latest_h1_iso
    state["last_poll_utc"] = now_utc.isoformat()
    state["latest_radar"] = radar
    save_shadow_state(state)
    append_snapshot_csv(radar)
    return state


# ---------------------------------------------------------------------------
# Status Dashboard (`--status`)
# ---------------------------------------------------------------------------

def print_status() -> None:
    state = load_shadow_state()
    if not state:
        print("No shadow_state.json found yet. Run `--once` first.")
        return

    r = state.get("latest_radar", {})
    print("=" * 108)
    print("USO DUAL-REGIME H1 CORE (sig_t1 + sig_c1) -- FORWARD SHADOW / PAPER INCUBATION STATUS")
    print("=" * 108)
    print(
        f"Incubation Start : {state.get('incubation_start_utc')} | Last Poll: {state.get('last_poll_utc')}\n"
        f"Latest H1 Close  : {r.get('h1_bar_time')} ({r.get('ny_date')} {r.get('ny_hr', 0):02d}:00 NY) | "
        f"M5 Watermark: {state.get('last_processed_m5_time')}\n"
        f"Exogenous Feeds  : Macro completed <= {r.get('macro_latest_date')} | CFTC WTI COT <= {r.get('cot_latest_date')} | MODE: READ-ONLY ZERO ORDERS"
    )

    print("\n[TABLE 1] LIVE USO REGIME & SIGNAL RADAR (Completed H1 Bar)")
    print("-" * 108)
    print(
        f"  USO Close={r.get('uso_close')} (Bid/Ask {r.get('live_bid')}/{r.get('live_ask')}, Spr={r.get('live_spread_bps')}bps) | ATR14={r.get('atr14')}\n"
        f"  Chop Metrics   : er_20={r.get('er_20')} (<0.25?) | chop_14={r.get('chop_14')} (>55.0?) | adx_14={r.get('adx_14')} | chop_gate={r.get('chop_gate')}\n"
        f"  T1 Trend Coil  : uso_80h_trend_z={r.get('uso_80h_trend_z')} (>0.30/<-0.30) | donch40=[{r.get('donch40_lo')}, {r.get('donch40_hi')}] | "
        f"chop_coiled[t-1]={r.get('chop_coiled_prev')} | macro_core={r.get('macro_core')} | mon_thu_ok={r.get('mon_thu_ok')} -> sig_t1={r.get('sig_t1'):+d}\n"
        f"  C1 Chop Fade   : uso_xop_z20={r.get('uso_xop_z20')} | orth_resid_1d_z={r.get('orth_resid_1d_z')} | chop_macro_score={r.get('chop_macro_score')} "
        f"-> c1_core_score={r.get('c1_core_score')} -> sig_c1(0.75)={r.get('sig_c1'):+d} | sig_c1_ramp(0.65)={r.get('sig_c1_ramp'):+d}"
    )

    ref_px = float(r.get("live_bid") or r.get("uso_close") or 0.0)
    print("\n[TABLE 2] PARALLEL PAPER BOOKS & OPEN POSITIONS")
    print("-" * 108)
    print(f"  {'Book':<20} | {'Eq(1x)':>10} | {'Eq(2x)':>10} | {'Open':>4} | {'Notional%':>9} | {'Unrl 1x':>9} | {'Detail'}")
    print("  " + "-" * 104)
    for b_name in BOOK_NAMES:
        bk = state["books"][b_name]
        positions = bk.get("positions", [])
        unrl1 = sum(p["d"] * p["rem_shares"] * (ref_px - p["entry_px_1x"]) for p in positions) if ref_px > 0 else 0.0
        unrl2 = sum(p["d"] * p["rem_shares"] * (ref_px - p["entry_px_2x"]) for p in positions) if ref_px > 0 else 0.0
        eq1 = float(bk["realized_eq_1x"]) + unrl1
        eq2 = float(bk["realized_eq_2x"]) + unrl2
        not_frac = (sum(p["rem_shares"] * ref_px for p in positions) / max(eq1, 1.0)) * 100.0
        det = "FLAT"
        if positions:
            p0 = positions[0]
            tp_str = ",".join(f"TP{t['tier_idx']}={t['tp_px']:.2f}({t['shares']}sh)" if t["tp_px"] else f"RNR({t['shares']}sh)" for t in p0["tranches"] if t["shares"] > 0)
            det = f"#{p0['trade_id']} {p0['sleeve']} {'L' if p0['d']==1 else 'S'} {p0['rem_shares']}sh@{p0['raw_entry_px']:.2f} SL={p0['sl_px']:.2f} [{tp_str}] ({p0['bars_held']}h)"
        print(f"  {b_name:<20} | ${eq1:>9,.2f} | ${eq2:>9,.2f} | {len(positions):>4} | {not_frac:>8.2f}% | ${unrl1:>+8.2f} | {det}")

    print("\n[TABLE 3] CLOSED-TRADE INCUBATION SCORECARD (Graduation Gate: >=50 Trades & >=6 Months Forward)")
    print("-" * 108)
    print(f"  {'Book':<20} | {'Tr':>4} | {'WR%(1x)':>7} | {'PF(1x)':>7} | {'NetR(1x)':>8} | {'PF(2x)':>7} | {'NetR(2x)':>8} | {'Ret(1x)':>8} | {'Ret(2x)':>8}")
    print("  " + "-" * 104)
    for b_name in BOOK_NAMES:
        bk = state["books"][b_name]
        trs = bk.get("closed_trades", [])
        n_tr = len(trs)
        if n_tr == 0:
            print(f"  {b_name:<20} |    0 |     N/A |     N/A |   +0.00R |     N/A |   +0.00R |   +0.00% |   +0.00%   (Collecting forward signals)")
            continue
        r1 = [float(t["r_mult_1x"]) for t in trs]
        r2 = [float(t["r_mult_2x"]) for t in trs]
        wr1 = sum(1 for x in r1 if x > 0) / n_tr * 100.0
        pf1 = sum(x for x in r1 if x > 0) / max(1e-9, -sum(x for x in r1 if x < 0))
        pf2 = sum(x for x in r2 if x > 0) / max(1e-9, -sum(x for x in r2 if x < 0))
        ret1 = (float(bk["realized_eq_1x"]) / INIT_EQUITY - 1.0) * 100.0
        ret2 = (float(bk["realized_eq_2x"]) / INIT_EQUITY - 1.0) * 100.0
        print(f"  {b_name:<20} | {n_tr:>4} | {wr1:>6.1f}% | {pf1:>7.2f} | {sum(r1):>+7.2f}R | {pf2:>7.2f} | {sum(r2):>+7.2f}R | {ret1:>+7.2f}% | {ret2:>+7.2f}%")


# ---------------------------------------------------------------------------
# Offline Parity & Safety Verification (`--verify-parity`)
# ---------------------------------------------------------------------------

def run_verify_parity() -> None:
    print("=" * 96)
    print("VERIFYING SHADOW ENGINE SAFETY, GOVERNANCE & SIGNAL PARITY")
    print("=" * 96)

    # 1. Static AST/Source Security Check: ZERO MT5 order-send calls anywhere in this file
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_calls = {"order_send", "send_guarded_entry_order", "close_mt5_position", "TRADE_ACTION_DEAL", "TRADE_ACTION_SLTP"}
    found_forbidden: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_calls:
            found_forbidden.append(node.attr)
        elif isinstance(node, ast.Name) and node.id in forbidden_calls:
            found_forbidden.append(node.id)
    assert not found_forbidden, f"SECURITY VIOLATION: Forbidden order-send symbol(s): {found_forbidden}"
    print("[PASS 1/4] Static AST Read-Only Guard: 0 broker order-send calls anywhere in shadow engine.")

    # 2. Permanent Governance, Zero-BE & Hamilton Share Split Tests
    assert split_tranche_shares(1, [0.50, 0.25, 0.25]) == [1, 0, 0]
    assert split_tranche_shares(7, [0.34, 0.33, 0.33]) == [3, 2, 2]
    assert _is_friday_liq_bar(4, 15 * 60 + 45, "2026-12-04") is True
    assert _is_friday_liq_bar(4, 12 * 60 + 45, "2026-11-27") is True  # Black Friday early close
    assert _is_friday_liq_bar(3, 15 * 60 + 45, "2026-11-26") is False

    # Step synthetic Long position through TP1 -> SL -> confirm ZERO breakeven move
    test_bk = _new_empty_book("CORE_EXACT_075")
    t0 = pd.Timestamp("2026-11-23 15:00:00+00:00")
    dec0 = {"atr14": 2.0, "c1_core_score": 0.90, "sig_t1": 0, "sig_c1": 1, "sig_c1_ramp": 1}
    step_book_on_subbar(test_bk, "CORE_EXACT_075", t0, 100.0, 104.2, 99.5, 103.5, "2026-11-23", 0, 10, 600, 0, False, dec0, BASE_HALF_COST_FRAC)
    assert len(test_bk["positions"]) == 1
    p = test_bk["positions"][0]
    assert p["breakeven_enabled"] is False
    assert abs(p["sl_px"] - p["init_sl_px"]) < 1e-12, "BE jump occurred!"
    assert p["rem_shares"] < p["total_shares"], "TP1 should have partially closed on bar 1"
    # Verify Sunday entry is strictly blocked
    sun_ts = pd.Timestamp("2026-11-22 15:00:00+00:00")
    sun_bk = _new_empty_book("CORE_EXACT_075")
    step_book_on_subbar(sun_bk, "CORE_EXACT_075", sun_ts, 100.0, 101.0, 99.0, 100.5, "2026-11-22", 6, 10, 600, 6, True, dec0, BASE_HALF_COST_FRAC)
    assert len(sun_bk["positions"]) == 0, "Sunday entry blackout failed!"
    print("[PASS 2/4] Governance Invariants: Zero BE, Hamilton splits, Sunday blackout, Fri 15:45 / Black-Friday liq verified.")

    # 3. Exact Dev & Recent Feature/Signal Parity vs Offline Pipeline Parquets
    h1_by_sym = {sym: pd.read_parquet(DEFAULT_DATA_DIR / f"{sym}_H1.parquet") for sym in CORE_ETFS}
    macro_df = pd.read_parquet(DEFAULT_DATA_DIR / "macro_daily_2013_2026.parquet")
    cot_df = pd.read_parquet(DEFAULT_DATA_DIR / "cftc_wti_disagg_cot_2013_2026.parquet")
    live_sig = compute_live_h1_t1_c1_signals(h1_by_sym, macro_df, cot_df)

    dev_ref = pd.read_parquet(DEFAULT_DATA_DIR / "dev_h1_sleeve_signals.parquet")
    live_dev = live_sig[live_sig["time"] <= dev_ref["time"].max()].reset_index(drop=True)
    assert len(live_dev) == len(dev_ref) and bool((live_dev["time"] == dev_ref["time"]).all())
    for col in ["sig_t1", "sig_c1"]:
        mis = int((live_dev[col].to_numpy() != dev_ref[col].to_numpy()).sum())
        assert mis == 0, f"Dev parity mismatch on {col}: {mis}"
    max_sc_diff = float(np.max(np.abs(live_dev["c1_core_score"].fillna(0.0).to_numpy() - dev_ref["sig_c1_score"].fillna(0.0).to_numpy())))
    assert max_sc_diff < 1e-12, f"c1_core_score diff={max_sc_diff}"
    print(f"[PASS 3/4] Full Dev Parity (18,474 H1 rows): sig_t1=0 mismatches, sig_c1=0 mismatches, max|c1_score diff|={max_sc_diff:.2e}.")

    # 4. Trailing-600 Post-Warmup 2026 Window Check vs USO_H1 Raw Features
    from research.uso_dual_regime.uso_sleeve_signals import build_h1_sleeve_signals
    full_ref, _ = build_h1_sleeve_signals(data_dir=DEFAULT_DATA_DIR, end_ts=None)
    t600_live = live_sig.tail(600).reset_index(drop=True)
    t600_ref = full_ref.tail(600).reset_index(drop=True)
    assert bool((t600_live["time"] == t600_ref["time"]).all())
    for col in ["sig_t1", "sig_c1"]:
        mis6 = int((t600_live[col].to_numpy() != t600_ref[col].to_numpy()).sum())
        assert mis6 == 0, f"Trailing-600 mismatch on {col}: {mis6}"
    print("[PASS 4/4] Trailing-600 Bar Holdout/2026 Parity vs build_h1_sleeve_signals(end_ts=None): 100.0% match (0 mismatches).")


# ---------------------------------------------------------------------------
# Single-Instance Daemon Loop (`--daemon`)
# ---------------------------------------------------------------------------

def _acquire_pid_lock() -> None:
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    if PID_PATH.exists():
        try:
            old_pid = int(PID_PATH.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid():
                import psutil
                if psutil.pid_exists(old_pid):
                    p = psutil.Process(old_pid)
                    cmd = " ".join(p.cmdline())
                    if "uso_t1_c1_shadow_paper.py" in cmd:
                        log(f"Daemon already running (PID {old_pid}). Exiting duplicate.")
                        sys.exit(0)
        except Exception:
            pass
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")


def run_daemon() -> None:
    _acquire_pid_lock()
    log(f"=== USO Dual-Regime H1 Core Shadow Daemon STARTED (PID={os.getpid()}, ZERO LIVE ORDERS) ===")
    try:
        while True:
            try:
                run_live_cycle()
            except Exception as exc:
                log(f"Daemon cycle error: {exc}")
            now_ny = pd.Timestamp.now(NY_TZ)
            mins = now_ny.hour * 60 + now_ny.minute
            is_rth = now_ny.weekday() < 5 and (9 * 60 + 25 <= mins <= 16 * 60 + 5)
            time.sleep(60 if is_rth else 300)
    finally:
        if PID_PATH.exists():
            try:
                if int(PID_PATH.read_text(encoding="utf-8").strip()) == os.getpid():
                    PID_PATH.unlink()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="USO Dual-Regime H1 Core (`sig_t1 + sig_c1`) Shadow/Paper Incubator")
    parser.add_argument("--verify-parity", action="store_true", help="Verify zero order-send AST, governance, and 100%% Dev/2026 signal parity")
    parser.add_argument("--once", action="store_true", help="Run one live read-only evaluation & shadow step cycle")
    parser.add_argument("--status", action="store_true", help="Print live radar, paper books, and closed-trade scorecard")
    parser.add_argument("--daemon", action="store_true", help="Run continuous read-only shadow loop")
    args = parser.parse_args()

    if args.verify_parity:
        run_verify_parity()
    elif args.once:
        run_live_cycle()
        print_status()
    elif args.status:
        print_status()
    elif args.daemon:
        run_daemon()
    else:
        print_status()


if __name__ == "__main__":
    main()
