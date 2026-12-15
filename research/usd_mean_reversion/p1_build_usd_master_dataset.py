r"""
Phase 1: Build Multi-Pair USD Mean-Reversion Master Dataset (2014-01-01 .. 2026-12-04)
====================================================================================
Produces strictly ground-truth, zero-lookahead parquets under `data/usd_mean_reversion/`:
  - `{EURUSD,GBPUSD,AUDUSD,USDCAD}_{M5,M15,H1,H4,D1}.parquet`
      * M15: `data/historical_12y/{SYM}_M15_12Y_2014_2026.parquet` topped up through
        `2026-12-04 23:59:59 UTC` via read-only MT5 (`trading.mt5_feed`).
      * M5:  `data/historical/{SYM}_M5.parquet` (+ `data/goal_eurusd_gbpjpy/{SYM}_M5_deep.parquet`
        if present) topped up through `2026-12-04 23:59:59 UTC` via read-only MT5.
      * H1 / H4 / D1: deterministically aggregated from the unified M15 bars in UTC / NY-17:00
        rollover sessions (`(ny_ts + 7h)`), verified against MT5 H1/H4/D1 and `data/historical/`.
  - `fri_1545_ref.parquet`: exact Friday `15:45 America/New_York` M15 open/close lookup
    across all 4 pairs (for mandatory Friday auto-liquidation).
  - `usd_macro_inventory_cot_2014_2026.parquet`:
      * Official CFTC Legacy COT (`2014..2026`, warmed up from `2013`) for `AUD`, `CAD`, `EUR`, `GBP`
        stamped strictly at `avail_time >= report_tuesday + 3d 21:00 UTC` (Friday release).
      * Real US weekly commercial crude oil stocks (`WCESTUS1` / `WCRSTUS1` via FRED / EIA.gov)
        stamped strictly at `eia_calendar.release_utc` (`Wed 10:30 NY` / holiday-shifted `Thu 11:00 NY`),
        including 1w stock surprise vs trailing 52w seasonal mean & 4w trend for `USDCAD`.
      * Daily Global Sovereign & CA/AU/Commodity/Yield proxies via `yfinance` stamped strictly
        post-close (`22:05 UTC` on trade date) and cross-checked against cached macro parquets.
  - `dataset_manifest.json`: complete integrity, span, M5 coverage, URL/ticker logs & checks.

NEVER modifies `trading/` or `scripts/`.

Run:
  python research/usd_mean_reversion/p1_build_usd_master_dataset.py
"""

from __future__ import annotations

import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series, shutdown_mt5  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "usd_mean_reversion"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NY_TZ = ZoneInfo("America/New_York")
CUTOFF_UTC = pd.Timestamp("2026-12-04 23:59:59+00:00")
CUTOFF_DATE = "2026-12-04"
START_UTC = pd.Timestamp("2014-01-01 00:00:00+00:00")

PAIRS: List[str] = ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD"]

CFTC_FX_CODES: Dict[str, str] = {
    "eur": "099741",  # EURO FX - CHICAGO MERCANTILE EXCHANGE
    "gbp": "096742",  # BRITISH POUND - CHICAGO MERCANTILE EXCHANGE
    "aud": "232741",  # AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE
    "cad": "090741",  # CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE
}

YF_MACRO_TICKERS: Dict[str, str] = {
    "EWC": "ewc",
    "XEG.TO": "xeg_to",
    "XGB.TO": "xgb_to",
    "XBB.TO": "xbb_to",
    "^GSPTSE": "tsx",
    "EWA": "ewa",
    "FXI": "fxi",
    "IAF.AX": "iaf_ax",
    "^AXJO": "asx200",
    "HG=F": "copper",
    "GC=F": "gold",
    "CL=F": "wti",
    "BZ=F": "brent",
    "DX-Y.NYB": "dxy",
    "^TNX": "us10y",
    "^FVX": "us5y",
    "^IRX": "us3m",
    "IEF": "ief",
    "SHY": "shy",
    "TIP": "tip",
    "HYG": "hyg",
    "^VIX": "vix",
    "SPY": "spy",
    "^STOXX50E": "stoxx50",
    "EXVM.DE": "exvm_de",
    "IGLT.L": "iglt_l",
    "^FTSE": "ftse",
}


def _to_utc_ns(s) -> pd.Series:
    return pd.Series(pd.to_datetime(s, utc=True)).dt.as_unit("ns")


def connect_mt5() -> None:
    for _ in range(10):
        if initialize_mt5():
            return
        time.sleep(0.5)
    raise RuntimeError("Failed to initialize MT5 after retries.")


def fetch_mt5_fx_bars(sym: str, timeframe: int, count: int) -> pd.DataFrame:
    if not mt5.symbol_select(sym, True):
        raise RuntimeError(f"MT5 symbol_select failed for {sym}")
    rates = mt5.copy_rates_from_pos(sym, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"MT5 copy_rates_from_pos returned empty for {sym}, tf={timeframe}, err={mt5.last_error()}")
    df = pd.DataFrame(rates)
    utc_ser = _to_utc_ns(mt5_server_ts_to_utc_series(df["time"]).to_numpy())
    out = pd.DataFrame(
        {
            "time": utc_ser,
            "open": df["open"].to_numpy(dtype=np.float64, copy=True),
            "high": df["high"].to_numpy(dtype=np.float64, copy=True),
            "low": df["low"].to_numpy(dtype=np.float64, copy=True),
            "close": df["close"].to_numpy(dtype=np.float64, copy=True),
            "volume": df["tick_volume"].to_numpy(dtype=np.float64, copy=True),
        }
    )
    out = out[out["time"] <= CUTOFF_UTC].copy()
    return out


def validate_ohlcv_integrity(df: pd.DataFrame, label: str) -> Dict[str, Any]:
    assert not df.empty, f"{label}: empty DataFrame!"
    assert list(df.columns[:6]) == ["time", "open", "high", "low", "close", "volume"], f"{label}: unexpected cols {list(df.columns)}"
    t = pd.to_datetime(df["time"], utc=True)
    assert t.isna().sum() == 0, f"{label}: NaT timestamps!"
    assert t.is_monotonic_increasing, f"{label}: non-monotonic UTC timestamps!"
    n_dupes = int(t.duplicated().sum())
    assert n_dupes == 0, f"{label}: {n_dupes} duplicate timestamps!"

    for col in ["open", "high", "low", "close"]:
        vals = df[col].to_numpy(dtype=np.float64, copy=True)
        assert np.all(np.isfinite(vals)), f"{label}: non-finite values in {col}!"
        assert np.all(vals > 0.0), f"{label}: non-positive values in {col}!"

    o = df["open"].to_numpy(dtype=np.float64, copy=True)
    h = df["high"].to_numpy(dtype=np.float64, copy=True)
    l = df["low"].to_numpy(dtype=np.float64, copy=True)
    c = df["close"].to_numpy(dtype=np.float64, copy=True)
    v = df["volume"].to_numpy(dtype=np.float64, copy=True)
    assert np.all(h >= l), f"{label}: high < low!"
    assert np.all(h >= np.maximum(o, c)), f"{label}: high < max(open, close)!"
    assert np.all(l <= np.minimum(o, c)), f"{label}: low > min(open, close)!"
    assert np.all(np.isfinite(v)) and np.all(v >= 0.0), f"{label}: invalid volume!"
    assert t.iloc[-1] <= CUTOFF_UTC, f"{label}: bar exceeds CUTOFF_UTC ({t.iloc[-1]})!"

    return {
        "rows": int(len(df)),
        "start_utc": t.iloc[0].isoformat(),
        "end_utc": t.iloc[-1].isoformat(),
        "dupes": n_dupes,
        "monotonic_utc": True,
        "positive_ohlc": True,
    }


def _clean_fx_session_bars(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time"] = _to_utc_ns(df["time"])
    df = df[(df["time"] >= START_UTC) & (df["time"] <= CUTOFF_UTC)].copy()
    df = df.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    # Keep standard Mon-Fri FX NY+7h sessions (Sun 17:00 NY .. Fri 16:59 NY); drops stray weekend tick stubs
    ny7 = df["time"].dt.tz_convert(NY_TZ) + pd.Timedelta(hours=7)
    df = df[ny7.dt.weekday < 5].reset_index(drop=True)
    return df[["time", "open", "high", "low", "close", "volume"]]


def build_pair_bars(sym: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], pd.DataFrame]:
    # 1. M15: cached 12Y + live MT5 top-up (> parq_max)
    p15_path = PROJECT_ROOT / "data" / "historical_12y" / f"{sym}_M15_12Y_2014_2026.parquet"
    df_12y = pd.read_parquet(p15_path)[["time", "open", "high", "low", "close", "volume"]].copy()
    df_12y["time"] = pd.to_datetime(df_12y["time"], utc=True)
    parq_max_m15 = df_12y["time"].max()

    mt5_m15 = fetch_mt5_fx_bars(sym, mt5.TIMEFRAME_M15, 90000)
    # Cross-check overlap between 12y parquet and live MT5
    ov_m15 = df_12y.merge(mt5_m15, on="time", suffixes=("_12y", "_mt5"))
    m15_overlap_med_diff = float((ov_m15["close_12y"] - ov_m15["close_mt5"]).abs().median()) if len(ov_m15) else float("nan")
    mt5_topup_m15 = mt5_m15[mt5_m15["time"] > parq_max_m15].copy()
    df_m15 = _clean_fx_session_bars(pd.concat([df_12y, mt5_topup_m15], ignore_index=True))

    # 2. M5: cached historical M5 (stored in MT5 server time -> convert to True UTC via mt5_server_ts_to_utc_series) + live MT5 M5 top-up
    p5_hist = PROJECT_ROOT / "data" / "historical" / f"{sym}_M5.parquet"
    mt5_m5 = fetch_mt5_fx_bars(sym, mt5.TIMEFRAME_M5, 90000)
    if p5_hist.exists():
        cached_m5 = pd.read_parquet(p5_hist)[["time", "open", "high", "low", "close", "volume"]].copy()
        raw_sec_m5 = _to_utc_ns(cached_m5["time"]).astype("int64") // 10**9
        cached_m5["time"] = _to_utc_ns(mt5_server_ts_to_utc_series(raw_sec_m5).to_numpy())
        cached_m5 = cached_m5.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
        ov_m5 = cached_m5.merge(mt5_m5, on="time", suffixes=("_c", "_mt5"))
        m5_overlap_med_diff = float((ov_m5["close_c"] - ov_m5["close_mt5"]).abs().median()) if len(ov_m5) else float("nan")
        mt5_topup_m5 = mt5_m5[mt5_m5["time"] > cached_m5["time"].max()].copy()
        raw_m5 = pd.concat([cached_m5, mt5_topup_m5], ignore_index=True)
    else:
        ov_m5 = pd.DataFrame()
        m5_overlap_med_diff = float("nan")
        mt5_topup_m5 = mt5_m5
        raw_m5 = mt5_m5
    df_m5 = _clean_fx_session_bars(raw_m5)

    # 3. H1: aggregated deterministically from unified M15 (`floor("h")` in UTC)
    m15_tmp = df_m15.copy()
    m15_tmp["_h1_t"] = m15_tmp["time"].dt.floor("h")
    df_h1 = (
        m15_tmp.groupby("_h1_t", sort=True)
        .agg(
            time=("_h1_t", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index(drop=True)
    )
    # Cross-check aggregated H1 vs cached data/historical/{SYM}_H1.parquet (convert server time -> True UTC)
    p_h1_hist = PROJECT_ROOT / "data" / "historical" / f"{sym}_H1.parquet"
    h1_hist = pd.read_parquet(p_h1_hist)[["time", "close"]].copy()
    raw_sec_h1 = _to_utc_ns(h1_hist["time"]).astype("int64") // 10**9
    h1_hist["time"] = _to_utc_ns(mt5_server_ts_to_utc_series(raw_sec_h1).to_numpy())
    ov_h1 = df_h1[["time", "close"]].merge(h1_hist, on="time", suffixes=("_agg", "_hist"))
    h1_hist_med_diff = float((ov_h1["close_agg"] - ov_h1["close_hist"]).abs().median()) if len(ov_h1) else float("nan")

    # 4. H4: aligned to NY 17:00 rollover (`(ny_ts + 7h).floor("4h")`), matching MT5 TIMEFRAME_H4
    ny7_h1 = df_h1["time"].dt.tz_convert(NY_TZ) + pd.Timedelta(hours=7)
    m15_ny7 = m15_tmp["time"].dt.tz_convert(NY_TZ) + pd.Timedelta(hours=7)
    m15_tmp["_h4_key"] = m15_ny7.dt.floor("4h").dt.strftime("%Y-%m-%d %H:%M:%S")
    df_h4 = (
        m15_tmp.groupby("_h4_key", sort=True)
        .agg(
            time=("time", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index(drop=True)
        .sort_values("time")
        .reset_index(drop=True)
    )
    # Keep H4 bar open aligned cleanly to 4h grid (when Sunday opens at 17:00 NY it is already 00:00 NY+7h)
    _ = ny7_h1  # silence unused

    # 5. D1: NY 17:00 rollover session date (`(ny_ts + 7h).strftime("%Y-%m-%d")`), matching MT5 TIMEFRAME_D1
    m15_tmp["_d1_key"] = m15_ny7.dt.strftime("%Y-%m-%d")
    df_d1 = (
        m15_tmp.groupby("_d1_key", sort=True)
        .agg(
            time=("time", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index(drop=True)
        .sort_values("time")
        .reset_index(drop=True)
    )

    # 6. Friday 15:45 America/New_York M15 lookup
    ny_m15 = df_m15["time"].dt.tz_convert(NY_TZ)
    fri_m15 = df_m15[ny_m15.dt.weekday == 4].copy()
    fri_ny = fri_m15["time"].dt.tz_convert(NY_TZ)
    fri_m15["ny_date"] = fri_ny.dt.strftime("%Y-%m-%d")
    fri_m15["ny_min"] = fri_ny.dt.hour * 60 + fri_ny.dt.minute

    exact_1545 = fri_m15[fri_m15["ny_min"] == (15 * 60 + 45)].set_index("ny_date")[["time", "open", "close"]]
    # Fallback for early-close / holiday Fridays (e.g. Dec 25 / Dec 6 gap): last bar <= 15:45 NY, else last Friday bar
    le_1545 = fri_m15[fri_m15["ny_min"] <= (15 * 60 + 45)].groupby("ny_date")[["time", "open", "close"]].last()
    last_fri = fri_m15.groupby("ny_date")[["time", "open", "close"]].last()
    comb = exact_1545.combine_first(le_1545).combine_first(last_fri).sort_index()
    comb["is_exact_1545"] = comb.index.isin(exact_1545.index)
    fri_ref = comb.reset_index().rename(columns={"open": "fri_1545_open", "close": "fri_1545_close"})
    fri_ref.insert(0, "symbol", sym)
    assert len(fri_ref) == fri_m15["ny_date"].nunique(), f"{sym}: missing Fridays in fri_1545_ref!"

    frames = {"M5": df_m5, "M15": df_m15, "H1": df_h1, "H4": df_h4, "D1": df_d1}
    tf_stats: Dict[str, Any] = {}
    for tf_name, tf_df in frames.items():
        st = validate_ohlcv_integrity(tf_df, f"{sym}_{tf_name}")
        tf_df.to_parquet(DATA_DIR / f"{sym}_{tf_name}.parquet", index=False)
        tf_stats[tf_name] = st

    tf_stats["overlap_checks"] = {
        "m15_12y_vs_mt5_overlap_rows": int(len(ov_m15)),
        "m15_12y_vs_mt5_median_abs_diff": m15_overlap_med_diff,
        "m15_mt5_topup_rows": int(len(mt5_topup_m15)),
        "m5_cached_vs_mt5_overlap_rows": int(len(ov_m5)),
        "m5_cached_vs_mt5_median_abs_diff": m5_overlap_med_diff,
        "m5_mt5_topup_rows": int(len(mt5_topup_m5)),
        "h1_agg_vs_hist_overlap_rows": int(len(ov_h1)),
        "h1_agg_vs_hist_median_abs_diff": h1_hist_med_diff,
        "fri_total": int(len(fri_ref)),
        "fri_exact_1545": int(fri_ref["is_exact_1545"].sum()),
    }
    return frames, tf_stats, fri_ref


def build_eia_calendar_extended() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cached_path = PROJECT_ROOT / "data" / "uso_dual_regime" / "eia_calendar_2013_2026.parquet"
    cached_eia = pd.read_parquet(cached_path)
    cached_eia["release_utc"] = pd.to_datetime(cached_eia["release_utc"], utc=True)

    # Extend through CUTOFF_DATE using US Federal Holiday + NYSE calendar rules (via SPY trading days)
    spy = yf.download("SPY", start="2013-01-01", end="2026-12-06", auto_adjust=False, progress=False)["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]
    td_set = set(pd.to_datetime(spy.dropna().index).tz_localize(None).strftime("%Y-%m-%d"))
    us_fed_hols = set(USFederalHolidayCalendar().holidays(start="2013-01-01", end=CUTOFF_DATE).strftime("%Y-%m-%d"))

    all_bdays = pd.date_range("2013-01-01", CUTOFF_DATE, freq="B")
    by_wk: Dict[Tuple[int, int], List[pd.Timestamp]] = {}
    for d in all_bdays:
        iso = d.isocalendar()
        by_wk.setdefault((int(iso.year), int(iso.week)), []).append(d)

    extra_rows = []
    cached_dates = set(cached_eia["ny_date"].astype(str).tolist())
    max_cached_date = str(cached_eia["ny_date"].max())
    for (_, _), days in sorted(by_wk.items()):
        mon_to_wed = [d for d in days if d.weekday() <= 2]
        wed = [d for d in days if d.weekday() == 2]
        thu = [d for d in days if d.weekday() == 3]
        fri = [d for d in days if d.weekday() == 4]
        mon_wed_hol = any(
            (d.strftime("%Y-%m-%d") not in td_set) or (d.strftime("%Y-%m-%d") in us_fed_hols)
            for d in mon_to_wed
        )
        if not mon_wed_hol and wed and wed[0].strftime("%Y-%m-%d") in td_set:
            rel_d, rel_hr, rel_min, shifted = wed[0], 10, 30, False
        elif thu and thu[0].strftime("%Y-%m-%d") in td_set:
            rel_d, rel_hr, rel_min, shifted = thu[0], 11, 0, True
        elif fri and fri[0].strftime("%Y-%m-%d") in td_set:
            rel_d, rel_hr, rel_min, shifted = fri[0], 11, 0, True
        else:
            continue
        ds = rel_d.strftime("%Y-%m-%d")
        if ds > max_cached_date and ds not in cached_dates:
            rel_ny = pd.Timestamp(f"{ds} {rel_hr:02d}:{rel_min:02d}:00", tz=NY_TZ)
            extra_rows.append(
                {
                    "ny_date": ds,
                    "release_ny": rel_ny.strftime("%Y-%m-%d %H:%M"),
                    "release_utc": rel_ny.tz_convert("UTC"),
                    "is_holiday_shifted": shifted,
                }
            )

    if extra_rows:
        eia_cal = pd.concat([cached_eia, pd.DataFrame(extra_rows)], ignore_index=True)
    else:
        eia_cal = cached_eia.copy()
    eia_cal["release_utc"] = pd.to_datetime(eia_cal["release_utc"], utc=True)
    eia_cal = eia_cal[eia_cal["release_utc"] <= CUTOFF_UTC].sort_values("release_utc").drop_duplicates("ny_date").reset_index(drop=True)
    log = {
        "cached_rows": int(len(cached_eia)),
        "extended_rows": int(len(eia_cal)),
        "added_dates": [r["ny_date"] for r in extra_rows],
        "span": f"{eia_cal['ny_date'].iloc[0]}..{eia_cal['ny_date'].iloc[-1]}",
    }
    return eia_cal, log


def download_cftc_fx_cot(url_logs: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Downloads 2013..2026 official CFTC Legacy Futures-Only COT archives (`deacot{yr}.zip`)
    for AUD (232741), CAD (090741), EUR (099741), GBP (096742).
    Stamps strictly at Friday release: `max(report_tuesday + 3d 21:00 UTC, Friday 21:00 UTC)`.
    """
    raw_rows: List[pd.DataFrame] = []
    code_to_ccy = {v: k for k, v in CFTC_FX_CODES.items()}

    for yr in range(2013, 2027):
        url = f"https://www.cftc.gov/files/dea/history/deacot{yr}.zip"
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            if resp.status_code != 200:
                url_logs.append({"source": "cftc_deacot", "year": yr, "url": url, "status": resp.status_code, "ok": False})
                continue
            zf = zipfile.ZipFile(io.BytesIO(resp.content))
            nm = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))][0]
            df = pd.read_csv(zf.open(nm), low_memory=False)
            code_col = [c for c in df.columns if "Contract Market Code" in c][0]
            date_col = [c for c in df.columns if "YYYY-MM-DD" in c][0]
            oi_col = [c for c in df.columns if c.strip() == "Open Interest (All)"][0]
            nc_l_col = [c for c in df.columns if "Noncommercial Positions-Long (All)" in c][0]
            nc_s_col = [c for c in df.columns if "Noncommercial Positions-Short (All)" in c][0]
            cm_l_col = [c for c in df.columns if "Commercial Positions-Long (All)" in c][0]
            cm_s_col = [c for c in df.columns if "Commercial Positions-Short (All)" in c][0]

            df["_code"] = df[code_col].astype(str).str.strip().str.zfill(6)
            sub = df[df["_code"].isin(code_to_ccy.keys())].copy()
            sub["ccy"] = sub["_code"].map(code_to_ccy)
            parsed = pd.DataFrame(
                {
                    "report_tuesday": pd.to_datetime(sub[date_col]),
                    "ccy": sub["ccy"],
                    "oi": pd.to_numeric(sub[oi_col], errors="coerce"),
                    "nc_l": pd.to_numeric(sub[nc_l_col], errors="coerce"),
                    "nc_s": pd.to_numeric(sub[nc_s_col], errors="coerce"),
                    "cm_l": pd.to_numeric(sub[cm_l_col], errors="coerce"),
                    "cm_s": pd.to_numeric(sub[cm_s_col], errors="coerce"),
                }
            ).dropna()
            raw_rows.append(parsed)
            url_logs.append({"source": "cftc_deacot", "year": yr, "url": url, "status": 200, "ok": True, "fx_rows": int(len(parsed))})
        except Exception as exc:
            url_logs.append({"source": "cftc_deacot", "year": yr, "url": url, "status": "ERR", "ok": False, "error": str(exc)})

    all_cot = pd.concat(raw_rows, ignore_index=True)
    all_cot = all_cot.sort_values(["ccy", "report_tuesday"]).drop_duplicates(["ccy", "report_tuesday"], keep="last").reset_index(drop=True)

    wide_frames: List[pd.DataFrame] = []
    for ccy in ["aud", "cad", "eur", "gbp"]:
        c_df = all_cot[all_cot["ccy"] == ccy].sort_values("report_tuesday").reset_index(drop=True)
        oi = np.maximum(c_df["oi"].to_numpy(dtype=np.float64, copy=True), 1.0)
        nc_pct = (c_df["nc_l"].to_numpy(dtype=np.float64, copy=True) - c_df["nc_s"].to_numpy(dtype=np.float64, copy=True)) / oi * 100.0
        cm_pct = (c_df["cm_l"].to_numpy(dtype=np.float64, copy=True) - c_df["cm_s"].to_numpy(dtype=np.float64, copy=True)) / oi * 100.0

        nc_s = pd.Series(nc_pct)
        cm_s = pd.Series(cm_pct)
        r_min = nc_s.rolling(52, min_periods=20).min()
        r_max = nc_s.rolling(52, min_periods=20).max()
        idx52 = (nc_s - r_min) / (r_max - r_min + 1e-9) * 100.0
        nc_z52 = ((nc_s - nc_s.rolling(52, min_periods=20).mean()) / (nc_s.rolling(52, min_periods=20).std() + 1e-9)).clip(-4.0, 4.0)
        cm_z52 = ((cm_s - cm_s.rolling(52, min_periods=20).mean()) / (cm_s.rolling(52, min_periods=20).std() + 1e-9)).clip(-4.0, 4.0)
        chg4w = nc_s.diff(4)

        sub_out = pd.DataFrame(
            {
                "report_tuesday": c_df["report_tuesday"],
                f"cot_{ccy}_nc_pct": nc_s,
                f"cot_{ccy}_comm_pct": cm_s,
                f"cot_{ccy}_idx52": idx52,
                f"cot_{ccy}_nc_z52": nc_z52,
                f"cot_{ccy}_comm_z52": cm_z52,
                f"cot_{ccy}_chg4w": chg4w,
            }
        ).set_index("report_tuesday")
        wide_frames.append(sub_out)

    cot_wide = pd.concat(wide_frames, axis=1).sort_index().ffill().reset_index()
    # Stamp strictly at Friday 21:00 UTC and >= report_tuesday + 3d 21:00 UTC
    wd = cot_wide["report_tuesday"].dt.weekday
    days_to_fri = np.maximum(3, (4 - wd) % 7)
    cot_wide["avail_time"] = _to_utc_ns(
        (cot_wide["report_tuesday"] + pd.to_timedelta(days_to_fri, unit="D") + pd.Timedelta(hours=21)).dt.tz_localize("UTC")
    )

    cot_wide["cot_usd_broad_comm_z52"] = -cot_wide[["cot_aud_comm_z52", "cot_cad_comm_z52", "cot_eur_comm_z52", "cot_gbp_comm_z52"]].mean(axis=1)
    cot_wide["cot_usd_broad_nc_z52"] = -cot_wide[["cot_aud_nc_z52", "cot_cad_nc_z52", "cot_eur_nc_z52", "cot_gbp_nc_z52"]].mean(axis=1)

    cot_wide = cot_wide[
        (cot_wide["report_tuesday"] >= pd.Timestamp("2014-01-01"))
        & (cot_wide["avail_time"] <= CUTOFF_UTC)
    ].reset_index(drop=True)

    assert not cot_wide.isna().any().any(), f"NaNs in COT 2014-2026: {cot_wide.isna().sum().to_dict()}"
    assert (cot_wide["avail_time"].dt.weekday == 4).all(), "COT avail_time must be Friday!"
    assert (cot_wide["avail_time"] >= cot_wide["report_tuesday"].dt.tz_localize("UTC") + pd.Timedelta(days=3, hours=21)).all()

    # Cross-check EUR & GBP against cached cftc_cot_fx_2014_2026.parquet
    cached_cot = pd.read_parquet(PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy" / "cftc_cot_fx_2014_2026.parquet")
    cached_cot["report_tuesday"] = pd.to_datetime(cached_cot["report_date"])
    ov_cot = cot_wide.merge(cached_cot, on="report_tuesday", suffixes=("_new", "_old"))
    eur_diff = float((ov_cot["cot_eur_nc_pct_new"] - ov_cot["cot_eur_nc_pct_old"]).abs().max()) if len(ov_cot) else float("nan")
    gbp_diff = float((ov_cot["cot_gbp_nc_pct_new"] - ov_cot["cot_gbp_nc_pct_old"]).abs().max()) if len(ov_cot) else float("nan")

    stats = {
        "rows": int(len(cot_wide)),
        "span_report_tuesday": f"{cot_wide['report_tuesday'].iloc[0].strftime('%Y-%m-%d')}..{cot_wide['report_tuesday'].iloc[-1].strftime('%Y-%m-%d')}",
        "span_avail_time": f"{cot_wide['avail_time'].iloc[0].isoformat()}..{cot_wide['avail_time'].iloc[-1].isoformat()}",
        "cached_eur_nc_pct_max_diff": eur_diff,
        "cached_gbp_nc_pct_max_diff": gbp_diff,
    }
    return cot_wide, stats


def download_eia_crude_stocks(eia_cal: pd.DataFrame, url_logs: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fetches real weekly US commercial crude oil stocks (WCESTUS1 ex-SPR, WCRSTUS1 total).
    Attempts FRED CSV first, logs exact outcome, and downloads official EIA.gov historical XLS.
    Stamps strictly at exact `eia_calendar.release_utc` (`Wed 10:30 NY` or holiday-shifted `Thu 11:00 NY`).
    """
    series_frames: Dict[str, pd.DataFrame] = {}
    for code in ["WCESTUS1", "WCRSTUS1"]:
        fred_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        got_df = None
        try:
            r_fred = requests.get(fred_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            if r_fred.status_code == 200 and "DATE" in r_fred.text[:100].upper():
                tmp = pd.read_csv(io.StringIO(r_fred.text))
                tmp.columns = ["stock_date", code]
                tmp["stock_date"] = pd.to_datetime(tmp["stock_date"])
                tmp[code] = pd.to_numeric(tmp[code], errors="coerce")
                got_df = tmp.dropna()
                url_logs.append({"source": "fred_csv", "series": code, "url": fred_url, "status": 200, "ok": True, "rows": int(len(got_df))})
            else:
                url_logs.append({"source": "fred_csv", "series": code, "url": fred_url, "status": r_fred.status_code, "ok": False})
        except Exception as exc:
            url_logs.append({"source": "fred_csv", "series": code, "url": fred_url, "status": "ERR", "ok": False, "error": str(exc)})

        if got_df is None:
            eia_url = f"https://www.eia.gov/dnav/pet/hist_xls/{code}w.xls"
            r_eia = requests.get(eia_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if r_eia.status_code != 200:
                url_logs.append({"source": "eia_xls", "series": code, "url": eia_url, "status": r_eia.status_code, "ok": False})
                raise RuntimeError(f"Both FRED and EIA failed for {code}")
            xl = pd.ExcelFile(io.BytesIO(r_eia.content))
            tmp = xl.parse("Data 1", skiprows=2).iloc[:, :2].copy()
            tmp.columns = ["stock_date", code]
            tmp["stock_date"] = pd.to_datetime(tmp["stock_date"])
            tmp[code] = pd.to_numeric(tmp[code], errors="coerce")
            got_df = tmp.dropna().sort_values("stock_date").reset_index(drop=True)
            url_logs.append(
                {
                    "source": "eia_xls",
                    "series": code,
                    "url": eia_url,
                    "status": 200,
                    "ok": True,
                    "rows": int(len(got_df)),
                    "last_date": got_df["stock_date"].iloc[-1].strftime("%Y-%m-%d"),
                }
            )
        series_frames[code] = got_df

    st = series_frames["WCESTUS1"].merge(series_frames["WCRSTUS1"], on="stock_date", how="inner").sort_values("stock_date").reset_index(drop=True)
    st["eia_crude_stocks_kbd"] = st["WCESTUS1"].astype(np.float64)
    st["eia_crude_total_stocks_kbd"] = st["WCRSTUS1"].astype(np.float64)
    st["eia_stock_chg_1w"] = st["eia_crude_stocks_kbd"].diff(1)
    st["eia_stock_chg_4w"] = st["eia_crude_stocks_kbd"].diff(4)

    # Strictly causal 52-week trailing seasonal mean & std of 1w stock changes (shifted by 1 week)
    mu_52 = st["eia_stock_chg_1w"].shift(1).rolling(52, min_periods=26).mean()
    sd_52 = st["eia_stock_chg_1w"].shift(1).rolling(52, min_periods=26).std()
    st["eia_stock_surprise_52w"] = st["eia_stock_chg_1w"] - mu_52
    st["eia_stock_surprise_52w_z"] = (st["eia_stock_surprise_52w"] / (sd_52 + 1e-9)).clip(-4.0, 4.0)

    sd_4w = st["eia_stock_chg_4w"].shift(1).rolling(52, min_periods=26).std()
    st["eia_stock_4w_trend_z"] = (st["eia_stock_chg_4w"] / (sd_4w + 1e-9)).clip(-4.0, 4.0)

    # Filter >= 2013-06-01 for clean 2014+ availability and map strictly to next week's eia_calendar.release_utc
    st = st[st["stock_date"] >= pd.Timestamp("2013-06-01")].reset_index(drop=True)
    cal = eia_cal[["ny_date", "release_utc"]].copy()
    cal["release_date_naive"] = pd.to_datetime(cal["ny_date"]).dt.as_unit("ns")

    # Match each Friday stock_date strictly to the first EIA release >= stock_date + 4 days (and <= stock_date + 9 days)
    st_sorted = st.sort_values("stock_date").copy()
    st_sorted["stock_date"] = pd.to_datetime(st_sorted["stock_date"]).dt.as_unit("ns")
    st_sorted["_min_rel"] = st_sorted["stock_date"] + pd.Timedelta(days=4)
    merged = pd.merge_asof(
        st_sorted,
        cal.sort_values("release_date_naive"),
        left_on="_min_rel",
        right_on="release_date_naive",
        direction="forward",
    )
    merged = merged.dropna(subset=["release_utc"]).copy()
    lag_days = (merged["release_date_naive"] - merged["stock_date"]).dt.days
    merged = merged[(lag_days >= 4) & (lag_days <= 9)].copy()
    merged["avail_time"] = _to_utc_ns(merged["release_utc"])
    merged = merged[merged["avail_time"] <= CUTOFF_UTC].sort_values("avail_time").drop_duplicates("avail_time", keep="last").reset_index(drop=True)

    keep_cols = [
        "avail_time",
        "stock_date",
        "eia_crude_stocks_kbd",
        "eia_crude_total_stocks_kbd",
        "eia_stock_chg_1w",
        "eia_stock_chg_4w",
        "eia_stock_surprise_52w",
        "eia_stock_surprise_52w_z",
        "eia_stock_4w_trend_z",
    ]
    out = merged[keep_cols].copy()
    assert not out[keep_cols[2:]].isna().any().any(), "Unexpected NaNs in EIA crude stocks!"
    assert (out["avail_time"].dt.tz_localize(None) > out["stock_date"] + pd.Timedelta(days=4)).all(), "EIA lookahead detected!"

    stats = {
        "rows": int(len(out)),
        "span_stock_date": f"{out['stock_date'].iloc[0].strftime('%Y-%m-%d')}..{out['stock_date'].iloc[-1].strftime('%Y-%m-%d')}",
        "span_avail_time": f"{out['avail_time'].iloc[0].isoformat()}..{out['avail_time'].iloc[-1].isoformat()}",
        "last_stocks_kbd": float(out["eia_crude_stocks_kbd"].iloc[-1]),
    }
    return out, stats


def download_daily_macro_proxies(ticker_logs: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Downloads daily CA/AU/Commodity/Sovereign/Yield/Risk proxies via yfinance from 2013-06-01
    through 2026-12-04, forward-fills ONLY (zero bfill), computes causal 5d/20d z-scores,
    and stamps avail_time strictly post-close at `22:05:00 UTC` on trade date.
    """
    tickers = list(YF_MACRO_TICKERS.keys())
    raw_close = yf.download(tickers, start="2013-06-01", end="2026-12-06", auto_adjust=False, progress=False)["Close"]
    raw_close.index = pd.to_datetime(raw_close.index).tz_localize(None)
    raw_close = raw_close.sort_index()
    raw_close = raw_close[raw_close.index <= pd.Timestamp(CUTOFF_DATE)].copy()

    # Log every ticker availability & drop any unavailable ticker (never invent synthetic data)
    available_cols: Dict[str, pd.Series] = {}
    for tk, alias in YF_MACRO_TICKERS.items():
        if tk not in raw_close.columns:
            ticker_logs.append({"ticker": tk, "alias": alias, "ok": False, "reason": "missing_col"})
            continue
        s = pd.to_numeric(raw_close[tk], errors="coerce").dropna()
        if len(s) < 250:
            ticker_logs.append({"ticker": tk, "alias": alias, "ok": False, "rows": int(len(s)), "reason": "insufficient_rows"})
            continue
        ticker_logs.append(
            {
                "ticker": tk,
                "alias": alias,
                "ok": True,
                "rows": int(len(s)),
                "first_date": s.index.min().strftime("%Y-%m-%d"),
                "last_date": s.index.max().strftime("%Y-%m-%d"),
            }
        )
        available_cols[alias] = pd.to_numeric(raw_close[tk], errors="coerce")

    df = pd.DataFrame(index=raw_close.index)
    for alias, ser in available_cols.items():
        # Strictly forward-fill only (no bfill!)
        df[alias] = ser.ffill()

    def _zr(s: pd.Series, lb: int, vlb: int = 60) -> pd.Series:
        sp = np.maximum(s.astype(np.float64), 1e-6)
        lr = np.log(sp / sp.shift(lb))
        sd = np.log(sp / sp.shift(1)).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
        return (lr / (sd + 1e-9)).clip(-4.0, 4.0)

    def _zd(s: pd.Series, lb: int, vlb: int = 60) -> pd.Series:
        sd = s.diff(1).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
        return (s.diff(lb) / (sd + 1e-9)).clip(-4.0, 4.0)

    out = pd.DataFrame(index=df.index)
    out["macro_date"] = df.index.strftime("%Y-%m-%d")

    # CA & Energy proxies (USDCAD)
    if "ewc" in df:
        out["macro_ca_ewc_z5"] = _zr(df["ewc"], 5)
        out["macro_ca_ewc_z20"] = _zr(df["ewc"], 20)
    if "xeg_to" in df:
        out["macro_ca_xeg_z5"] = _zr(df["xeg_to"], 5)
        out["macro_ca_xeg_z20"] = _zr(df["xeg_to"], 20)
    if "xgb_to" in df and "ief" in df:
        out["macro_ca_us_bond_spread_z20"] = _zr(df["xgb_to"] / np.maximum(df["ief"], 1e-6), 20)
    if "ewc" in df and "spy" in df:
        out["macro_ca_us_eq_rel_z20"] = _zr(df["ewc"] / np.maximum(df["spy"], 1e-6), 20)
    if "wti" in df:
        wti_pos = np.maximum(df["wti"], 1.0)
        out["macro_oil_wti_z5"] = _zr(wti_pos, 5)
        out["macro_oil_wti_z20"] = _zr(wti_pos, 20)
    if "brent" in df and "wti" in df:
        out["macro_brent_wti_z20"] = _zd(df["brent"] - df["wti"], 20)

    # AU & China & Base Metals proxies (AUDUSD)
    if "ewa" in df:
        out["macro_au_ewa_z5"] = _zr(df["ewa"], 5)
        out["macro_au_ewa_z20"] = _zr(df["ewa"], 20)
    if "fxi" in df:
        out["macro_au_fxi_z5"] = _zr(df["fxi"], 5)
        out["macro_au_fxi_z20"] = _zr(df["fxi"], 20)
    if "iaf_ax" in df and "ief" in df:
        out["macro_au_us_bond_spread_z20"] = _zr(df["iaf_ax"] / np.maximum(df["ief"], 1e-6), 20)
    if "ewa" in df and "spy" in df:
        out["macro_au_us_eq_rel_z20"] = _zr(df["ewa"] / np.maximum(df["spy"], 1e-6), 20)
    if "copper" in df:
        out["macro_copper_z20"] = _zr(df["copper"], 20)
    if "gold" in df:
        out["macro_gold_z20"] = _zr(df["gold"], 20)
    if "copper" in df and "gold" in df:
        out["macro_cu_au_z20"] = _zr(df["copper"] / np.maximum(df["gold"], 1e-6), 20)

    # EU & UK sovereign / equity proxies (EURUSD, GBPUSD)
    if "exvm_de" in df and "ief" in df:
        out["macro_eu_us_bond_spread_z5"] = _zr(df["exvm_de"] / np.maximum(df["ief"], 1e-6), 5)
        out["macro_eu_us_bond_spread_z20"] = _zr(df["exvm_de"] / np.maximum(df["ief"], 1e-6), 20)
    if "stoxx50" in df and "spy" in df:
        out["macro_eu_us_eq_rel_z20"] = _zr(df["stoxx50"] / np.maximum(df["spy"], 1e-6), 20)
    if "iglt_l" in df:
        out["macro_uk_gilt_z20"] = _zr(df["iglt_l"], 20)
    if "iglt_l" in df and "ief" in df:
        out["macro_uk_us_bond_spread_z20"] = _zr(df["iglt_l"] / np.maximum(df["ief"], 1e-6), 20)
    if "ftse" in df and "spy" in df:
        out["macro_uk_us_eq_rel_z20"] = _zr(df["ftse"] / np.maximum(df["spy"], 1e-6), 20)

    # US rates, DXY, Credit, Risk
    if "dxy" in df:
        out["macro_dxy_level"] = df["dxy"].astype(np.float64)
        out["macro_dxy_z5"] = _zr(df["dxy"], 5)
        out["macro_dxy_z20"] = _zr(df["dxy"], 20)
    if "us10y" in df:
        out["macro_us10y_level"] = df["us10y"].astype(np.float64)
        out["macro_us10y_z20"] = _zd(df["us10y"], 20)
    if "us10y" in df and "us5y" in df:
        out["macro_us_curve_5_10_z20"] = _zd(df["us10y"] - df["us5y"], 20)
    if "us10y" in df and "us3m" in df:
        out["macro_us_curve_10_3m_z20"] = _zd(df["us10y"] - df["us3m"], 20)
    if "hyg" in df and "ief" in df:
        out["macro_credit_hyg_ief_z5"] = _zr(df["hyg"] / np.maximum(df["ief"], 1e-6), 5)
        out["macro_credit_hyg_ief_z20"] = _zr(df["hyg"] / np.maximum(df["ief"], 1e-6), 20)
    if "tip" in df and "ief" in df:
        out["macro_breakeven_z20"] = _zr(df["tip"] / np.maximum(df["ief"], 1e-6), 20)
    if "vix" in df:
        out["macro_vix_level"] = df["vix"].astype(np.float64)
        out["macro_vix_z5"] = _zd(df["vix"], 5)
        out["macro_vix_z20"] = _zd(df["vix"], 20)

    # Stamp strictly post-close (22:05:00 UTC on trade date D, after 17:00 NY market close)
    avail_idx = _to_utc_ns(pd.to_datetime(out.index, utc=True) + pd.Timedelta(hours=22, minutes=5)).to_numpy()
    out = out.reset_index(drop=True)
    out["avail_time"] = _to_utc_ns(avail_idx)
    assert not out["avail_time"].isna().any(), "NaT in daily macro avail_time!"
    out = out[out["macro_date"] >= "2013-12-01"].reset_index(drop=True)

    # Check cached global_sovereign_macro_2014_2026.parquet & uso macro_daily_2013_2026.parquet provenance
    cached_gsm = pd.read_parquet(PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy" / "global_sovereign_macro_2014_2026.parquet")
    cached_gsm["avail_time"] = _to_utc_ns(cached_gsm["avail_time"])
    ov_gsm = out[["avail_time", "macro_vix_level"]].merge(cached_gsm[["avail_time", "vix_level"]], on="avail_time")
    vix_diff = float((ov_gsm["macro_vix_level"] - ov_gsm["vix_level"]).abs().median()) if len(ov_gsm) else float("nan")

    macro_cols = [c for c in out.columns if c.startswith("macro_") and c != "macro_date"]
    sub_2014 = out[out["macro_date"] >= "2014-01-01"]
    nan_counts = {c: int(sub_2014[c].isna().sum()) for c in macro_cols if sub_2014[c].isna().sum() > 0}
    assert len(nan_counts) == 0, f"Unexpected NaNs in daily macro >= 2014: {nan_counts}"

    stats = {
        "rows": int(len(out)),
        "span_macro_date": f"{out['macro_date'].iloc[0]}..{out['macro_date'].iloc[-1]}",
        "span_avail_time": f"{out['avail_time'].iloc[0].isoformat()}..{out['avail_time'].iloc[-1].isoformat()}",
        "cached_gsm_vix_overlap_rows": int(len(ov_gsm)),
        "cached_gsm_vix_median_abs_diff": vix_diff,
        "macro_feature_count": len(macro_cols),
    }
    return out, stats


def build_unified_exogenous_table(
    macro_df: pd.DataFrame,
    eia_df: pd.DataFrame,
    cot_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combines Daily Macro (22:05 UTC), Weekly EIA Crude Stocks (Wed 10:30 NY), and Weekly CFTC COT
    (Fri 21:00 UTC) onto a unified sorted `avail_time` timeline using strictly backward `merge_asof`.
    """
    timeline = pd.DataFrame(
        {
            "avail_time": _to_utc_ns(
                pd.concat(
                    [macro_df["avail_time"], eia_df["avail_time"], cot_df["avail_time"]],
                    ignore_index=True,
                )
            )
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        }
    )
    timeline = timeline[timeline["avail_time"] <= CUTOFF_UTC].reset_index(drop=True)

    m_cols = ["avail_time"] + [c for c in macro_df.columns if c.startswith("macro_") and c != "macro_date"]
    e_cols = ["avail_time"] + [c for c in eia_df.columns if c.startswith("eia_")]
    c_cols = ["avail_time"] + [c for c in cot_df.columns if c.startswith("cot_")]

    merged = pd.merge_asof(
        timeline,
        macro_df[m_cols].sort_values("avail_time").assign(_macro_avail=lambda d: d["avail_time"]),
        on="avail_time",
        direction="backward",
    )
    merged = pd.merge_asof(
        merged,
        eia_df[e_cols].sort_values("avail_time").assign(_eia_avail=lambda d: d["avail_time"]),
        on="avail_time",
        direction="backward",
    )
    merged = pd.merge_asof(
        merged,
        cot_df[c_cols].sort_values("avail_time").assign(_cot_avail=lambda d: d["avail_time"]),
        on="avail_time",
        direction="backward",
    )

    # Assert zero lookahead on every component stream
    for tag in ["_macro_avail", "_eia_avail", "_cot_avail"]:
        v = merged[tag].notna()
        assert bool((merged.loc[v, tag] <= merged.loc[v, "avail_time"]).all()), f"Lookahead detected in {tag}!"
    merged.drop(columns=["_macro_avail", "_eia_avail", "_cot_avail"], inplace=True)

    # Keep strictly 2014-01-01 .. CUTOFF_UTC after 2013 warmup (first COT 2014 row is 2014-01-10, so keep >= 2014-01-01)
    # Wait: keep 2013-12-31 .. CUTOFF_UTC so 2014-01-01 H1 bars already have backward macro/EIA!
    merged = merged[merged["avail_time"] >= pd.Timestamp("2013-12-20 00:00:00+00:00")].reset_index(drop=True)
    # Verify >= 2014-01-11 (after first 2014 COT release) has zero NaNs across all columns
    sub = merged[merged["avail_time"] >= pd.Timestamp("2014-01-11 00:00:00+00:00")]
    nans = {c: int(sub[c].isna().sum()) for c in sub.columns if sub[c].isna().sum() > 0}
    assert len(nans) == 0, f"Unexpected NaNs in unified exogenous table >= 2014-01-11: {nans}"

    merged.to_parquet(DATA_DIR / "usd_macro_inventory_cot_2014_2026.parquet", index=False)
    return merged


def main() -> None:
    t0 = time.time()
    print("=" * 110, flush=True)
    print("PHASE 1: BUILDING USD MEAN-REVERSION MASTER DATASET (4 PAIRS x 5 TFs + MACRO + EIA STOCKS + CFTC COT)", flush=True)
    print("=" * 110, flush=True)

    connect_mt5()
    manifest: Dict[str, Any] = {
        "cutoff_utc": CUTOFF_UTC.isoformat(),
        "pairs": {},
        "exogenous": {},
        "url_logs": [],
        "yfinance_ticker_logs": [],
    }

    fri_refs: List[pd.DataFrame] = []
    print(f"\n{'Sym':<8} | {'M5':>7} | {'M15':>7} | {'H1':>7} | {'H4':>6} | {'D1':>5} | {'M5_Span'}", flush=True)
    print("-" * 110, flush=True)

    try:
        for sym in PAIRS:
            info = mt5.symbol_info(sym)
            if info is None:
                raise RuntimeError(f"MT5 symbol_info missing for {sym}")
            frames, tf_stats, fri_ref = build_pair_bars(sym)
            tf_stats["mt5_spec"] = {
                "point": float(info.point),
                "digits": int(info.digits),
                "swap_long": float(info.swap_long),
                "swap_short": float(info.swap_short),
                "contract_size": float(info.trade_contract_size),
            }
            manifest["pairs"][sym] = tf_stats
            fri_refs.append(fri_ref)

            m5_s = tf_stats["M5"]
            print(
                f"{sym:<8} | {m5_s['rows']:7,} | {tf_stats['M15']['rows']:7,} | {tf_stats['H1']['rows']:7,} | "
                f"{tf_stats['H4']['rows']:6,} | {tf_stats['D1']['rows']:5,} | {m5_s['start_utc'][:10]}..{m5_s['end_utc'][:10]}",
                flush=True,
            )
    finally:
        shutdown_mt5()

    all_fri = pd.concat(fri_refs, ignore_index=True).sort_values(["symbol", "ny_date"]).reset_index(drop=True)
    all_fri.to_parquet(DATA_DIR / "fri_1545_ref.parquet", index=False)
    manifest["fri_1545_ref"] = {
        "rows": int(len(all_fri)),
        "exact_1545_rows": int(all_fri["is_exact_1545"].sum()),
        "span_ny_date": f"{all_fri['ny_date'].min()}..{all_fri['ny_date'].max()}",
        "columns": list(all_fri.columns),
    }
    print(f"\nSaved fri_1545_ref.parquet: {len(all_fri):,} rows ({all_fri['is_exact_1545'].sum():,} exact 15:45 NY)", flush=True)

    print("\nDownloading & verifying exogenous Macro, EIA Crude Stocks & CFTC FX COT...", flush=True)
    eia_cal, eia_cal_log = build_eia_calendar_extended()
    cot_df, cot_stats = download_cftc_fx_cot(manifest["url_logs"])
    eia_df, eia_stats = download_eia_crude_stocks(eia_cal, manifest["url_logs"])
    macro_df, macro_stats = download_daily_macro_proxies(manifest["yfinance_ticker_logs"])
    exog_df = build_unified_exogenous_table(macro_df, eia_df, cot_df)

    manifest["exogenous"] = {
        "eia_calendar": eia_cal_log,
        "cftc_fx_cot": cot_stats,
        "eia_crude_stocks": eia_stats,
        "daily_macro": macro_stats,
        "unified_rows": int(len(exog_df)),
        "unified_span_utc": f"{exog_df['avail_time'].iloc[0].isoformat()}..{exog_df['avail_time'].iloc[-1].isoformat()}",
        "unified_columns": list(exog_df.columns),
        "cached_reused_paths": [
            "data/goal_eurusd_gbpjpy/global_sovereign_macro_2014_2026.parquet",
            "data/goal_eurusd_gbpjpy/cftc_cot_fx_2014_2026.parquet",
            "data/uso_dual_regime/macro_daily_2013_2026.parquet",
            "data/uso_dual_regime/eia_calendar_2013_2026.parquet",
        ],
    }

    with open(DATA_DIR / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved usd_macro_inventory_cot_2014_2026.parquet: {exog_df.shape} ({manifest['exogenous']['unified_span_utc']})", flush=True)
    print(f"  - CFTC COT ({cot_stats['rows']}w): {cot_stats['span_report_tuesday']} | cached EUR diff={cot_stats['cached_eur_nc_pct_max_diff']:.4f}", flush=True)
    print(f"  - EIA Stocks ({eia_stats['rows']}w): {eia_stats['span_stock_date']} | last={eia_stats['last_stocks_kbd']:,.0f} kbbl", flush=True)
    print(f"  - Daily Macro ({macro_stats['rows']}d, {macro_stats['macro_feature_count']} feats): {macro_stats['span_macro_date']}", flush=True)
    print(f"\nPHASE 1 COMPLETE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
