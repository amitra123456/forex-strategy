r"""
Phase 1: Build Split-Adjusted USO & Energy Cross-Asset Multi-TF Dataset,
Causal External Macro, CFTC Disaggregated WTI COT & EIA Release Calendar
=========================================================================
Produces cleanly split-adjusted, RTH-filtered, zero-lookahead parquets under
`data/uso_dual_regime/`:
  - USO, BNO, UGA, XOP, XLE, UCO, SCO across D1, H1, M15 (2013-2026)
  - USO, BNO, UGA, XOP M5 (2022-2026) and USO M1 (2025-2026)
  - Causal External Daily Macro (`macro_daily_2013_2026.parquet`, avail_time = next NY trading day 09:00 NY)
  - Official CFTC Disaggregated NYMEX WTI Crude COT (`cftc_wti_disagg_cot_2013_2026.parquet`, avail_time = Fri 15:30 NY)
  - Holiday-Adjusted EIA Weekly Petroleum Status Release Calendar (`eia_calendar_2013_2026.parquet`)
  - Exact Friday 15:45 NY USO M15/H1 close reference (`uso_fri_1545_ref.parquet`) for exact Friday auto-liquidation fills
  - Integrity manifest (`dataset_manifest.json`)
"""

import io
import json
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series, shutdown_mt5

DATA_DIR = PROJECT_ROOT / "data" / "uso_dual_regime"
DATA_DIR.mkdir(parents=True, exist_ok=True)
NY_TZ = ZoneInfo("America/New_York")
EU_TZ = ZoneInfo("Europe/Athens")
# Empirical MT5 broker server clock transition:
# Pre-2024-10-27 historical archive uses US DST (NY+7h); from 2024-10-27 onward server uses EU DST (EET/EEST).
EU_DST_SWITCH_TS = pd.Timestamp("2024-10-27 00:00:00")
CUTOFF_DATE = "2026-11-25"

ENERGY_ETFS = ["USO", "BNO", "UGA", "XOP", "XLE", "UCO", "SCO"]
M5_ETFS = ["USO", "BNO", "UGA", "XOP"]
MACRO_TICKERS = [
    "USO", "CL=F", "BZ=F", "RB=F", "HO=F",
    "^OVX", "^VIX", "DX-Y.NYB", "^TNX",
    "TIP", "IEF", "HYG", "HG=F", "GC=F",
]


def connect_mt5() -> None:
    for _ in range(10):
        if initialize_mt5():
            return
        time.sleep(0.5)
    raise RuntimeError("Failed to initialize MT5 after retries.")


def mt5_etf_server_ts_to_utc(ts_seconds: pd.Series) -> pd.Series:
    """
    Converts MT5 ETF bar server timestamps to True UTC (`datetime64[ns, UTC]`), accounting for
    the broker server's Oct 27, 2024 switch from US DST (NY+7h) to EU DST (Europe/Athens EET/EEST).
    """
    raw_dt = pd.to_datetime(ts_seconds, unit="s")
    is_eu = raw_dt >= EU_DST_SWITCH_TS
    out = pd.Series(pd.NaT, index=raw_dt.index, dtype="datetime64[ns, UTC]")
    if (~is_eu).any():
        us_utc = pd.to_datetime(mt5_server_ts_to_utc_series(ts_seconds.loc[~is_eu]), utc=True).astype("datetime64[ns, UTC]")
        out.loc[~is_eu] = us_utc.to_numpy()
    if is_eu.any():
        eu_loc = raw_dt.loc[is_eu].dt.tz_localize(EU_TZ, ambiguous="NaT", nonexistent="shift_forward")
        if eu_loc.isna().any():
            fallback_utc = pd.to_datetime(ts_seconds.loc[is_eu] - 7200, unit="s", utc=True)
            eu_utc = eu_loc.dt.tz_convert("UTC").fillna(fallback_utc).astype("datetime64[ns, UTC]")
        else:
            eu_utc = eu_loc.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        out.loc[is_eu] = eu_utc.to_numpy()
    return out


def fetch_mt5_rates(sym: str, tf: int, n_bars: int, is_daily: bool = False) -> pd.DataFrame:
    mt5.symbol_select(sym, True)
    rates = mt5.copy_rates_from_pos(sym, tf, 0, n_bars)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"Empty MT5 rates for {sym} tf={tf}")
    df = pd.DataFrame(rates)[["time", "open", "high", "low", "close", "tick_volume", "spread"]].copy()
    if is_daily:
        df["ny_date"] = pd.to_datetime(df["time"], unit="s").dt.strftime("%Y-%m-%d")
        df["time"] = pd.to_datetime(df["ny_date"]).dt.tz_localize(NY_TZ).dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        df = df[df["ny_date"] <= CUTOFF_DATE].drop_duplicates("ny_date", keep="last").sort_values("ny_date").reset_index(drop=True)
    else:
        df["time"] = mt5_etf_server_ts_to_utc(df["time"])
        df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
        ny_ts = df["time"].dt.tz_convert(NY_TZ)
        df["ny_date"] = ny_ts.dt.strftime("%Y-%m-%d")
        df = df[df["ny_date"] <= CUTOFF_DATE].reset_index(drop=True)
        # Recompute ny_ts after cutoff filtering to keep exact row alignment
        ny_ts = df["time"].dt.tz_convert(NY_TZ)
        # Filter strictly to US Mon-Fri regular hours (Sunday blackout enforced in both NY and UTC!)
        utc_wd = df["time"].dt.weekday
        ny_wd = ny_ts.dt.weekday
        ny_min = ny_ts.dt.hour * 60 + ny_ts.dt.minute
        if tf == mt5.TIMEFRAME_H1:
            # H1 RTH bars open at 09:00..15:00 NY (09:00 bar holds 09:30-10:00, 15:00 bar holds 15:00-16:00)
            rth_mask = (utc_wd < 5) & (ny_wd < 5) & (ny_ts.dt.hour >= 9) & (ny_ts.dt.hour <= 15)
        else:
            rth_mask = (utc_wd < 5) & (ny_wd < 5) & (ny_min >= 570) & (ny_min < 960)
        df = df[rth_mask].reset_index(drop=True)
        ny_ts = df["time"].dt.tz_convert(NY_TZ)
        df["ny_wd"] = ny_ts.dt.weekday.astype(np.int32)
        df["ny_hr"] = ny_ts.dt.hour.astype(np.int32)
        df["ny_min"] = ny_ts.dt.minute.astype(np.int32)
        # Flag mandatory Friday 15:45 NY auto-liquidation (plus final bar of early-close Fridays like Black Friday)
        is_last_bar_of_day = df["ny_date"] != df["ny_date"].shift(-1)
        if tf == mt5.TIMEFRAME_H1:
            df["is_fri_liq"] = (df["ny_wd"] == 4) & ((df["ny_hr"] >= 15) | is_last_bar_of_day)
        else:
            df["is_fri_liq"] = (df["ny_wd"] == 4) & (
                (df["ny_hr"] > 15) | ((df["ny_hr"] == 15) & (df["ny_min"] >= 45)) | is_last_bar_of_day
            )

    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(np.float64)
    df["tick_volume"] = df["tick_volume"].astype(np.float64)
    df["spread"] = df["spread"].astype(np.int64)
    return df


def sanitize_spreads(df: pd.DataFrame, point: float) -> tuple[pd.DataFrame, int]:
    sp_bps_raw = (df["spread"].to_numpy(dtype=np.float64) * point / np.maximum(df["close"].to_numpy(dtype=np.float64), 1e-9)) * 10000.0
    n_bad = int((sp_bps_raw > 25.0).sum())
    df["sp_bps_clean"] = np.where(sp_bps_raw > 25.0, 0.0, sp_bps_raw)
    return df, n_bad


def download_cftc_wti_disagg_cot() -> pd.DataFrame:
    """Downloads 2012-2026 official CFTC Disaggregated Futures-Only COT for NYMEX WTI Physical (code 067651),
    warms up 52w rolling stats using 2012, and saves strictly 2013-2026 with avail_time = Friday 15:30 NY UTC."""
    frames = []
    for yr in range(2012, 2027):
        urls = [f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{yr}.zip"]
        if yr == 2026:
            urls.append("https://www.cftc.gov/dea/newcot/f_disagg.txt")
        got = False
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                raw = urllib.request.urlopen(req, timeout=25).read()
                if url.endswith(".zip"):
                    zf = zipfile.ZipFile(io.BytesIO(raw))
                    nm = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))][0]
                    df = pd.read_csv(zf.open(nm), low_memory=False)
                else:
                    df = pd.read_csv(io.BytesIO(raw), low_memory=False)
                # Filter WTI NYMEX Physical (code 067651 or Market name)
                if "CFTC_Contract_Market_Code" in df.columns:
                    code_s = df["CFTC_Contract_Market_Code"].astype(str).str.strip().str.zfill(6)
                    sub = df[code_s == "067651"].copy()
                else:
                    sub = pd.DataFrame()
                if sub.empty:
                    mcol = [c for c in df.columns if "Market" in c and "Exchange" in c][0]
                    sub = df[df[mcol].astype(str).str.upper().str.contains("WTI-PHYSICAL - NEW YORK MERCANTILE|CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE")].copy()
                if not sub.empty:
                    dcol = [c for c in sub.columns if "Report_Date" in c][0]
                    sw_s_col = [c for c in sub.columns if "Swap" in c and "Short" in c and c.endswith("_All")][0]
                    out = pd.DataFrame({
                        "report_tuesday": pd.to_datetime(sub[dcol]),
                        "oi": pd.to_numeric(sub["Open_Interest_All"], errors="coerce"),
                        "pm_l": pd.to_numeric(sub["Prod_Merc_Positions_Long_All"], errors="coerce"),
                        "pm_s": pd.to_numeric(sub["Prod_Merc_Positions_Short_All"], errors="coerce"),
                        "sw_l": pd.to_numeric(sub["Swap_Positions_Long_All"], errors="coerce"),
                        "sw_s": pd.to_numeric(sub[sw_s_col], errors="coerce"),
                        "mm_l": pd.to_numeric(sub["M_Money_Positions_Long_All"], errors="coerce"),
                        "mm_s": pd.to_numeric(sub["M_Money_Positions_Short_All"], errors="coerce"),
                    }).dropna()
                    frames.append(out)
                    got = True
                    break
            except Exception:
                continue
        if not got:
            print(f"  [COT WARN] Could not fetch CFTC Disaggregated COT for {yr}", flush=True)

    cdf = pd.concat(frames, ignore_index=True).sort_values("report_tuesday").drop_duplicates("report_tuesday", keep="last").reset_index(drop=True)
    oi = np.maximum(cdf["oi"].to_numpy(dtype=np.float64), 1.0)
    cdf["cot_mm_net_pct"] = (cdf["mm_l"] - cdf["mm_s"]) / oi * 100.0
    cdf["cot_pm_net_pct"] = (cdf["pm_l"] - cdf["pm_s"]) / oi * 100.0
    cdf["cot_swap_net_pct"] = (cdf["sw_l"] - cdf["sw_s"]) / oi * 100.0
    for col in ["cot_mm_net_pct", "cot_pm_net_pct", "cot_swap_net_pct"]:
        mu = cdf[col].rolling(52, min_periods=20).mean()
        sd = cdf[col].rolling(52, min_periods=20).std()
        cdf[f"{col.replace('_net_pct', '')}_z52"] = ((cdf[col] - mu) / (sd + 1e-9)).clip(-4.0, 4.0)
        cdf[f"{col.replace('_net_pct', '')}_chg4w"] = cdf[col].diff(4)

    # Strictly released Friday 15:30 America/New_York of the report week (even when Tuesday holiday moved snapshot to Monday!)
    days_to_fri = (4 - cdf["report_tuesday"].dt.weekday) % 7
    fri_naive = cdf["report_tuesday"] + pd.to_timedelta(days_to_fri, unit="D") + pd.Timedelta(hours=15, minutes=30)
    cdf["avail_time"] = fri_naive.dt.tz_localize(NY_TZ).dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    # Keep strictly 2013-2026 after 2012 rolling warmup
    cdf = cdf[
        (cdf["report_tuesday"] >= pd.Timestamp("2013-01-01"))
        & (cdf["avail_time"] <= pd.Timestamp(f"{CUTOFF_DATE} 23:59:59", tz="UTC"))
    ].reset_index(drop=True)
    # Integrity assertions: every COT row available strictly on Friday 15:30 NY after report_tuesday
    ny_av = cdf["avail_time"].dt.tz_convert(NY_TZ)
    assert (ny_av.dt.weekday == 4).all(), "COT avail_time must be Friday!"
    assert (ny_av.dt.strftime("%H:%M") == "15:30").all(), "COT avail_time must be 15:30 NY!"
    assert (ny_av.dt.tz_localize(None) > cdf["report_tuesday"]).all(), "COT avail_time must follow report_tuesday!"
    assert not cdf.isna().any().any(), f"Unexpected NaNs in COT 2013-2026: {cdf.isna().sum().to_dict()}"
    cdf.to_parquet(DATA_DIR / "cftc_wti_disagg_cot_2013_2026.parquet")
    return cdf


def build_causal_macro_daily(trading_dates: list[str]) -> pd.DataFrame:
    """Downloads 14 external daily series and aligns avail_time strictly to next NY trading day 09:00 NY."""
    raw = yf.download(MACRO_TICKERS, start="2012-06-01", end="2026-11-27", auto_adjust=False, progress=False)["Close"]
    raw.index = pd.to_datetime(raw.index).tz_localize(None).strftime("%Y-%m-%d")
    raw = raw.sort_index().ffill()
    raw = raw[raw.index <= CUTOFF_DATE].copy()

    # Map each market close date D -> next NY trading date 09:00 NY
    all_days = sorted(set(trading_dates) | set(raw.index))
    next_td = {}
    for i, d in enumerate(all_days):
        if i + 1 < len(all_days):
            next_td[d] = all_days[i + 1]
        else:
            next_td[d] = (pd.Timestamp(d) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")

    df = pd.DataFrame({"macro_date": raw.index}, index=raw.index)
    ren = {
        "USO": "yf_uso", "CL=F": "cl_close", "BZ=F": "bz_close", "RB=F": "rb_close",
        "HO=F": "ho_close", "^OVX": "ovx", "^VIX": "vix", "DX-Y.NYB": "dxy",
        "^TNX": "tnx", "TIP": "tip", "IEF": "ief", "HYG": "hyg", "HG=F": "copper", "GC=F": "gold",
    }
    # Strictly forward-fill ONLY (never bfill!) to preserve zero lookahead
    for k, v in ren.items():
        df[v] = pd.to_numeric(raw[k], errors="coerce").ffill()

    # Safe cleanup of negative CL=F close on 2020-04-20 (-37.63 -> floor at 1.0 for log safety while keeping raw)
    df["cl_raw"] = df["cl_close"].astype(np.float64)
    df["cl_pos"] = np.maximum(df["cl_close"].astype(np.float64), 1.0)
    df["brent_wti_spread"] = df["bz_close"] - df["cl_raw"]
    df["crack_321"] = (2.0 * 42.0 * df["rb_close"] + 1.0 * 42.0 * df["ho_close"] - 3.0 * df["cl_raw"]) / 3.0
    df["log_uso_cl_ratio"] = np.log(np.maximum(df["yf_uso"], 0.01) / df["cl_pos"])

    # Daily derived differentials & z-scores (strictly measured up to macro_date, only available next day 09:00 NY!)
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

    # Daily 1d returns for rolling daily OLS/Ridge partial derivatives (BZ, RB, HO, OVX, DXY, Credit -> USO)
    df["d_r1_uso"] = np.log(np.maximum(df["yf_uso"], 0.01) / np.maximum(df["yf_uso"].shift(1), 0.01))
    df["d_r1_bz"] = np.log(np.maximum(df["bz_close"], 0.01) / np.maximum(df["bz_close"].shift(1), 0.01))
    df["d_r1_rb"] = np.log(np.maximum(df["rb_close"], 0.01) / np.maximum(df["rb_close"].shift(1), 0.01))
    df["d_r1_ho"] = np.log(np.maximum(df["ho_close"], 0.01) / np.maximum(df["ho_close"].shift(1), 0.01))
    df["d_chg_ovx"] = df["ovx"].diff(1) / 100.0
    df["d_r1_dxy"] = np.log(np.maximum(df["dxy"], 0.01) / np.maximum(df["dxy"].shift(1), 0.01))
    df["d_r1_cr"] = np.log(np.maximum(df["hyg"] / df["ief"], 1e-4) / np.maximum((df["hyg"] / df["ief"]).shift(1), 1e-4))
    df["d_r1_crack"] = (df["d_r1_rb"] * 0.67 + df["d_r1_ho"] * 0.33) - df["d_r1_bz"]

    # Causal 60-day rolling multivariate Ridge Jacobian of daily USO vs macro drivers!
    # At close of day t (released strictly at avail_time = next NY trading day 09:00 NY):
    # - betas[t] is fit strictly on [t-win+1 .. t]
    # - resid[t] is scored strictly out-of-sample using betas[t-1] (fit on [t-win .. t-1])
    x_cols = ["d_r1_bz", "d_r1_crack", "d_chg_ovx", "d_r1_dxy", "d_r1_cr"]
    X = df[x_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y = df["d_r1_uso"].fillna(0.0).to_numpy(dtype=np.float64)
    n_d = len(df)
    betas = np.full((n_d, len(x_cols)), np.nan)
    resid = np.full(n_d, np.nan)
    win = 60
    reg = 1e-4 * np.eye(len(x_cols))
    for t in range(win, n_d):
        Xw_t = X[t - win + 1 : t + 1]
        yw_t = y[t - win + 1 : t + 1]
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

    avail_strs = [next_td[d] + " 09:00:00" for d in df["macro_date"]]
    df["avail_time"] = pd.to_datetime(avail_strs).tz_localize(NY_TZ).tz_convert("UTC").astype("datetime64[ns, UTC]")
    df = df.reset_index(drop=True)
    # Zero-lookahead integrity assertions
    ny_av = df["avail_time"].dt.tz_convert(NY_TZ)
    assert (df["macro_date"] < ny_av.dt.strftime("%Y-%m-%d")).all(), "Macro avail_time must be strictly next trading day!"
    assert (ny_av.dt.strftime("%H:%M") == "09:00").all(), "Macro avail_time must be 09:00 NY!"
    sub13 = df[df["macro_date"] >= "2013-01-01"]
    assert not sub13.isna().any().any(), f"Macro NaNs >= 2013: {sub13.isna().sum()[lambda s: s > 0].to_dict()}"
    df.to_parquet(DATA_DIR / "macro_daily_2013_2026.parquet")
    return df


def build_eia_calendar(nyse_trading_dates: list[str]) -> pd.DataFrame:
    """Builds 2013-2026 weekly EIA release dates (Wed 10:30 NY, shifted to Thu 11:00 NY if Mon-Wed had a US federal or NYSE holiday)."""
    td_set = set(nyse_trading_dates)
    us_fed_hols = set(USFederalHolidayCalendar().holidays(start="2013-01-01", end=CUTOFF_DATE).strftime("%Y-%m-%d"))
    all_days = pd.date_range("2013-01-01", CUTOFF_DATE, freq="B")
    # Group business days by ISO week
    by_wk = {}
    for d in all_days:
        iso = d.isocalendar()
        by_wk.setdefault((iso.year, iso.week), []).append(d)

    rows = []
    for (yr, wk), days in sorted(by_wk.items()):
        # EIA is a US federal agency: shifts to Thu 11:00 NY if Mon, Tue, or Wed has a US federal holiday or NYSE closure
        mon_to_wed = [d for d in days if d.weekday() <= 2]
        wed = [d for d in days if d.weekday() == 2]
        thu = [d for d in days if d.weekday() == 3]
        fri = [d for d in days if d.weekday() == 4]
        mon_wed_holiday = any(
            (d.strftime("%Y-%m-%d") not in td_set) or (d.strftime("%Y-%m-%d") in us_fed_hols)
            for d in mon_to_wed
        )
        if not mon_wed_holiday and wed and wed[0].strftime("%Y-%m-%d") in td_set:
            rel_d = wed[0]
            rel_hr, rel_min = 10, 30
            shifted = False
        elif thu and thu[0].strftime("%Y-%m-%d") in td_set:
            rel_d = thu[0]
            rel_hr, rel_min = 11, 0
            shifted = True
        elif fri and fri[0].strftime("%Y-%m-%d") in td_set:
            rel_d = fri[0]
            rel_hr, rel_min = 11, 0
            shifted = True
        else:
            continue
        rel_dt_ny = pd.Timestamp(rel_d.strftime("%Y-%m-%d") + f" {rel_hr:02d}:{rel_min:02d}:00", tz=NY_TZ)
        rows.append({
            "ny_date": rel_d.strftime("%Y-%m-%d"),
            "release_ny": rel_dt_ny.strftime("%Y-%m-%d %H:%M"),
            "release_utc": rel_dt_ny.tz_convert("UTC"),
            "is_holiday_shifted": shifted,
        })
    edf = pd.DataFrame(rows)
    edf["release_utc"] = pd.to_datetime(edf["release_utc"], utc=True).astype("datetime64[ns, UTC]")
    edf.to_parquet(DATA_DIR / "eia_calendar_2013_2026.parquet")
    return edf


def main():
    t0 = time.time()
    connect_mt5()
    print("=" * 120, flush=True)
    print("PHASE 1: BUILDING USO DUAL-REGIME MASTER DATASET (SPLIT-ADJUSTED MT5 + MACRO + WTI COT + EIA)", flush=True)
    print("=" * 120, flush=True)

    manifest = {"cutoff_date": CUTOFF_DATE, "symbols": {}}

    print(
        f"\n{'Sym':<5} | {'D1':>5} | {'H1':>6} | {'M15':>6} | {'M5':>6} | {'M1':>6} | "
        f"{'SplitsAdj':<16} | {'YF_Med%':>7} | {'YF_95%':>7} | {'BadSpr':>6} | {'D1_Span'}",
        flush=True,
    )
    print("-" * 120, flush=True)

    uso_d1_dates = None
    uso_nyse_dates = None
    for sym in ENERGY_ETFS:
        info = mt5.symbol_info(sym)
        if info is None or int(info.trade_mode) != 4:
            raise RuntimeError(f"{sym} missing or trade_mode != 4")
        pt = float(info.point)

        df_d1 = fetch_mt5_rates(sym, mt5.TIMEFRAME_D1, 5000, is_daily=True)
        df_h1 = fetch_mt5_rates(sym, mt5.TIMEFRAME_H1, 90000, is_daily=False)
        df_m15 = fetch_mt5_rates(sym, mt5.TIMEFRAME_M15, 90000, is_daily=False)
        df_m5 = fetch_mt5_rates(sym, mt5.TIMEFRAME_M5, 90000, is_daily=False) if sym in M5_ETFS else None
        df_m1 = fetch_mt5_rates(sym, mt5.TIMEFRAME_M1, 90000, is_daily=False) if sym == "USO" else None

        hy = yf.Ticker(sym).history(start="2006-01-01", end="2026-11-27", auto_adjust=False, actions=True)
        hy["ny_date"] = pd.to_datetime(hy.index).tz_localize(None).strftime("%Y-%m-%d")
        hy = hy[hy["ny_date"] <= CUTOFF_DATE].drop_duplicates("ny_date", keep="last").set_index("ny_date")

        splits = hy[hy["Stock Splits"] != 0]["Stock Splits"].sort_index(ascending=False)
        applied_splits = []
        cum_factor = pd.Series(1.0, index=df_d1.index, dtype=np.float64)

        for split_dt, sp_factor in splits.items():
            sp_factor = float(sp_factor)
            if abs(sp_factor - 1.0) <= 1e-4:
                continue
            ref_ser = df_m15.groupby("ny_date")["close"].last()
            for dt_k, val_k in df_d1.set_index("ny_date")["close"].items():
                ref_ser.loc[dt_k] = val_k
            ref_ser = ref_ser.sort_index()
            joined = pd.concat([ref_ser.rename("mt5"), hy["Close"].rename("yf")], axis=1).dropna()
            pre = joined[joined.index < split_dt].tail(15)
            post = joined[joined.index >= split_dt].head(15)
            if len(pre) < 3 or len(post) < 3:
                continue
            r_pre = float((pre["mt5"] / pre["yf"]).median())
            r_post = float((post["mt5"] / post["yf"]).median())
            step_ratio = r_pre / max(r_post, 1e-9)
            if 0.85 * sp_factor <= step_ratio <= 1.15 * sp_factor:
                d1_mask = df_d1["ny_date"] < split_dt
                cum_factor.loc[d1_mask] *= sp_factor
                for frame in [f for f in (df_d1, df_h1, df_m15, df_m5, df_m1) if f is not None]:
                    mask = frame["ny_date"] < split_dt
                    if mask.any():
                        for col in ["open", "high", "low", "close"]:
                            frame.loc[mask, col] = frame.loc[mask, col] / sp_factor
                        frame.loc[mask, "tick_volume"] = frame.loc[mask, "tick_volume"] * sp_factor
                applied_splits.append(f"{split_dt}:/{sp_factor:.3g}")

        # Verify split adjustment against Yahoo Finance Close over 2013-01-01..CUTOFF_DATE
        d1_sub = df_d1.assign(cum_factor=cum_factor)
        d1_cmp = d1_sub[d1_sub["ny_date"] >= "2013-01-01"].set_index("ny_date")[["close", "cum_factor"]].join(hy[["Close"]], how="inner")
        signed_pct = ((d1_cmp["close"] - d1_cmp["Close"]) / d1_cmp["Close"]) * 100.0
        pct_diff = signed_pct.abs()
        med_d = float(pct_diff.median())
        med_signed = float(signed_pct.median())
        p95_d = float(pct_diff.quantile(0.95))
        # Raw unsplit tick diff in cents (MT5 bid vs NYSE official close; $0.01 on a $19.60 SCO print = 0.051%)
        med_raw_cents = float(((d1_cmp["close"] - d1_cmp["Close"]).abs() * d1_cmp["cum_factor"] * 100.0).median())
        if sym in {"UCO", "SCO"}:
            if med_d >= 0.075 or abs(med_signed) >= 0.01 or med_raw_cents > 1.5 or p95_d >= 0.25:
                raise AssertionError(
                    f"{sym} failed leveraged split reconciliation: med={med_d:.4f}%, signed={med_signed:+.4f}%, "
                    f"raw_cents={med_raw_cents:.2f}, p95={p95_d:.4f}%"
                )
        else:
            if med_d >= 0.05 or p95_d >= 0.25:
                raise AssertionError(f"{sym} failed split reconciliation: med={med_d:.4f}%, p95={p95_d:.4f}%")

        # Cross-timeframe split reconciliation: verify H1 & M15 daily closes match split-adjusted D1
        d1_13 = df_d1[df_d1["ny_date"] >= "2013-01-01"].set_index("ny_date")["close"]
        for tf_nm, f_tf in [("H1", df_h1), ("M15", df_m15)]:
            tf_c = f_tf[f_tf["ny_date"] >= "2013-01-01"].groupby("ny_date")["close"].last()
            j_tf = pd.concat([d1_13.rename("d1"), tf_c.rename("tf")], axis=1).dropna()
            tf_diff = ((j_tf["tf"] - j_tf["d1"]).abs() / j_tf["d1"]) * 100.0
            assert float(tf_diff.median()) < 0.01 and float(tf_diff.quantile(0.95)) < 0.05, (
                f"{sym} {tf_nm} vs D1 mismatch: med={tf_diff.median():.4f}%, p95={tf_diff.quantile(0.95):.4f}%"
            )

        # RTH and Sunday blackout integrity checks
        assert set(df_h1["ny_hr"].unique().tolist()) == {9, 10, 11, 12, 13, 14, 15}, f"{sym} H1 hours mismatch: {sorted(df_h1['ny_hr'].unique())}"
        for tf_nm, f_tf in [("H1", df_h1), ("M15", df_m15), ("M5", df_m5), ("M1", df_m1)]:
            if f_tf is None:
                continue
            assert (f_tf["ny_wd"] < 5).all() and (f_tf["time"].dt.weekday < 5).all(), f"{sym} {tf_nm} contains weekend bars!"
            if tf_nm != "H1":
                mins = f_tf["ny_hr"] * 60 + f_tf["ny_min"]
                assert int(mins.min()) >= 570 and int(mins.max()) < 960, f"{sym} {tf_nm} outside 09:30..15:59 NY!"

        # Sanitize spread stubs and save
        df_m15, bad_sp = sanitize_spreads(df_m15, pt)
        df_h1, bad_sp_h1 = sanitize_spreads(df_h1, pt)
        assert float(df_m15["sp_bps_clean"].max()) <= 25.0 and float(df_h1["sp_bps_clean"].max()) <= 25.0
        df_d1.to_parquet(DATA_DIR / f"{sym}_D1.parquet")
        df_h1.to_parquet(DATA_DIR / f"{sym}_H1.parquet")
        df_m15.to_parquet(DATA_DIR / f"{sym}_M15.parquet")
        if df_m5 is not None:
            df_m5, _ = sanitize_spreads(df_m5, pt)
            assert float(df_m5["sp_bps_clean"].max()) <= 25.0
            df_m5.to_parquet(DATA_DIR / f"{sym}_M5.parquet")
        if df_m1 is not None:
            df_m1, _ = sanitize_spreads(df_m1, pt)
            assert float(df_m1["sp_bps_clean"].max()) <= 25.0
            df_m1.to_parquet(DATA_DIR / f"{sym}_M1.parquet")

        if sym == "USO":
            uso_d1_dates = sorted(df_d1["ny_date"].tolist())
            uso_nyse_dates = sorted(hy.index.tolist())
            # Assert no remaining 2020-04-29 split jump on D1, H1, and M15
            s_chk = df_d1[(df_d1["ny_date"] >= "2020-04-27") & (df_d1["ny_date"] <= "2020-04-30")].reset_index(drop=True)
            c28 = float(s_chk.loc[s_chk["ny_date"] == "2020-04-28", "close"].iloc[0])
            c29 = float(s_chk.loc[s_chk["ny_date"] == "2020-04-29", "close"].iloc[0])
            jump_ret = abs(c29 / c28 - 1.0)
            assert jump_ret < 0.25, f"USO 2020-04-28->29 jump too big: {jump_ret:.2%}"
            print(f"  [USO SPLIT CHECK] 2020-04-28 close={c28:.2f} -> 2020-04-29 close={c29:.2f} ({(c29/c28-1)*100:+.2f}%)", flush=True)

            # Build exact Friday 15:45 NY close reference for H1/D1 simulations
            # Uses exact 15:45 NY bar when present, else falls back to last M15 bar of early-close Fridays (e.g. Black Friday)
            fri_all = df_m15[df_m15["ny_wd"] == 4].copy()
            fri_1545 = fri_all[(fri_all["ny_hr"] == 15) & (fri_all["ny_min"] == 45)].set_index("ny_date")[["open", "close"]]
            fri_last = fri_all.groupby("ny_date")[["open", "close"]].last()
            fri_bars = fri_1545.combine_first(fri_last).reset_index().sort_values("ny_date").reset_index(drop=True)
            fri_bars.rename(columns={"open": "fri_1545_open", "close": "fri_1545_close"}, inplace=True)
            assert len(fri_bars) == fri_all["ny_date"].nunique(), "Missing Friday(s) in uso_fri_1545_ref!"
            fri_bars.to_parquet(DATA_DIR / "uso_fri_1545_ref.parquet")

        sp_lbl = ",".join(applied_splits) if applied_splits else "None"
        print(
            f"{sym:<5} | {len(df_d1):5d} | {len(df_h1):6,} | {len(df_m15):6,} | "
            f"{(len(df_m5) if df_m5 is not None else 0):6,} | {(len(df_m1) if df_m1 is not None else 0):6,} | "
            f"{sp_lbl:<16} | {med_d:6.4f}% | {p95_d:6.4f}% | {bad_sp:6d} | {df_d1['ny_date'].iloc[0]}..{df_d1['ny_date'].iloc[-1]}",
            flush=True,
        )
        manifest["symbols"][sym] = {
            "d1": len(df_d1), "h1": len(df_h1), "m15": len(df_m15),
            "m5": len(df_m5) if df_m5 is not None else 0, "m1": len(df_m1) if df_m1 is not None else 0,
            "d1_span": f"{df_d1['ny_date'].iloc[0]}..{df_d1['ny_date'].iloc[-1]}",
            "h1_span": f"{df_h1['ny_date'].iloc[0]}..{df_h1['ny_date'].iloc[-1]}",
            "m15_span": f"{df_m15['ny_date'].iloc[0]}..{df_m15['ny_date'].iloc[-1]}",
            "splits": applied_splits, "yf_med_pct": med_d, "yf_signed_med_pct": med_signed,
            "yf_p95_pct": p95_d, "yf_med_raw_cents": med_raw_cents, "bad_spreads_m15": bad_sp,
            "swap_long": float(info.swap_long), "swap_short": float(info.swap_short),
            "contract_size": float(info.trade_contract_size), "point": pt,
        }

    macro_df = build_causal_macro_daily(sorted(set(uso_d1_dates) | set(uso_nyse_dates)))
    cot_df = download_cftc_wti_disagg_cot()
    eia_df = build_eia_calendar(uso_nyse_dates)
    print(f"\nSaved macro_daily_2013_2026.parquet: {len(macro_df):,} rows ({macro_df['macro_date'].iloc[0]}..{macro_df['macro_date'].iloc[-1]})", flush=True)
    print(f"Saved cftc_wti_disagg_cot_2013_2026.parquet: {len(cot_df):,} rows ({cot_df['report_tuesday'].iloc[0].strftime('%Y-%m-%d')}..{cot_df['report_tuesday'].iloc[-1].strftime('%Y-%m-%d')})", flush=True)
    print(f"Saved eia_calendar_2013_2026.parquet: {len(eia_df):,} weeks ({int(eia_df['is_holiday_shifted'].sum())} holiday-shifted to Thu)", flush=True)

    manifest["macro_rows"] = len(macro_df)
    manifest["cot_rows"] = len(cot_df)
    manifest["eia_weeks"] = len(eia_df)
    manifest["eia_shifted_weeks"] = int(eia_df["is_holiday_shifted"].sum())
    manifest["fri_1545_ref_rows"] = len(pd.read_parquet(DATA_DIR / "uso_fri_1545_ref.parquet"))
    with open(DATA_DIR / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    shutdown_mt5()
    print(f"\nPHASE 1 COMPLETE in {time.time() - t0:.1f}s. ALL RECONCILIATION CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
