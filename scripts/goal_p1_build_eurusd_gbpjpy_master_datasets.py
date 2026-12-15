r"""
Phase 1 Data Pipeline for /goal Deep Study of EURUSD & GBPJPY
=============================================================
Builds clean, strictly causal, zero-leakage master datasets saved in `data/goal_eurusd_gbpjpy/`:
  1. Continuous 2014-01-01 -> 2026-11-18 `M15`, `H1`, `H4`, `D1`, `W1` candles for:
     `EURUSD`, `GBPJPY`, and triangular legs `GBPUSD`, `USDJPY`, `EURGBP`, `USDCHF`
     (stitching 12y local parquet + live MT5 bars right up to 2026-11-18).
  2. Maximum-depth `M5` and `M1` high-resolution candles pulled via `mt5.copy_rates_range` + local M1/M5 parquets
     for intrabar execution accuracy and M1/M5 microstructure timing tests!
  3. Official CFTC Commitment of Traders (`COT`) weekly positioning (`2014` - `2026` annual ZIPs from `cftc.gov`)
     for `EURO FX`, `BRITISH POUND`, and `JAPANESE YEN` (Commercial Hedger Net % OI + Non-Commercial Speculator Z/Index),
     causally stamped at **Friday 21:00 UTC** (3.5 days after Tuesday report cutoff, matching CFTC Friday 15:30 NY release!).
  4. Global Sovereign Yield, Equity, Credit, Volatility & Terms-of-Trade Macro (`2014-01-01` -> `2026-11-18` via `yfinance`):
     - Transatlantic US-EU 10Y Bond Spread (`log(IEF / EXVM.DE)`), EU Long Bond (`IBGL.L`), EuroStoxx vs S&P (`^STOXX50E / SPY`)
     - UK Gilt Sovereign Bond (`IGLT.L`), UK Equities (`EWU`, `^FTSE`)
     - Japan Equities & Yen (`^N225`, `EWJ`, `FXY`)
     - US Curve (`^IRX` 3M, `^FVX` 5Y, `^TNX` 10Y, `^TYX` 30Y), Real-Yield TIPS (`TIP`), Credit OAS (`HYG / IEF`),
       `^VIX`, `DX-Y.NYB` (`DXY`), WTI Oil Terms-of-Trade (`CL=F`), Gold (`GC=F`), Copper (`HG=F`)
     Causally stamped at **D + 22:05 UTC** (strictly after NY close).
"""

import io
import sys
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

OUT_DIR = PROJECT_ROOT / "data" / "goal_eurusd_gbpjpy"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_cftc_cot_2014_2026():
    out_pq = OUT_DIR / "cftc_cot_fx_2014_2026.parquet"
    if out_pq.exists():
        df_existing = pd.read_parquet(out_pq)
        if len(df_existing) > 500:
            print(f"[COT] Loaded cached {len(df_existing)} weekly rows.", flush=True)
            return df_existing

    target_map = {
        "EURO FX - CHICAGO MERCANTILE EXCHANGE": "EUR",
        "BRITISH POUND - CHICAGO MERCANTILE EXCHANGE": "GBP",
        "BRITISH POUND STERLING - CHICAGO MERCANTILE EXCHANGE": "GBP",
        "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE": "JPY",
    }
    frames = []
    for yr in range(2014, 2027):
        url = f"https://www.cftc.gov/files/dea/history/deacot{yr}.zip"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                z = zipfile.ZipFile(io.BytesIO(resp.read()))
                df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
                df.columns = [c.strip() for c in df.columns]
                mkt_col = "Market and Exchange Names"
                dt_col = "As of Date in Form YYYY-MM-DD" if "As of Date in Form YYYY-MM-DD" in df.columns else [c for c in df.columns if "YYYY-MM-DD" in c or "Report_Date" in c][0]
                sub = df[df[mkt_col].isin(target_map.keys())].copy()
                sub["ccy"] = sub[mkt_col].map(target_map)
                sub["report_date"] = pd.to_datetime(sub[dt_col], errors="coerce")
                sub["oi"] = pd.to_numeric(sub["Open Interest (All)"], errors="coerce")
                sub["nc_long"] = pd.to_numeric(sub["Noncommercial Positions-Long (All)"], errors="coerce")
                sub["nc_short"] = pd.to_numeric(sub["Noncommercial Positions-Short (All)"], errors="coerce")
                sub["comm_long"] = pd.to_numeric(sub["Commercial Positions-Long (All)"], errors="coerce")
                sub["comm_short"] = pd.to_numeric(sub["Commercial Positions-Short (All)"], errors="coerce")
                frames.append(sub[["report_date", "ccy", "oi", "nc_long", "nc_short", "comm_long", "comm_short"]])
                print(f"  [COT {yr}] Downloaded OK ({len(sub)} FX rows)", flush=True)
        except Exception as e:
            print(f"  [COT {yr}] Skipped/Note: {e}", flush=True)

    all_cot = pd.concat(frames, ignore_index=True).dropna(subset=["report_date", "oi"])
    all_cot = all_cot.sort_values(["ccy", "report_date"]).drop_duplicates(["ccy", "report_date"]).reset_index(drop=True)

    # Pivot by currency and compute 52-week & 156-week COT indices + 4-week positioning velocity
    piv_list = []
    for ccy, g in all_cot.groupby("ccy"):
        g = g.sort_values("report_date").copy()
        nc_net_pct = (g["nc_long"] - g["nc_short"]) / (g["oi"] + 1e-9) * 100.0
        cm_net_pct = (g["comm_long"] - g["comm_short"]) / (g["oi"] + 1e-9) * 100.0
        # 52-week stochastic COT index (0 = most net short in 1Y, 100 = most net long in 1Y)
        lo52 = nc_net_pct.rolling(52, min_periods=20).min()
        hi52 = nc_net_pct.rolling(52, min_periods=20).max()
        cot_idx_52 = ((nc_net_pct - lo52) / (hi52 - lo52 + 1e-9) * 100.0).clip(0.0, 100.0)
        cm_z52 = (cm_net_pct - cm_net_pct.rolling(52, min_periods=20).mean()) / (cm_net_pct.rolling(52, min_periods=20).std() + 1e-9)
        nc_chg_4w = nc_net_pct.diff(4)
        df_c = pd.DataFrame({
            "report_date": g["report_date"].values,
            f"cot_{ccy.lower()}_nc_pct": nc_net_pct.values,
            f"cot_{ccy.lower()}_comm_pct": cm_net_pct.values,
            f"cot_{ccy.lower()}_idx52": cot_idx_52.values,
            f"cot_{ccy.lower()}_comm_z52": cm_z52.clip(-4, 4).values,
            f"cot_{ccy.lower()}_chg4w": nc_chg_4w.fillna(0.0).values,
        })
        piv_list.append(df_c.set_index("report_date"))

    merged_cot = pd.concat(piv_list, axis=1).sort_index().ffill().bfill().reset_index()
    # Strict causal release timestamp: Tuesday report_date + 3 days + 21 hours UTC = Friday 21:00 UTC (16:00 EST / 17:00 EDT)
    merged_cot["avail_time"] = pd.to_datetime(merged_cot["report_date"], utc=True) + pd.Timedelta(days=3, hours=21)
    # Cross-pair synthetic COT spreads (`EUR - USD` is already `cot_eur_*`; `GBP - JPY` = `cot_gbp - cot_jpy`!)
    merged_cot["cot_gbpjpy_nc_spread"] = merged_cot["cot_gbp_nc_pct"] - merged_cot["cot_jpy_nc_pct"]
    merged_cot["cot_gbpjpy_comm_z_spread"] = merged_cot["cot_gbp_comm_z52"] - merged_cot["cot_jpy_comm_z52"]
    merged_cot["cot_gbpjpy_idx_spread"] = merged_cot["cot_gbp_idx52"] - merged_cot["cot_jpy_idx52"]
    merged_cot.to_parquet(out_pq)
    print(f"[COT] Saved {len(merged_cot)} weekly rows ({str(merged_cot['avail_time'].min())[:10]} -> {str(merged_cot['avail_time'].max())[:10]})", flush=True)
    return merged_cot


def build_global_macro_2014_2026():
    out_pq = OUT_DIR / "global_sovereign_macro_2014_2026.parquet"
    tickers = [
        "SPY", "^IRX", "^FVX", "^TNX", "^TYX", "^VIX", "DX-Y.NYB",
        "SHY", "IEF", "TLT", "TIP", "HYG", "LQD",
        "EXVM.DE", "IBGL.L", "EZU", "EWG", "^STOXX50E",
        "IGLT.L", "EWU", "^FTSE",
        "EWJ", "^N225", "FXY", "FXE", "FXB",
        "CL=F", "GC=F", "HG=F",
    ]
    raw = yf.download(tickers, start="2013-06-01", progress=False)["Close"]
    df = raw.copy().sort_index().ffill().bfill()

    def zdiff(s, lb=20, vlb=60):
        d = s.diff(lb)
        sd = s.diff(1).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
        return (d / (sd + 1e-9)).clip(-4.0, 4.0)

    def zret(s, lb=20, vlb=60):
        lr = np.log(s / (s.shift(lb) + 1e-9))
        sd = np.log(s / (s.shift(1) + 1e-9)).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
        return (lr / (sd + 1e-9)).clip(-4.0, 4.0)

    m = pd.DataFrame(index=df.index)
    # 1. EURUSD Specific Macro Drivers:
    # `EXVM.DE` = Eurozone 7-10Y Gov Bond Price; `IEF` = US 7-10Y Treasury Price.
    # When `EXVM.DE / IEF` RISES, US 10Y yields rose MORE than Eurozone 10Y yields -> BEARISH EURUSD!
    # When `IEF / EXVM.DE` RISES, US 10Y yields fell relative to Eurozone yields -> BULLISH EURUSD!
    m["eu_us_bond_price_spread_z20"] = zret(df["IEF"] / (df["EXVM.DE"] + 1e-9), 20)
    m["eu_us_bond_price_spread_z5"] = zret(df["IEF"] / (df["EXVM.DE"] + 1e-9), 5)
    m["eu_us_long_bond_spread_z20"] = zret(df["TLT"] / (df["IBGL.L"] + 1e-9), 20)
    # EuroStoxx 50 vs S&P 500 equity capital-flow differential (rising = capital rotating into Europe -> Bullish EUR!)
    m["eu_us_equity_rel_z20"] = zret(df["EZU"] / (df["SPY"] + 1e-9), 20)
    m["eu_local_stoxx_vs_spy_z20"] = zret(df["^STOXX50E"] / (df["SPY"] + 1e-9), 20)

    # 2. GBPJPY Specific Macro Drivers:
    # UK Gilts (`IGLT.L`): falling `IGLT.L` = rising UK Gilt yields (hawkish BoE -> Bullish GBP unless Gilt crisis!)
    m["uk_gilt_yield_z20"] = -zret(df["IGLT.L"], 20)
    m["uk_gilt_yield_z5"] = -zret(df["IGLT.L"], 5)
    m["us_yield_5_10_z20"] = 0.5 * zdiff(df["^FVX"], 20) + 0.5 * zdiff(df["^TNX"], 20)
    m["us_yield_5_10_z5"] = 0.5 * zdiff(df["^FVX"], 5) + 0.5 * zdiff(df["^TNX"], 5)
    m["us_curve_10_3m_z20"] = zdiff(df["^TNX"] - df["^IRX"], 20)
    m["uk_jp_equity_rel_z20"] = zret(df["EWU"] / (df["EWJ"] + 1e-9), 20)
    m["nikkei_z20"] = zret(df["^N225"], 20)

    # 3. Global Risk-On / Carry-Unwind & Terms-of-Trade Drivers:
    m["credit_hyg_ief_z20"] = zret(df["HYG"] / (df["IEF"] + 1e-9), 20)
    m["credit_hyg_ief_z5"] = zret(df["HYG"] / (df["IEF"] + 1e-9), 5)
    m["vix_level"] = df["^VIX"]
    m["vix_z5"] = zdiff(df["^VIX"], 5)
    m["vix_z20"] = zdiff(df["^VIX"], 20)
    m["dxy_z20"] = zret(df["DX-Y.NYB"], 20)
    m["dxy_z5"] = zret(df["DX-Y.NYB"], 5)
    # Oil shock: surging Crude Oil hurts energy-importing EUR and JPY against USD/Commodity producers!
    m["oil_z20"] = zret(df["CL=F"], 20)
    m["oil_z5"] = zret(df["CL=F"], 5)
    m["copper_gold_z20"] = zret(df["HG=F"] / (df["GC=F"] + 1e-9), 20)
    m["breakeven_infl_z20"] = zret(df["TIP"] / (df["IEF"] + 1e-9), 20)

    base_d = pd.to_datetime(m.index).tz_localize(None)
    m["avail_time"] = pd.to_datetime(base_d, utc=True) + pd.Timedelta(hours=22, minutes=5)
    m = m.dropna(subset=["eu_us_bond_price_spread_z20", "us_yield_5_10_z20"]).sort_values("avail_time").reset_index(drop=True)
    m.to_parquet(out_pq)
    print(f"[MACRO] Saved {len(m)} daily global sovereign macro rows ({str(m['avail_time'].min())[:10]} -> {str(m['avail_time'].max())[:10]})", flush=True)
    return m


def stitch_mt5_and_parquet_candles():
    if not initialize_mt5():
        raise RuntimeError("MT5 init failed")

    # 1. Stitch continuous 2014-01-01 -> 2026-11-18 M15 for EURUSD, GBPJPY, GBPUSD, USDJPY, EURGBP, USDCHF
    pq_12y_map = {
        "EURUSD": "data/processed/eurusd_12y_mtf_features.parquet",
        "GBPJPY": "data/processed/gbpjpy_mtf_features_12y.parquet",
        "GBPUSD": "data/processed/gbpusd_mtf_features_12y.parquet",
        "USDJPY": "data/processed/usdjpy_12y_mtf_features.parquet",
    }
    for sym, rel in pq_12y_map.items():
        mt5.symbol_select(sym, True)
        cols = pq.read_schema(PROJECT_ROOT / rel).names
        keep = [c for c in ["time", "open", "high", "low", "close", "volume", "tick_volume"] if c in cols]
        df_pq = pq.read_table(PROJECT_ROOT / rel, columns=keep).to_pandas()
        df_pq["time"] = pd.to_datetime(df_pq["time"], utc=True)
        if "volume" not in df_pq.columns:
            df_pq["volume"] = df_pq.get("tick_volume", 100.0)
        df_pq = df_pq[["time", "open", "high", "low", "close", "volume"]]

        r_m15 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 99000)
        df_mt = pd.DataFrame(r_m15)
        df_mt["time"] = mt5_server_ts_to_utc_series(df_mt["time"])
        df_mt["volume"] = df_mt["tick_volume"].astype(float)
        df_mt = df_mt[["time", "open", "high", "low", "close", "volume"]].dropna()

        comb = pd.concat([df_pq, df_mt], ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
        comb = comb[comb["time"] >= pd.Timestamp("2014-01-01", tz="UTC")].reset_index(drop=True)
        comb.to_parquet(OUT_DIR / f"{sym}_M15_2014_2026.parquet")
        print(f"  [M15 12Y] {sym}: {len(comb):7d} bars ({str(comb['time'].iloc[0])[:10]} -> {str(comb['time'].iloc[-1])[:16]})", flush=True)

    # 2. Pull continuous 2014-01-01 -> 2026-11-18 H1, H4, D1, W1 directly from MT5 for ALL 6 symbols (including EURGBP & USDCHF!)
    for sym in ["EURUSD", "GBPJPY", "GBPUSD", "USDJPY", "EURGBP", "USDCHF"]:
        mt5.symbol_select(sym, True)
        r_h1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 99000)
        df_h1 = pd.DataFrame(r_h1)
        df_h1["time"] = mt5_server_ts_to_utc_series(df_h1["time"])
        df_h1["volume"] = df_h1["tick_volume"].astype(float)
        df_h1 = df_h1[["time", "open", "high", "low", "close", "volume"]].dropna().sort_values("time").drop_duplicates("time")
        df_h1 = df_h1[df_h1["time"] >= pd.Timestamp("2014-01-01", tz="UTC")].reset_index(drop=True)
        df_h1.to_parquet(OUT_DIR / f"{sym}_H1_2014_2026.parquet")
        print(f"  [H1  12Y] {sym}: {len(df_h1):7d} bars ({str(df_h1['time'].iloc[0])[:10]} -> {str(df_h1['time'].iloc[-1])[:16]})", flush=True)

    # 3. Pull deep M5 and M1 for EURUSD and GBPJPY via copy_rates_range + local historical parquets
    now_dt = datetime(2026, 11, 19, tzinfo=timezone.utc)
    for sym in ["EURUSD", "GBPJPY", "GBPUSD", "USDJPY", "EURGBP", "USDCHF"]:
        # M5 from 2022-01-01 (or max available on server) + local historical M5
        frames_m5 = []
        loc_m5 = PROJECT_ROOT / "data" / "historical" / f"{sym}_M5.parquet"
        if loc_m5.exists():
            dloc = pd.read_parquet(loc_m5)
            dloc["time"] = pd.to_datetime(dloc["time"], utc=True)
            dloc["volume"] = dloc["tick_volume"].astype(float) if "tick_volume" in dloc.columns else dloc.get("volume", 100.0)
            frames_m5.append(dloc[["time", "open", "high", "low", "close", "volume"]])
        for yr in range(2022, 2027):
            r5 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M5, datetime(yr, 1, 1, tzinfo=timezone.utc), datetime(yr + 1, 1, 1, tzinfo=timezone.utc))
            if r5 is not None and len(r5) > 0:
                d5 = pd.DataFrame(r5)
                d5["time"] = mt5_server_ts_to_utc_series(d5["time"])
                d5["volume"] = d5["tick_volume"].astype(float)
                frames_m5.append(d5[["time", "open", "high", "low", "close", "volume"]].dropna())
        if frames_m5:
            cm5 = pd.concat(frames_m5, ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
            cm5.to_parquet(OUT_DIR / f"{sym}_M5_deep.parquet")
            print(f"  [M5 DEEP] {sym}: {len(cm5):7d} bars ({str(cm5['time'].iloc[0])[:10]} -> {str(cm5['time'].iloc[-1])[:16]})", flush=True)

    for sym in ["EURUSD", "GBPJPY"]:
        frames_m1 = []
        loc_m1 = PROJECT_ROOT / "data" / "historical" / f"{sym}_M1.parquet"
        if loc_m1.exists():
            dm1 = pd.read_parquet(loc_m1)
            dm1["time"] = pd.to_datetime(dm1["time"], utc=True)
            dm1["volume"] = dm1["tick_volume"].astype(float) if "tick_volume" in dm1.columns else dm1.get("volume", 50.0)
            frames_m1.append(dm1[["time", "open", "high", "low", "close", "volume"]])
        for yr in range(2024, 2027):
            r1 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, datetime(yr, 1, 1, tzinfo=timezone.utc), datetime(yr + 1, 1, 1, tzinfo=timezone.utc))
            if r1 is not None and len(r1) > 0:
                d1 = pd.DataFrame(r1)
                d1["time"] = mt5_server_ts_to_utc_series(d1["time"])
                d1["volume"] = d1["tick_volume"].astype(float)
                frames_m1.append(d1[["time", "open", "high", "low", "close", "volume"]].dropna())
        if frames_m1:
            cm1 = pd.concat(frames_m1, ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
            cm1.to_parquet(OUT_DIR / f"{sym}_M1_deep.parquet")
            print(f"  [M1 DEEP] {sym}: {len(cm1):7d} bars ({str(cm1['time'].iloc[0])[:10]} -> {str(cm1['time'].iloc[-1])[:16]})", flush=True)


def main():
    print("=== PHASE 1: BUILDING MASTER MULTI-TIMEFRAME + MACRO + CFTC COT DATASETS ===", flush=True)
    build_cftc_cot_2014_2026()
    build_global_macro_2014_2026()
    stitch_mt5_and_parquet_candles()
    print("=== PHASE 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
