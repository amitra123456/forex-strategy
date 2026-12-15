r"""
Master Multi-Timeframe + Commodity/Sovereign Macro + CFTC COT Dataset Builder
for AUDJPY, USDCAD, and MT5 BOXX Weekly Cash Sleeve Audit (2014-2026).
"""

import io
import json
import sys
import urllib.request
import warnings
import zipfile
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

OUT_DIR = PROJECT_ROOT / "data" / "goal_audjpy_usdcad"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_cftc_cot_aud_cad_jpy():
    """Downloads 2014-2026 CFTC annual archives and extracts AUD, CAD, JPY Commercial & Speculator net % OI + 52w Z."""
    rows = []
    targets = [
        ("AUD", "AUSTRALIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE"),
        ("CAD", "CANADIAN DOLLAR - CHICAGO MERCANTILE EXCHANGE"),
        ("JPY", "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE"),
    ]
    for yr in range(2014, 2027):
        url = f"https://www.cftc.gov/files/dea/history/deacot{yr}.zip"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=25).read()
            zf = zipfile.ZipFile(io.BytesIO(raw))
            csv_nm = [n for n in zf.namelist() if n.endswith(".txt") or n.endswith(".csv")][0]
            df = pd.read_csv(zf.open(csv_nm), low_memory=False)
            name_col = [c for c in df.columns if "Market and Exchange Names" in c][0]
            date_col = [c for c in df.columns if "As of Date in Form YYYY-MM-DD" in c or "Report_Date_as_YYYY-MM-DD" in c][0]
            nc_l = [c for c in df.columns if "Noncommercial Positions-Long (All)" in c][0]
            nc_s = [c for c in df.columns if "Noncommercial Positions-Short (All)" in c][0]
            cm_l = [c for c in df.columns if "Commercial Positions-Long (All)" in c][0]
            cm_s = [c for c in df.columns if "Commercial Positions-Short (All)" in c][0]
            oi_c = [c for c in df.columns if "Open Interest (All)" in c][0]

            for tag, pat in targets:
                sub = df[df[name_col].astype(str).str.strip().str.upper() == pat].copy()
                if sub.empty:
                    sub = df[df[name_col].astype(str).str.upper().str.contains(pat.split(" - ")[0] + " - CHICAGO")].copy()
                for _, r in sub.iterrows():
                    dt = pd.to_datetime(r[date_col], errors="coerce")
                    if pd.isna(dt):
                        continue
                    oi = max(float(r[oi_c]), 1.0)
                    rows.append({
                        "ccy": tag,
                        "avail_time": pd.Timestamp(dt, tz="UTC") + pd.Timedelta(days=3, hours=21),  # Friday 21:00 UTC causal release
                        "spec_pct": (float(r[nc_l]) - float(r[nc_s])) / oi * 100.0,
                        "comm_pct": (float(r[cm_l]) - float(r[cm_s])) / oi * 100.0,
                    })
        except Exception as e:
            print(f"  [COT {yr}] warn: {e}", flush=True)

    cdf = pd.DataFrame(rows)
    ps = cdf.pivot_table(index="avail_time", columns="ccy", values="spec_pct").add_prefix("cot_spec_pct_")
    pc = cdf.pivot_table(index="avail_time", columns="ccy", values="comm_pct").add_prefix("cot_comm_pct_")
    out = pd.concat([ps, pc], axis=1).sort_index().ffill().bfill().reset_index()

    for ccy in ["AUD", "CAD", "JPY"]:
        for kind in ["spec", "comm"]:
            col = f"cot_{kind}_pct_{ccy}"
            mu = out[col].rolling(52, min_periods=20).mean()
            sd = out[col].rolling(52, min_periods=20).std() + 1e-6
            out[f"cot_{kind}_z52_{ccy}"] = ((out[col] - mu) / sd).clip(-4.0, 4.0)

    # AUDJPY spread: Bullish AUDJPY = +AUD - JPY
    out["cot_audjpy_comm_z_spread"] = out["cot_comm_z52_AUD"] - out["cot_comm_z52_JPY"]
    out["cot_audjpy_spec_z_spread"] = out["cot_spec_z52_AUD"] - out["cot_spec_z52_JPY"]
    # USDCAD: CAD commercial hedgers long (+cot_comm_z52_CAD) = bullish CAD = BEARISH USDCAD -> invert for USDCAD direction!
    out["cot_usdcad_comm_z"] = -out["cot_comm_z52_CAD"]
    out["cot_usdcad_spec_z"] = -out["cot_spec_z52_CAD"]

    p = OUT_DIR / "cftc_cot_aud_cad_jpy_2014_2026.parquet"
    out.to_parquet(p)
    print(f"[1/3] Saved CFTC COT (AUD, CAD, JPY): {len(out)} weekly releases ({str(out['avail_time'].iloc[0])[:10]} -> {str(out['avail_time'].iloc[-1])[:10]})", flush=True)


def build_external_macro_aud_cad():
    """Downloads causal daily commodity, equity, credit, rate & vol drivers for AUDJPY & USDCAD."""
    tickers = [
        "^IRX", "^FVX", "^TNX", "^TYX", "^VIX", "DX-Y.NYB",
        "SHY", "IEF", "TLT", "TIP", "HYG", "LQD",
        "EWA", "FXI", "BHP", "EWC", "XLE", "EWJ",
        "HG=F", "GC=F", "CL=F", "BZ=F",
    ]
    raw = yf.download(tickers, start="2013-06-01", progress=False)["Close"]
    df = raw.copy().sort_index().ffill().bfill()

    def zd(s, lb=20, vlb=60):
        d = s.diff(lb)
        sd = s.diff(1).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
        return (d / (sd + 1e-9)).clip(-4.0, 4.0)

    def zr(s, lb=20, vlb=60):
        r = np.log(s / s.shift(lb))
        sd = np.log(s / s.shift(1)).rolling(vlb, min_periods=20).std() * np.sqrt(float(lb))
        return (r / (sd + 1e-9)).clip(-4.0, 4.0)

    out = pd.DataFrame(index=df.index)
    out["us_yield_5_10_z20"] = 0.5 * zd(df["^FVX"], 20) + 0.5 * zd(df["^TNX"], 20)
    out["us_yield_5_10_z5"] = 0.5 * zd(df["^FVX"], 5) + 0.5 * zd(df["^TNX"], 5)
    out["dxy_z20"] = zr(df["DX-Y.NYB"], 20)
    out["dxy_z5"] = zr(df["DX-Y.NYB"], 5)
    out["credit_hyg_ief_z20"] = zr(df["HYG"] / (df["IEF"] + 1e-9), 20)
    out["credit_hyg_ief_z5"] = zr(df["HYG"] / (df["IEF"] + 1e-9), 5)
    out["vix_level"] = df["^VIX"]
    out["vix_z5"] = zd(df["^VIX"], 5)
    out["copper_z20"] = zr(df["HG=F"], 20)
    out["copper_gold_z20"] = zr(df["HG=F"] / (df["GC=F"] + 1e-9), 20)
    out["bhp_iron_z20"] = zr(df["BHP"], 20)
    out["china_fxi_z20"] = zr(df["FXI"], 20)
    out["au_jp_eq_z20"] = zr(df["EWA"] / (df["EWJ"] + 1e-9), 20)
    out["wti_oil_z20"] = zr(df["CL=F"], 20)
    out["wti_oil_z5"] = zr(df["CL=F"], 5)
    out["ca_energy_xle_z20"] = zr(df["XLE"], 20)
    out["ewc_z20"] = zr(df["EWC"], 20)

    base_dates = pd.to_datetime(out.index).tz_localize(None)
    out["avail_time"] = pd.to_datetime(base_dates, utc=True) + pd.Timedelta(hours=22, minutes=5)
    out = out.dropna(subset=["us_yield_5_10_z20", "copper_z20", "wti_oil_z20"]).sort_values("avail_time").reset_index(drop=True)
    p = OUT_DIR / "macro_aud_cad_2014_2026.parquet"
    out.to_parquet(p)
    print(f"[2/3] Saved External Commodity/Sovereign Macro: {len(out)} daily rows ({str(out['avail_time'].iloc[0])[:10]} -> {str(out['avail_time'].iloc[-1])[:10]})", flush=True)


def build_mt5_candles_and_specs():
    assert initialize_mt5(), "MT5 init failed"
    specs = {}
    syms = ["AUDJPY", "USDCAD", "AUDUSD", "USDJPY", "BOXX"]
    for sym in syms:
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info is None:
            print(f"  [WARN] Symbol {sym} not found on MT5!", flush=True)
            continue
        specs[sym] = {
            "digits": int(info.digits),
            "point": float(info.point),
            "spread_pts": int(info.spread),
            "live_bid_ask_spread": round(float(tick.ask - tick.bid), 6) if tick else None,
            "swap_long": float(info.swap_long),
            "swap_short": float(info.swap_short),
            "swap_mode": int(info.swap_mode),
            "contract_size": float(info.trade_contract_size),
            "volume_min": float(info.volume_min),
            "volume_step": float(info.volume_step),
            "trade_mode": int(info.trade_mode),
        }
        if sym == "BOXX":
            for tf_nm, tf_c, nb in [("D1", mt5.TIMEFRAME_D1, 2000), ("H1", mt5.TIMEFRAME_H1, 20000)]:
                r = mt5.copy_rates_from_pos(sym, tf_c, 0, nb)
                if r is not None and len(r) > 0:
                    d = pd.DataFrame(r)[["time", "open", "high", "low", "close", "tick_volume", "spread"]]
                    d["time"] = mt5_server_ts_to_utc_series(d["time"])
                    d.sort_values("time").drop_duplicates("time").reset_index(drop=True).to_parquet(OUT_DIR / f"BOXX_{tf_nm}.parquet")
            continue

        for tf_nm, tf_c, nb in [
            ("H1", mt5.TIMEFRAME_H1, 95000),
            ("M15", mt5.TIMEFRAME_M15, 99000),
            ("M5", mt5.TIMEFRAME_M5, 99000),
            ("M1", mt5.TIMEFRAME_M1, 99000),
        ]:
            if sym in ("AUDUSD", "USDJPY") and tf_nm in ("M5", "M1"):
                continue
            r = mt5.copy_rates_from_pos(sym, tf_c, 0, nb)
            if r is None or len(r) == 0:
                continue
            d = pd.DataFrame(r)[["time", "open", "high", "low", "close", "tick_volume", "spread"]]
            d["time"] = mt5_server_ts_to_utc_series(d["time"])
            d = d.dropna(subset=["time"]).sort_values("time").drop_duplicates("time").reset_index(drop=True)

            # Stitch with any deeper local historical M15 parquet if available
            hist_p = PROJECT_ROOT / "data" / "historical" / f"{sym.lower()}_m15_full.parquet"
            if tf_nm == "M15" and hist_p.exists():
                hd = pd.read_parquet(hist_p)
                if "time" in hd.columns:
                    hd["time"] = pd.to_datetime(hd["time"], utc=True)
                    cols = [c for c in ["time", "open", "high", "low", "close", "tick_volume"] if c in hd.columns]
                    d = pd.concat([hd[cols], d[cols]], ignore_index=True).sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)

            d.to_parquet(OUT_DIR / f"{sym}_{tf_nm}.parquet")
            print(f"  Saved {sym:<7} {tf_nm:<3}: {len(d):>7,} bars ({str(d['time'].iloc[0])[:10]} -> {str(d['time'].iloc[-1])[:10]})", flush=True)

    with open(OUT_DIR / "mt5_symbol_specs.json", "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2)
    print("[3/3] Saved MT5 symbol specs:", json.dumps(specs, indent=2), flush=True)


if __name__ == "__main__":
    build_cftc_cot_aud_cad_jpy()
    build_external_macro_aud_cad()
    build_mt5_candles_and_specs()
