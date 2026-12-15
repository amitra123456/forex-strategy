r"""
Phase 0 Inventory for the /goal Deep Study of EURUSD & GBPJPY:
1. Checks exact date ranges & row counts of local Parquet + live MT5 candles across all 7 timeframes:
   M1, M5, M15, H1, H4, D1, W1 for EURUSD, GBPJPY, and their triangular legs (GBPUSD, USDJPY, EURGBP, USDCHF, EURJPY).
2. Tests fast download of:
   - European / UK / Japanese / US Sovereign Bond, Equity, Volatility, and Commodity Macro series via yfinance (2014-2026)
   - Official CFTC Commitment of Traders (COT) historical annual ZIP archives (2015-2026) for EUR, GBP, JPY futures positioning!
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path
import MetaTrader5 as mt5
import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series


def main():
    print("=== 1. LOCAL PARQUET FILES FOR EURUSD, GBPJPY & TRIANGULAR LEGS ===", flush=True)
    for p in sorted((PROJECT_ROOT / "data").rglob("*.parquet")):
        nm = p.name.upper()
        if any(k in nm for k in ["EURUSD", "GBPJPY", "GBPUSD", "USDJPY", "EURGBP", "USDCHF", "EURJPY", "MACRO"]):
            try:
                meta = pq.read_metadata(p)
                cols = pq.read_schema(p).names
                t_info = ""
                if "time" in cols:
                    tb = pq.read_table(p, columns=["time"])
                    s = pd.to_datetime(tb["time"].to_pandas(), utc=True)
                    t_info = f"{str(s.min())[:10]} -> {str(s.max())[:10]}"
                print(f"  {str(p.relative_to(PROJECT_ROOT)):<48} | rows={meta.num_rows:9d} | cols={len(cols):3d} | {t_info}", flush=True)
            except Exception as e:
                print(f"  {p.name}: ERR {e}", flush=True)

    print("\n=== 2. LIVE MT5 CANDLE DEPTH ACROSS M1, M5, M15, H1, H4, D1, W1 ===", flush=True)
    if initialize_mt5():
        tfs = [
            ("M1", mt5.TIMEFRAME_M1),
            ("M5", mt5.TIMEFRAME_M5),
            ("M15", mt5.TIMEFRAME_M15),
            ("H1", mt5.TIMEFRAME_H1),
            ("H4", mt5.TIMEFRAME_H4),
            ("D1", mt5.TIMEFRAME_D1),
            ("W1", mt5.TIMEFRAME_W1),
        ]
        for sym in ["EURUSD", "GBPJPY", "GBPUSD", "USDJPY", "EURGBP", "USDCHF"]:
            mt5.symbol_select(sym, True)
            info = mt5.symbol_info(sym)
            parts = []
            for tf_nm, tf_id in tfs:
                r = mt5.copy_rates_from_pos(sym, tf_id, 0, 99000)
                if r is not None and len(r) > 0:
                    t0 = str(mt5_server_ts_to_utc_series(pd.Series([r[0]["time"]])).iloc[0])[:10]
                    parts.append(f"{tf_nm}:{len(r)}({t0})")
                else:
                    parts.append(f"{tf_nm}:0")
            print(f"  {sym:<7} (spr={info.spread*info.point:.5f}, swL={info.swap_long}, swS={info.swap_short}): " + " | ".join(parts), flush=True)

    print("\n=== 3. EXTERNAL GLOBAL SOVEREIGN / EQUITY / VOL / COMMODITY MACRO (YFINANCE 2014-2026) ===", flush=True)
    yf_tickers = [
        "^IRX", "^FVX", "^TNX", "^TYX", "^VIX", "DX-Y.NYB",
        "SHY", "IEF", "TLT", "TIP", "HYG", "LQD",
        "EZU", "EWG", "^STOXX50E", "EWU", "^FTSE", "IGLT.L", "EXVM.DE", "IBGL.L", "BNDX",
        "EWJ", "^N225", "FXY", "FXE", "FXB",
        "CL=F", "GC=F", "HG=F",
    ]
    d = yf.download(yf_tickers, start="2014-01-01", progress=False)["Close"]
    valid_cols = {c: (int(d[c].dropna().shape[0]), str(d[c].dropna().index[0])[:10]) for c in d.columns if d[c].dropna().shape[0] > 500}
    for k, (cnt, dt0) in sorted(valid_cols.items()):
        print(f"  YF {k:<12}: {cnt:4d} days (from {dt0})", flush=True)

    print("\n=== 4. OFFICIAL CFTC COMMITMENT OF TRADERS (COT) HISTORICAL ARCHIVE CHECK ===", flush=True)
    try:
        url = "https://www.cftc.gov/files/dea/history/deacot2024.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            z = zipfile.ZipFile(io.BytesIO(resp.read()))
            df_cot = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
            fx_contracts = [c for c in df_cot["Market and Exchange Names"].unique() if any(w in str(c).upper() for w in ["EURO FX", "BRITISH POUND", "JAPANESE YEN", "U.S. DOLLAR"])]
            print(f"  CFTC ZIP OK! Rows={len(df_cot)}, Matched FX Futures={fx_contracts[:6]}", flush=True)
    except Exception as e:
        print(f"  CFTC ZIP ERR: {e}", flush=True)


if __name__ == "__main__":
    main()
