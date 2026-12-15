r"""
Fast verification (<10s) of external + MT5 macro data sources:
  1. FRED official daily macro series (DGS2, DGS10, DFII10, T10Y2Y, T10YIE, BAMLH0A0HYM2, VIXCLS, DTWEXBGS)
  2. yfinance intraday/daily macro futures & yields (^IRX, ^FVX, ^TNX, ^TYX, ^VIX, DX-Y.NYB, ZN=F, ZT=F, GC=F, CL=F, HG=F)
  3. CFTC Commitment of Traders (COT) public archive availability
  4. Exact MT5 Nasdaq\ETF live intraday macro proxies (SHY, IEF, TLT, TIP, HYG, LQD, UUP, FXY, GLD, SLV, USO, DBC)
"""

import sys
import urllib.request
from pathlib import Path
import MetaTrader5 as mt5
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series


def main():
    print("=== 1. FRED OFFICIAL MACRO DATA CHECK ===", flush=True)
    fred_ids = ["DGS2", "DGS10", "DFII10", "DFII5", "T10Y2Y", "T10YIE", "BAMLH0A0HYM2", "VIXCLS", "DTWEXBGS", "EFFR"]
    for fid in fred_ids:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fid}&cosd=2014-01-01"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                txt = resp.read().decode("utf-8").splitlines()
                print(f"  FRED {fid:<14}: OK | rows={len(txt)-1:5d} | first={txt[1]} | last={txt[-1]}", flush=True)
        except Exception as e:
            print(f"  FRED {fid:<14}: ERR ({e})", flush=True)

    print("\n=== 2. YFINANCE LIVE FUTURES / YIELDS CHECK ===", flush=True)
    try:
        import yfinance as yf
        yf_df = yf.download(["^FVX", "^TNX", "^VIX", "DX-Y.NYB", "ZN=F", "ZT=F", "HG=F"], period="1mo", interval="1d", progress=False)["Close"]
        print(f"  yfinance daily shape={yf_df.shape}, cols={list(yf_df.columns)}, latest_date={str(yf_df.index[-1])[:10]}", flush=True)
    except Exception as e:
        print(f"  yfinance ERR: {e}", flush=True)

    print("\n=== 3. CFTC COT PUBLIC DATA CHECK ===", flush=True)
    try:
        cot_url = "https://www.cftc.gov/dea/newcot/deafut.txt"
        req = urllib.request.Request(cot_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
            print(f"  CFTC current deafut.txt: OK | contracts={len(lines)}", flush=True)
    except Exception as e:
        print(f"  CFTC ERR: {e}", flush=True)

    print("\n=== 4. MT5 LIVE INTRADAY MACRO ETF PROXIES (FAST CHECK) ===", flush=True)
    if initialize_mt5():
        sym_set = {s.name for s in mt5.symbols_get()}
        etf_macros = ["SHY", "IEI", "IEF", "TLT", "TIP", "HYG", "LQD", "UUP", "FXY", "FXE", "GLD", "SLV", "GDX", "USO", "DBC", "EWJ", "EEM"]
        for s in etf_macros:
            if s not in sym_set:
                continue
            mt5.symbol_select(s, True)
            info = mt5.symbol_info(s)
            r = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_H1, 0, 10)
            nb = len(r) if r is not None else 0
            print(f"  MT5 {s:<6}: mode={info.trade_mode} | path={info.path} | recent_h1={nb} | desc={info.description}", flush=True)


if __name__ == "__main__":
    main()
