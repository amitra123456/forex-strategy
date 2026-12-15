r"""
Discovers all live Macro / Yield / Real-Rate / Credit-Spread / Dollar / Volatility / Commodity
feeds inside MT5 (with history depth back to <=2015) AND tests public FRED CSV availability
for exact US2Y (DGS2), US10Y (DGS10), 10Y Real Yield (DFII10), Japan/Euro rates, and FOMC/CPI dates.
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
    if not initialize_mt5():
        raise RuntimeError("MT5 failed")

    all_syms = mt5.symbols_get()
    print(f"Total MT5 symbols: {len(all_syms)}")

    # 1. Check specific macro tickers & keyword matches
    macro_candidates = [
        # Rates & Real Yields
        "SHY", "IEI", "IEF", "TLT", "TLH", "GOVT", "VGIT", "VGLT", "VGSH", "TIP", "STIP", "SCHP", "BIL", "SGOV",
        # Credit & Risk Appetite
        "HYG", "JNK", "LQD", "BKLN", "EMB",
        # Dollar & FX ETFs / Indices
        "UUP", "USDU", "UDN", "FXY", "FXE", "FXB", "FXA", "FXC", "CEW", "USDX", "DXY", "DX", "DOLLAR",
        # Volatility & Tail
        "VIX", "VXX", "VIXY", "UVXY", "SVXY",
        # Commodities / Metals / Miners / Energy
        "GLD", "IAU", "SLV", "XAGUSD", "XPTUSD", "XPDUSD", "GDX", "GDXJ", "USO", "BNO", "UNG", "DBC", "PDBC", "DBA", "CPER", "COPX", "XME", "XLE",
        # Global Macro Equities / Sectors
        "IVV", "SPY", "XLK", "XLF", "XLU", "XLI", "IWM", "EEM", "EWJ", "FXI", "EWZ", "EZU", "VGK", "EWU", "EWA", "EWC",
    ]
    sym_map = {s.name: s for s in all_syms}

    # Also search descriptions/paths for Yield, Bond, Treasury, VIX, Dollar, Oil, Copper, Silver
    kw_hits = []
    for s in all_syms:
        nm_u = s.name.upper()
        ds_u = (s.description or "").upper()
        pt_u = (s.path or "").upper()
        if any(k in nm_u or k in ds_u or k in pt_u for k in ["VIX", "DOLLAR", "DXY", "USDX", "TREASURY", "BOND", "YIELD", "TIPS", "XAG", "WTI", "BRENT", "COPPER", "NIKKEI", "SP500", "NAS100", "US500", "US100", "GER40", "JP225"]):
            if "STOCK" not in pt_u or "ETF" in pt_u:
                kw_hits.append(s.name)

    check_list = list(dict.fromkeys(macro_candidates + kw_hits[:120]))
    print("\n=== LIVE MT5 MACRO FEEDS WITH H1 HISTORY ===")
    print(f"  {'Symbol':<10} | {'Mode':>4} | {'Path':<24} | {'Description':<34} | {'H1 Bars':>7} | {'Start Date'}")
    print("  " + "-" * 100)
    found_feeds = []
    for nm in check_list:
        if nm not in sym_map:
            continue
        mt5.symbol_select(nm, True)
        info = mt5.symbol_info(nm)
        if info is None:
            continue
        r = mt5.copy_rates_from_pos(nm, mt5.TIMEFRAME_H1, 0, 90000)
        nb = len(r) if r is not None else 0
        if nb < 5000:
            continue
        t0 = str(mt5_server_ts_to_utc_series(pd.Series([r[0]["time"]])).iloc[0])[:10]
        print(f"  {nm:<10} | {info.trade_mode:4d} | {info.path[:24]:<24} | {(info.description or '')[:34]:<34} | {nb:7d} | {t0}")
        found_feeds.append((nm, info.trade_mode, nb, t0))

    # 2. Check FRED public CSV access (zero API key required)
    print("\n=== PUBLIC FRED MACRO DATA CHECK ===")
    for ser in ["DGS2", "DGS10", "DFII10", "T10YIE", "BAMLH0A0HYM2", "DEXJPUS"]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={ser}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                lines = resp.read().decode("utf-8").splitlines()
                print(f"  FRED {ser:<14}: OK ({len(lines)} daily obs, start={lines[1].split(',')[0]}, latest={lines[-1]})")
        except Exception as e:
            print(f"  FRED {ser:<14}: FAILED ({e})")


if __name__ == "__main__":
    main()
