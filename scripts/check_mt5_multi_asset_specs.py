r"""Checks MT5 contract specs, spreads, swaps, and H1 history depth for candidate Multi-Asset symbols."""

import sys
from pathlib import Path
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series

CANDIDATES = [
    # US Index / Bond / Energy / Commodity ETFs listed under Nasdaq folder
    "SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "USO", "UNG", "DBC", "GDX", "SLV",
    # Precious & Industrial Metals
    "XAUUSD", "XAUEUR", "XAGUSD", "XPTUSD", "XPDUSD", "COPPER", "ALUMINIUM", "NICKEL",
    # JPY Monetary-Divergence & High-Carry FX Pairs
    "USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "NZDJPY", "SGDJPY", "USDMXN", "USDZAR",
]

initialize_mt5()
print(f"{'Sym':<10} | {'Path':<16} | {'Mode':>4} | {'Calc':>4} | {'CSize':>7} | {'TickV':>7} | {'TickS':>7} | {'Point':>7} | {'SprPt':>6} | {'SwapM':>5} | {'SwapL':>7} | {'SwapS':>7} | {'H1Bars':>6} | {'Start':<10}")
print("-" * 145)
for s in CANDIDATES:
    mt5.symbol_select(s, True)
    i = mt5.symbol_info(s)
    if i is None:
        continue
    r = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_H1, 0, 90000)
    nb = len(r) if r is not None else 0
    st = str(mt5_server_ts_to_utc_series(pd.Series([r[0]["time"]])).iloc[0])[:10] if nb > 0 else "N/A"
    print(
        f"{s:<10} | {i.path[:16]:<16} | {i.trade_mode:4d} | {i.trade_calc_mode:4d} | {i.trade_contract_size:7.1f} | "
        f"{i.trade_tick_value:7.3f} | {i.trade_tick_size:7.5f} | {i.point:7.5f} | {i.spread:6d} | "
        f"{i.swap_mode:5d} | {i.swap_long:7.2f} | {i.swap_short:7.2f} | {nb:6d} | {st:<10}"
    )
