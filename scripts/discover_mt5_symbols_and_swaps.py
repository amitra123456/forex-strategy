r"""
Queries live MetaTrader 5 terminal for:
1. Currently open positions (to ensure zero disruption).
2. Available Equity Indices, Energies, Metals, Commodities, and JPY/FX symbols,
   their live spread, swap_long, swap_short, swap_mode, contract specs, and H1 bar history depth.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5, mt5_server_ts_to_utc_series


def main():
    if not initialize_mt5():
        print("MT5 init failed")
        return

    pos = mt5.positions_get() or []
    print(f"=== 1. CURRENT OPEN MT5 POSITIONS ({len(pos)}) ===")
    for p in pos:
        print(f"  Ticket #{p.ticket} | {p.symbol} | magic={p.magic} | {'BUY' if p.type==0 else 'SELL'} {p.volume}L | PnL=${p.profit:+.2f}")

    all_syms = mt5.symbols_get() or []
    print(f"\nTotal symbols on MT5 broker: {len(all_syms)}")

    # Group interesting non-FX and FX macro symbols
    keywords = [
        "500", "SPX", "NAS", "TEC", "100", "US30", "DJ", "DOW", "GER", "DE40", "DAX", "JP225", "NIK", "UK100", "AUS200",
        "OIL", "WTI", "BRENT", "XTI", "XBR", "NGAS", "XNG", "XAU", "XAG", "XCU", "COPPER", "PLAT", "XPT", "XPD",
        "USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY",
        "EURUSD", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
        "BTC", "USB", "BOND", "TNOTE", "BUND",
    ]
    matched = []
    for s in all_syms:
        nm = s.name.upper()
        if any(k in nm for k in keywords):
            matched.append(s)

    print(f"\n=== 2. CANDIDATE SYMBOLS, SPREADS, SWAPS & H1 DEPTH (Showing tradeable matches) ===")
    print(f"{'Symbol':<14} | {'Path/Desc':<34} | {'Bid':>10} | {'Spr(pts)':>8} | {'SwapMode':>8} | {'SwapL':>8} | {'SwapS':>8} | {'H1 Bars':>7} | {'Earliest H1':<10}")
    print("-" * 132)

    for s in sorted(matched, key=lambda x: (x.path, x.name)):
        if s.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
            continue
        mt5.symbol_select(s.name, True)
        info = mt5.symbol_info(s.name)
        tick = mt5.symbol_info_tick(s.name)
        if info is None:
            continue
        rates = mt5.copy_rates_from_pos(s.name, mt5.TIMEFRAME_H1, 0, 90000)
        n_h1 = len(rates) if rates is not None else 0
        if n_h1 < 500:
            continue
        t0 = str(mt5_server_ts_to_utc_series(pd.Series([rates[0]["time"]])).iloc[0])[:10]
        bid = tick.bid if tick else info.bid
        ask = tick.ask if tick else info.ask
        spr_pts = (ask - bid) / info.point if info.point > 0 else 0.0
        desc = f"{s.path.split(chr(92))[0]}:{s.description[:22]}"
        print(
            f"{s.name:<14} | {desc:<34} | {bid:10.4f} | {spr_pts:8.1f} | {info.swap_mode:8d} | "
            f"{info.swap_long:8.2f} | {info.swap_short:8.2f} | {n_h1:7d} | {t0:<10}"
        )


if __name__ == "__main__":
    main()
