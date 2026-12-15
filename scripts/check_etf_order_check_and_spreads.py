r"""Non-destructive mt5.order_check dry-run on Cross-Asset ETFs, Metals, and JPY pairs to verify margin, shortability, and historical bar spreads."""

import sys
from pathlib import Path
import numpy as np
import MetaTrader5 as mt5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from trading.mt5_feed import initialize_mt5
from trading.bot_manager import get_filling_mode

initialize_mt5()
SYMS = ["IVV", "XLK", "IWM", "TLT", "USO", "DBC", "XAUUSD", "XAUEUR", "USDJPY", "EURJPY", "GBPJPY", "AUDJPY"]

print(f"{'Sym':<8} | {'LastClose':>9} | {'MedBarSpr($/pt)':>15} | {'BuyChk':>8} | {'SellChk':>8} | {'Margin(1u)':>10} | {'SwapL':>7} | {'SwapS':>7}")
print("-" * 98)
for s in SYMS:
    mt5.symbol_select(s, True)
    info = mt5.symbol_info(s)
    rates = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_H1, 0, 500)
    if info is None or rates is None or len(rates) == 0:
        continue
    last_c = float(rates[-1]["close"])
    med_spr_price = float(np.median(rates["spread"]) * info.point)
    vol = max(float(info.volume_min), 1.0 if info.path.startswith("Nasdaq") else 0.10)

    req_b = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": s, "volume": vol,
        "type": mt5.ORDER_TYPE_BUY, "price": last_c, "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_mode(s),
    }
    req_s = dict(req_b, type=mt5.ORDER_TYPE_SELL)
    cb = mt5.order_check(req_b)
    cs = mt5.order_check(req_s)
    rc_b = cb.retcode if cb else -1
    rc_s = cs.retcode if cs else -1
    mrg = cb.margin if cb else -1.0
    print(f"{s:<8} | {last_c:9.3f} | {med_spr_price:15.5f} | {rc_b:8d} | {rc_s:8d} | {mrg:10.2f} | {info.swap_long:7.2f} | {info.swap_short:7.2f}")
