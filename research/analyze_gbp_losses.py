import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime

mt5.initialize()

tickets = [58743433123, 58736706793, 58728934968, 58725529306]

for t in tickets:
    deals = mt5.history_deals_get(position=t)
    if not deals:
        continue
    d_open = deals[0]
    d_close = deals[-1] if len(deals) > 1 else None
    t_open = pd.to_datetime(d_open.time, unit='s', utc=True)
    t_close = pd.to_datetime(d_close.time, unit='s', utc=True) if d_close else None
    
    # fetch candles around entry
    bars = mt5.copy_rates_from(d_open.symbol, mt5.TIMEFRAME_M15, d_open.time, 10)
    df_bars = pd.DataFrame(bars)
    df_bars['time'] = pd.to_datetime(df_bars['time'], unit='s', utc=True)
    
    side_str = "BUY" if d_open.type == 0 else "SELL"
    print("=" * 80)
    print(f"Ticket: {t} | Symbol: {d_open.symbol}")
    print(f"Open:  {t_open} @ {d_open.price} | Volume: {d_open.volume} | Type: {side_str}")
    if d_close:
        duration_min = (t_close - t_open).total_seconds() / 60
        loss_pips = (d_close.price - d_open.price)*10000 if side_str == "BUY" else (d_open.price - d_close.price)*10000
        print(f"Close: {t_close} @ {d_close.price} | Profit: ${d_close.profit:.2f} ({loss_pips:.1f} pips) | Reason: {d_close.comment}")
        print(f"Duration: {duration_min:.1f} min ({duration_min/15:.1f} M15 bars)")
    print("Candles leading up to / around entry:")
    print(df_bars[['time', 'open', 'high', 'low', 'close', 'tick_volume']].to_string())
