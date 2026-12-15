import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone, timedelta

mt5.initialize()
week_start = datetime(2026, 10, 11, 0, 0, 0, tzinfo=timezone.utc)
future_end = datetime.now(timezone.utc) + timedelta(days=2)
deals = mt5.history_deals_get(week_start, future_end)
orders = mt5.history_orders_get(week_start, future_end)
ord_dict = {o.ticket: o for o in orders} if orders else {}

positions = {}
exits = []
for d in deals:
    if d.entry == 0: positions[d.position_id] = d
    elif d.entry == 1: exits.append(d)

trade_rows = []
for ext in exits:
    ent = positions.get(ext.position_id)
    if not ent: continue
    
    net = ext.profit + ext.commission + ext.swap
    ent_order = ord_dict.get(ent.order)
    sl = ent_order.sl if ent_order else 0.0
    tp = ent_order.tp if ent_order else 0.0
    
    side = 'BUY' if ent.type == 0 else 'SELL'
    ent_time = datetime.fromtimestamp(ent.time, timezone.utc)
    ext_time = datetime.fromtimestamp(ext.time, timezone.utc)
    dur_min = (ext_time - ent_time).total_seconds() / 60.0
    
    trade_rows.append({
        'pos_id': ext.position_id,
        'sym': ent.symbol,
        'side': side,
        'vol': ent.volume,
        'magic': ent.magic,
        'open_t': ent_time,
        'close_t': ext_time,
        'open_p': ent.price,
        'close_p': ext.price,
        'sl': sl,
        'tp': tp,
        'net': round(net, 2),
        'comment': ext.comment,
        'dur_min': round(dur_min, 1)
    })

df = pd.DataFrame(trade_rows).sort_values('open_t')

print("=== ALL 7 TRADES THIS WEEK (FORENSIC TABLE) ===")
for _, r in df.iterrows():
    m = 1.0 if 'XAU' in r['sym'] else (100.0 if 'JPY' in r['sym'] else 10000.0)
    sl_pips = abs(r['open_p'] - r['sl']) * m if r['sl'] > 0 else 0
    tp_pips = abs(r['open_p'] - r['tp']) * m if r['tp'] > 0 else 0
    pnl_pips = (r['close_p'] - r['open_p']) * m if r['side'] == 'BUY' else (r['open_p'] - r['close_p']) * m
    
    # Calculate MFE / MAE
    rates = mt5.copy_rates_range(r['sym'], mt5.TIMEFRAME_M1, r['open_t'], r['close_t'])
    mfe_pips = 0.0
    mae_pips = 0.0
    if rates is not None and len(rates) > 0:
        rdf = pd.DataFrame(rates)
        if r['side'] == 'BUY':
            mfe_pips = (rdf['high'].max() - r['open_p']) * m
            mae_pips = (r['open_p'] - rdf['low'].min()) * m
        else:
            mfe_pips = (r['open_p'] - rdf['low'].min()) * m
            mae_pips = (rdf['high'].max() - r['open_p']) * m
            
    print("----------------------------------------------------------------------")
    print(f"#{r['pos_id']} | {r['sym']} {r['side']} {r['vol']}L | Magic: {r['magic']}")
    print(f"  Open:  {r['open_t'].strftime('%Y-%m-%d %H:%M:%S UTC')} @ {r['open_p']}")
    print(f"  Close: {r['close_t'].strftime('%Y-%m-%d %H:%M:%S UTC')} @ {r['close_p']} | Dur: {r['dur_min']}m")
    print(f"  SL: {r['sl']} ({sl_pips:.1f}p) | TP: {r['tp']} ({tp_pips:.1f}p)")
    print(f"  Result: {pnl_pips:+.1f} pips | Net PnL: ${r['net']:+.2f} | Exit: {r['comment']}")
    print(f"  MFE (Max profit reached): +{mfe_pips:.1f}p ({mfe_pips/sl_pips:.2f}R) | MAE (Max drawdown): -{mae_pips:.1f}p")

mt5.shutdown()
