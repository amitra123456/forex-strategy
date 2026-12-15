import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone

mt5.initialize()
week_start = datetime(2026, 10, 11, 0, 0, 0, tzinfo=timezone.utc)
deals = mt5.history_deals_get(week_start, datetime.now(timezone.utc))

orders = mt5.history_orders_get(week_start, datetime.now(timezone.utc))
ord_dict = {o.ticket: o for o in orders} if orders else {}

tm = {}
trades = []

def get_engine_name(m):
    if m == 123456: return 'Rogue Script (123456)'
    if m == 0: return 'Manual/Broker'
    s = str(m)
    if s.endswith('01'): return 'M1+M3 Core Momentum'
    if s.endswith('50') or s.endswith('51'): return 'M15 Sniper Pullback'
    if s.endswith('02') or s.endswith('82'): return 'SM1 Swing Alpha'
    if s.endswith('85'): return 'EEI Early Ignition'
    return f'Other ({m})'

if deals:
    for d in deals:
        if d.entry == 0:
            tm[d.position_id] = d

    for d in deals:
        if d.entry == 1 and d.position_id in tm:
            ent = tm[d.position_id]
            net = d.profit + d.commission + d.swap
            ent_time = datetime.fromtimestamp(ent.time, timezone.utc)
            exit_time = datetime.fromtimestamp(d.time, timezone.utc)
            ent_order = ord_dict.get(ent.order)
            sl = ent_order.sl if ent_order else 0.0
            tp = ent_order.tp if ent_order else 0.0
            
            trades.append({
                'pos_id': d.position_id,
                'symbol': d.symbol,
                'type': 'BUY' if ent.type == 0 else 'SELL',
                'volume': ent.volume,
                'magic': ent.magic,
                'engine': get_engine_name(ent.magic),
                'open_time': ent_time,
                'close_time': exit_time,
                'open_price': ent.price,
                'close_price': d.price,
                'sl': sl,
                'tp': tp,
                'profit': d.profit,
                'net': net,
                'comment': d.comment
            })

df = pd.DataFrame(trades)
print(f'Total closed trades this week: {len(df)}')
if not df.empty:
    print(f'Total Net PnL: ')
    for idx, r in df.iterrows():
        dur = (r['close_time'] - r['open_time']).total_seconds() / 60.0
        print('--------------------------------------------------')
        print(f"#{r['pos_id']} | {r['symbol']} {r['type']} {r['volume']}L | Engine: {r['engine']}")
        print(f"  Open:  {r['open_time'].strftime('%Y-%m-%d %H:%M:%S')} @ {r['open_price']} | SL: {r['sl']} | TP: {r['tp']}")
        print(f"  Close: {r['close_time'].strftime('%Y-%m-%d %H:%M:%S')} @ {r['close_price']} | Duration: {dur:.1f}m")
        print(f"  Net PnL:  | Comment: {r['comment']}")
else:
    print('No closed trades found for this week.')

pos = mt5.positions_get()
print('\n=== CURRENT OPEN POSITIONS ===')
if pos:
    for p in pos:
        side = 'BUY' if p.type == 0 else 'SELL'
        print(f"#{p.ticket} | {p.symbol} {side} {p.volume}L | Floating: ")
else:
    print('None (Flat in cash)')

mt5.shutdown()
