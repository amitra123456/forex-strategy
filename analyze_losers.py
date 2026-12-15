import MetaTrader5 as mt5
from datetime import datetime, timedelta

mt5.initialize()
now = datetime.now()
start_of_day = datetime(now.year, now.month, now.day)
deals = mt5.history_deals_get(start_of_day, now + timedelta(days=1))

if deals:
    trade_map = {}
    for d in deals:
        if d.entry == 0:
            trade_map[d.position_id] = {
                'symbol': d.symbol,
                'type': 'BUY' if d.type == mt5.ORDER_TYPE_BUY else 'SELL',
                'entry_time': d.time,
                'entry_price': d.price,
                'lot': d.volume,
                'magic': d.magic
            }
            
    for d in deals:
        if d.entry == 1:
            if d.position_id in trade_map:
                t = trade_map[d.position_id]
                t['exit_time'] = d.time
                t['exit_price'] = d.price
                t['net'] = d.profit + d.commission + d.swap
                t['duration'] = (d.time - t['entry_time']) / 60.0
                
    losers = [v for k, v in trade_map.items() if 'net' in v and v['net'] < 0]
    
    print("=== ANALYSIS OF LOSING TRADES ===")
    for i, t in enumerate(sorted(losers, key=lambda x: x['entry_time'])):
        e_time = datetime.fromtimestamp(t['entry_time']).strftime('%H:%M')
        sym = t['symbol']
        typ = t['type']
        net = t['net']
        dur = t['duration']
        mag = t['magic']
        print(f"{i+1}. {sym:6s} {typ:4s} | Time: {e_time} | Loss:  | Dur: {dur:5.1f}m | Magic: {mag}")
else:
    print('No deals found')
mt5.shutdown()
