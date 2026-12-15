import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone, timedelta

mt5.initialize()

start_time = datetime(2026, 10, 4, 0, 0, 0, tzinfo=timezone.utc)
deals = mt5.history_deals_get(start_time, datetime.now(timezone.utc))

eei_entries = {}
eei_exits = []

for d in deals:
    m_str = str(d.magic)
    if m_str.endswith('85'):
        if d.entry == 0:
            eei_entries[d.position_id] = d
        elif d.entry == 1:
            eei_exits.append(d)

orders = mt5.history_orders_get(start_time, datetime.now(timezone.utc))
ord_dict = {o.ticket: o for o in orders}

results = []

for ext in eei_exits:
    pos_id = ext.position_id
    ent = eei_entries.get(pos_id)
    if not ent: continue
    
    ent_order = ord_dict.get(ent.order)
    if not ent_order: continue
    
    sym = ent.symbol
    sl = ent_order.sl
    tp = ent_order.tp
    direction = 'BUY' if ent.type == mt5.ORDER_TYPE_BUY else 'SELL'
    
    exit_time_dt = datetime.fromtimestamp(ext.time, timezone.utc)
    now_utc = datetime.now(timezone.utc)
    
    rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, exit_time_dt, now_utc)
    if rates is None or len(rates) == 0:
        continue
        
    df = pd.DataFrame(rates)
    
    hit_tp = False
    max_adverse = 0.0
    max_favorable = 0.0
    pip_mult = 1.0 if 'XAU' in sym else (100.0 if 'JPY' in sym else 10000.0)
    
    if direction == 'BUY':
        lowest_post_exit = df['low'].min()
        highest_post_exit = df['high'].max()
        adverse_pips = (ext.price - lowest_post_exit) * pip_mult
        favorable_pips = (highest_post_exit - ext.price) * pip_mult
        if tp > 0 and highest_post_exit >= tp: hit_tp = True
    else:
        highest_post_exit = df['high'].max()
        lowest_post_exit = df['low'].min()
        adverse_pips = (highest_post_exit - ext.price) * pip_mult
        favorable_pips = (ext.price - lowest_post_exit) * pip_mult
        if tp > 0 and lowest_post_exit <= tp: hit_tp = True
            
    results.append({
        'ticket': pos_id,
        'sym': sym,
        'dir': direction,
        'sl_hit': ext.price == sl or abs(ext.price - sl)*pip_mult < 2.0,
        'max_adverse_after': max(0, adverse_pips),
        'max_favorable_after': max(0, favorable_pips),
        'hit_tp_after': hit_tp,
        'tp_distance': abs(ext.price - tp)*pip_mult if tp > 0 else 0
    })

print('\n=== POST-EXIT FORENSIC ANALYSIS (EEI TRADES) ===')
for r in results:
    sl_str = 'YES (Stopped Out)' if r['sl_hit'] else 'NO (Time/Alpha Cut)'
    tp_str = 'YES! Missed Win!' if r['hit_tp_after'] else 'NO'
    print(f"{r['sym']} {r['dir']} [Ticket #{r['ticket']}] | SL Hit: {sl_str}")
    print(f"  -> After closing, it went further AGAINST us by: {r['max_adverse_after']:.1f} pips")
    print(f"  -> After closing, it went IN OUR FAVOR by: {r['max_favorable_after']:.1f} pips")
    print(f"  -> Did it eventually hit the original TP? {tp_str} (TP was {r['tp_distance']:.1f} pips away)")
    print('-'*50)

mt5.shutdown()
