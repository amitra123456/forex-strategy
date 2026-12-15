import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone

mt5.initialize()
deals = mt5.history_deals_get(datetime(2026, 9, 1, tzinfo=timezone.utc), datetime.now(timezone.utc))

if not deals:
    print("No deals found")
else:
    t_map = {}
    for d in deals:
        if d.entry == 0:
            m_str = str(d.magic)
            if m_str.endswith('01'):
                engine = 'M1_M3'
            elif m_str.endswith('02'):
                engine = 'SM1_SM3'
            else:
                continue
            t_map[d.position_id] = {'sym': d.symbol, 'eng': engine, 'time': d.time}

    results = []
    for d in deals:
        if d.entry == 1 and d.position_id in t_map:
            t = t_map[d.position_id]
            net = d.profit + d.commission + d.swap
            dur = (d.time - t['time']) / 60.0
            results.append({'eng': t['eng'], 'sym': t['sym'], 'net': net, 'win': 1 if net>0 else 0, 'dur': dur})

    if results:
        df = pd.DataFrame(results)
        
        m1 = df[df['eng'] == 'M1_M3']
        if len(m1) > 0:
            print("=== M1/M3 ENGINE LIVE STATS (SEP-OCT 2026) ===")
            print(f"Total Trades: {len(m1)}")
            print(f"Win Rate: {m1['win'].sum()/len(m1)*100:.1f}%")
            print(f"Net PnL: {m1['net'].sum():.2f}")
            print(f"Avg Duration: {m1['dur'].mean():.1f} min")
            print("\nBy Pair (PnL):")
            print(m1.groupby('sym')['net'].sum().round(2))
            
        sm1 = df[df['eng'] == 'SM1_SM3']
        if len(sm1) > 0:
            print("\n=== SM1/SM3 ENGINE LIVE STATS (SEP-OCT 2026) ===")
            print(f"Total Trades: {len(sm1)}")
            print(f"Win Rate: {sm1['win'].sum()/len(sm1)*100:.1f}%")
            print(f"Net PnL: {sm1['net'].sum():.2f}")
            print(f"Avg Duration: {sm1['dur'].mean():.1f} min")
            print("\nBy Pair (PnL):")
            print(sm1.groupby('sym')['net'].sum().round(2))
        
        if len(sm1) == 0:
            print("\n=== SM1/SM3 ENGINE LIVE STATS (SEP-OCT 2026) ===")
            print("0 Trades executed by SM1/SM3 engine in this period.")

mt5.shutdown()
