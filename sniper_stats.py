import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone

mt5.initialize()

start_date = datetime(2026, 9, 1, tzinfo=timezone.utc)
end_date = datetime.now(timezone.utc)

deals = mt5.history_deals_get(start_date, end_date)

if not deals:
    print("No deals found.")
else:
    trade_map = {}
    for d in deals:
        if d.entry == 0:  # Entry deal
            magic_str = str(d.magic)
            # Filter for Sniper magics (typically ending in 50 or 51)
            if magic_str.endswith('50') or magic_str.endswith('51'):
                trade_map[d.position_id] = {
                    'symbol': d.symbol,
                    'type': 'BUY' if d.type == mt5.ORDER_TYPE_BUY else 'SELL',
                    'entry_time': d.time,
                    'magic': d.magic
                }
                
    results = []
    for d in deals:
        if d.entry == 1 and d.position_id in trade_map: # Exit deal
            t = trade_map[d.position_id]
            net = d.profit + d.commission + d.swap
            dur = (d.time - t['entry_time']) / 60.0
            results.append({
                'symbol': t['symbol'],
                'net_pnl': net,
                'duration': dur,
                'win': 1 if net > 0 else 0
            })
            
    df = pd.DataFrame(results)
    if df.empty:
        print("No M15 Sniper trades executed in Sep/Oct 2026.")
    else:
        print("=== M15 SNIPER PERFORMANCE (SEP-OCT 2026) ===")
        print(f"Total Trades: {len(df)}")
        print(f"Total Net PnL: ")
        print(f"Overall Win Rate: {(df['win'].sum() / len(df)) * 100:.1f}%")
        print(f"Average Trade Duration: {df['duration'].mean():.1f} min")
        
        print("\n--- BREAKDOWN BY PAIR ---")
        summary = df.groupby('symbol').agg(
            Trades=('symbol', 'count'),
            Wins=('win', 'sum'),
            Net_PnL=('net_pnl', 'sum'),
            Avg_Duration=('duration', 'mean')
        )
        summary['Win_Rate'] = (summary['Wins'] / summary['Trades']) * 100
        summary['Win_Rate'] = summary['Win_Rate'].round(1).astype(str) + '%'
        summary['Net_PnL'] = summary['Net_PnL'].round(2)
        print(summary.to_string())
        
mt5.shutdown()
