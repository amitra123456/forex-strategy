import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone, timedelta

mt5.initialize()

now_utc = datetime.now(timezone.utc)
# EST midnight is UTC 04:00 (approx)
today_start = datetime(2026, 10, 7, 0, 0, 0, tzinfo=timezone.utc) # Let's use UTC midnight to be safe, covers all of Oct 7

deals = mt5.history_deals_get(today_start, now_utc)

if not deals:
    print("No trades found for today.")
else:
    t_map = {}
    for d in deals:
        if d.entry == 0:
            t_map[d.position_id] = {'sym': d.symbol, 'time': d.time, 'type': 'BUY' if d.type == 0 else 'SELL', 'lots': d.volume, 'magic': d.magic}

    results = []
    for d in deals:
        if d.entry == 1 and d.position_id in t_map:
            t = t_map[d.position_id]
            net = d.profit + d.commission + d.swap
            dur = (d.time - t['time']) / 60.0
            results.append({
                'sym': t['sym'],
                'type': t['type'],
                'lots': t['lots'],
                'net': net,
                'dur': dur,
                'win': 1 if net > 0 else 0,
                'magic': t['magic']
            })

    if results:
        df = pd.DataFrame(results)
        total_pnl = df['net'].sum()
        total_trades = len(df)
        wins = df['win'].sum()
        win_rate = (wins / total_trades) * 100
        
        avg_win = df[df['net'] > 0]['net'].mean() if wins > 0 else 0
        avg_loss = df[df['net'] <= 0]['net'].mean() if (total_trades - wins) > 0 else 0
        
        print("=== TODAY's TRADE STATS (Oct 7) ===")
        print(f"Total Trades: {total_trades}")
        print(f"Win Rate: {win_rate:.1f}% ({wins}W / {total_trades - wins}L)")
        print(f"Net PnL: ")
        print(f"Avg Win:  | Avg Loss: ")
        if abs(avg_loss) > 0:
            print(f"Risk/Reward Ratio: {avg_win / abs(avg_loss):.2f}")
        print(f"Avg Duration: {df['dur'].mean():.1f} min")
        
        print("\n--- BREAKDOWN BY PAIR ---")
        summary = df.groupby('sym').agg(
            Trades=('sym', 'count'),
            Wins=('win', 'sum'),
            Net_PnL=('net', 'sum')
        )
        summary['Win_Rate'] = (summary['Wins'] / summary['Trades']) * 100
        summary['Win_Rate'] = summary['Win_Rate'].round(1).astype(str) + '%'
        summary['Net_PnL'] = summary['Net_PnL'].round(2)
        print(summary.to_string())
    else:
        print("No completed trades found for today yet.")

mt5.shutdown()
