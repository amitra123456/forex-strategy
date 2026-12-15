import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timezone

mt5.initialize()
deals = mt5.history_deals_get(datetime(2026, 9, 1, tzinfo=timezone.utc), datetime.now(timezone.utc))

t_map = {}
for d in deals:
    if d.entry == 0:
        t_map[d.position_id] = {'sym': d.symbol, 'time': d.time}

results = []
for d in deals:
    if d.entry == 1 and d.position_id in t_map:
        net = d.profit + d.commission + d.swap
        results.append({'sym': t_map[d.position_id]['sym'], 'net': net, 'win': 1 if net > 0 else 0})

if results:
    df = pd.DataFrame(results)
    weeks = 36.0 / 7.0
    
    overall_pnl = df['net'].sum()
    overall_weekly = overall_pnl / weeks
    
    avg_win = df[df['net'] > 0]['net'].mean() if len(df[df['net'] > 0]) > 0 else 0
    avg_loss = abs(df[df['net'] <= 0]['net'].mean()) if len(df[df['net'] <= 0]) > 0 else 0
    win_rate = df['win'].sum() / len(df)
    exp_per_trade = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
    
    print("=== WEEKLY EXPECTANCY METRICS (Based on last 36 Days) ===")
    print(f"Overall Expectancy per Trade: ")
    print(f"Overall Weekly PnL Expectancy:  / week\n")
    
    print("--- BREAKDOWN BY PAIR ---")
    for sym in df['sym'].unique():
        pdf = df[df['sym'] == sym]
        trades = len(pdf)
        pnl = pdf['net'].sum()
        wk_pnl = pnl / weeks
        wk_trades = trades / weeks
        
        p_avg_win = pdf[pdf['net'] > 0]['net'].mean() if len(pdf[pdf['net'] > 0]) > 0 else 0
        p_avg_loss = abs(pdf[pdf['net'] <= 0]['net'].mean()) if len(pdf[pdf['net'] <= 0]) > 0 else 0
        p_wr = pdf['win'].sum() / trades
        p_exp = (p_wr * p_avg_win) - ((1 - p_wr) * p_avg_loss)
        
        print(f"{sym:6s} | Exp/Trade:  | Trades/Wk: {wk_trades:4.1f} | Weekly PnL: ")
mt5.shutdown()
