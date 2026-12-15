import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import concurrent.futures

def evaluate_pair(symbol):
    end = datetime.now()
    start = end - timedelta(days=30)
    deals = mt5.history_deals_get(start, end)
    if not deals: return None
    
    trade_map = {}
    for d in deals:
        if d.symbol == symbol and d.entry == 0:
            trade_map[d.position_id] = {'in': d.time, 'price': d.price}
            
    losers_total = 0
    losers_bleed = 0
    bleed_loss = 0.0
    
    for d in deals:
        if d.symbol == symbol and d.entry == 1 and d.position_id in trade_map:
            t = trade_map[d.position_id]
            net = d.profit + d.commission + d.swap
            dur = (d.time - t['in']) / 60.0
            
            if net < 0:
                losers_total += 1
                if dur >= 30: # If trade lasted more than 30 mins (2 bars)
                    losers_bleed += 1
                    bleed_loss += net
                    
    if losers_total == 0: return None
    return {
        'Pair': symbol,
        'Total Losers': losers_total,
        'Bleed Losers (>30m)': losers_bleed,
        '% Losers that Bleed': round((losers_bleed/losers_total)*100, 1),
        'Capital Lost to Bleed': round(bleed_loss, 2)
    }

mt5.initialize()
pairs = ['USDJPY', 'GBPUSD', 'AUDUSD', 'USDCAD', 'EURJPY', 'GBPJPY', 'XAUUSD']
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=7) as executor:
    futures = [executor.submit(evaluate_pair, p) for p in pairs]
    for future in concurrent.futures.as_completed(futures):
        res = future.result()
        if res: results.append(res)
mt5.shutdown()

df = pd.DataFrame(results)
print("\n=== PARALLEL DECOUPLING EVALUATION (30-DAY MT5 HISTORY) ===")
print("Evaluating capital trapped in slow-bleeding trades (Duration > 30m) across all pairs:")
print(df.to_string(index=False))
