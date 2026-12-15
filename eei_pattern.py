import MetaTrader5 as mt5; import pandas as pd; import numpy as np
from datetime import datetime, timezone

mt5.initialize()
start_time = datetime(2026, 10, 4, 0, 0, 0, tzinfo=timezone.utc)
deals = mt5.history_deals_get(start_time, datetime.now(timezone.utc))

eei_entries = []
for d in deals:
    m_str = str(d.magic)
    if m_str.endswith('85') and d.entry == 0:
        eei_entries.append(d)

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

results = []
for ent in eei_entries:
    sym = ent.symbol
    direction = 'BUY' if ent.type == mt5.ORDER_TYPE_BUY else 'SELL'
    t_dt = datetime.fromtimestamp(ent.time, timezone.utc)
    
    rates_m15 = mt5.copy_rates_from(sym, mt5.TIMEFRAME_M15, t_dt, 100)
    if rates_m15 is None or len(rates_m15) < 50: continue
    
    df15 = pd.DataFrame(rates_m15)
    df15['close'] = df15['close'].astype(float)
    df15['ema20'] = df15['close'].ewm(span=20).mean()
    df15['ema50'] = df15['close'].ewm(span=50).mean()
    df15['rsi14'] = calc_rsi(df15['close'])
    
    df15['tr'] = np.maximum((df15['high'] - df15['low']), 
                            np.maximum(abs(df15['high'] - df15['close'].shift()), 
                                       abs(df15['low'] - df15['close'].shift())))
    df15['atr'] = df15['tr'].rolling(14).mean()
    
    entry_bar = df15.iloc[-1]
    
    rates_h4 = mt5.copy_rates_from(sym, mt5.TIMEFRAME_H4, t_dt, 50)
    if rates_h4 is not None and len(rates_h4) > 20:
        df4 = pd.DataFrame(rates_h4)
        df4['ema20'] = df4['close'].ewm(span=20).mean()
        h4_bar = df4.iloc[-2]
        h4_trend = 'BULLISH' if h4_bar['close'] > h4_bar['ema20'] else 'BEARISH'
    else:
        h4_trend = 'UNKNOWN'

    dist_ema50 = (entry_bar['close'] - entry_bar['ema50']) / entry_bar['atr']
    
    results.append({
        'ticket': ent.position_id,
        'sym': sym,
        'dir': direction,
        'hour': t_dt.hour,
        'rsi': entry_bar['rsi14'],
        'dist_ema50_atr': dist_ema50,
        'h4_trend': h4_trend
    })

print('=== EEI ENTRY PATTERN ANALYSIS ===')
for r in results:
    rsi_state = 'OVERBOUGHT' if r['rsi'] > 65 else ('OVERSOLD' if r['rsi'] < 35 else 'NEUTRAL')
    print(f"[{r['sym']} {r['dir']}] Hour: {r['hour']} UTC | H4 Dominant Trend: {r['h4_trend']}")
    print(f"  -> M15 RSI: {r['rsi']:.1f} ({rsi_state})")
    print(f"  -> Dist from M15 EMA50: {r['dist_ema50_atr']:.1f} ATRs")
    print(f"  -> Traded AGAINST H4 Dominant Trend? {'YES' if (r['dir']=='BUY' and r['h4_trend']=='BEARISH') or (r['dir']=='SELL' and r['h4_trend']=='BULLISH') else 'NO'}")
    print('-'*50)

mt5.shutdown()
