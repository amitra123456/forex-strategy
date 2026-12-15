import pandas as pd
import MetaTrader5 as mt5

if not mt5.initialize():
    print("Failed to init MT5")
    exit(1)

start_sep = pd.Timestamp("2026-09-01 00:00:00", tz="UTC")
end_sep = pd.Timestamp("2026-09-30 23:59:59", tz="UTC")
warmup_start = pd.Timestamp("2026-08-15 00:00:00", tz="UTC")

pairs = ['USDJPY', 'GBPUSD', 'EURUSD', 'GBPJPY', 'AUDUSD', 'USDCAD', 'EURJPY', 'XAUUSD']
print(f"Checking MT5 M15 rates availability for September 2026 ({start_sep} to {end_sep}):")
for p in pairs:
    rates = mt5.copy_rates_range(p, mt5.TIMEFRAME_M15, warmup_start, end_sep)
    if rates is not None and len(rates) > 0:
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
        m_bars = df[(df['time'] >= start_sep) & (df['time'] <= end_sep)]
        t0 = m_bars['time'].iloc[0] if len(m_bars) > 0 else 'N/A'
        t1 = m_bars['time'].iloc[-1] if len(m_bars) > 0 else 'N/A'
        print(f"  {p:7s}: {len(rates)} warmup bars | {len(m_bars)} Sep bars ({t0} to {t1})")
    else:
        print(f"  {p:7s}: NO RATES RETURNED!")
