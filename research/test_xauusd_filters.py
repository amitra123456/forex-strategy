"""
Test Filter Scenarios on XAUUSD
"""
import pandas as pd
import numpy as np

df = pd.read_csv('research/xauusd_trade_forensics.csv')
print("=== BASELINE PERFORMANCE ===")
wins = df[df['pnl_dollar'] > 0]
losses = df[df['pnl_dollar'] < 0]
gross_win = wins['pnl_dollar'].sum()
gross_loss = abs(losses['pnl_dollar'].sum())
pf = gross_win / gross_loss if gross_loss > 0 else np.nan
print(f"Total Trades: {len(df)} | Wins: {len(wins)} | Losses: {len(losses)} | WR: {len(wins)/len(df)*100:.1f}% | PnL: ${df['pnl_dollar'].sum():.2f} | PF: {pf:.2f}")

# Scenario 1: News / Session filter (no entry during 13, 14, 15 UTC)
print("\n=== SCENARIO 1: Block US Morning / News Window (13:00 - 16:00 UTC) ===")
df1 = df[~df['hour_utc'].isin([13, 14, 15])].copy()
w1 = df1[df1['pnl_dollar'] > 0]; l1 = df1[df1['pnl_dollar'] < 0]
gw1 = w1['pnl_dollar'].sum(); gl1 = abs(l1['pnl_dollar'].sum())
pf1 = gw1 / gl1 if gl1 > 0 else np.nan
print(f"Trades: {len(df1)} | Wins: {len(w1)} | Losses: {len(l1)} | WR: {len(w1)/len(df1)*100:.1f}% | PnL: ${df1['pnl_dollar'].sum():.2f} | PF: {pf1:.2f}")

# Scenario 2: Trend Alignment / Falling Knife Filter
# When buying, require dist_ema50 >= -1.0 (do not buy when > 1.0 ATR below 50 EMA)
print("\n=== SCENARIO 2: Falling Knife Filter (BUY requires dist_ema50 >= -1.0) ===")
df2 = df[~((df['direction'] == 'BUY') & (df['dist_ema50'] < -1.0))].copy()
w2 = df2[df2['pnl_dollar'] > 0]; l2 = df2[df2['pnl_dollar'] < 0]
gw2 = w2['pnl_dollar'].sum(); gl2 = abs(l2['pnl_dollar'].sum())
pf2 = gw2 / gl2 if gl2 > 0 else np.nan
print(f"Trades: {len(df2)} | Wins: {len(w2)} | Losses: {len(l2)} | WR: {len(w2)/len(df2)*100:.1f}% | PnL: ${df2['pnl_dollar'].sum():.2f} | PF: {pf2:.2f}")

# Scenario 3: Falling Knife Filter with VWAP discount bounded: -1.5 <= dist_vwap <= 0.30
print("\n=== SCENARIO 3: Bounded VWAP Discount (-1.5 <= dist_vwap <= 0.30) ===")
df3 = df[~((df['direction'] == 'BUY') & (df['dist_vwap'] < -1.5))].copy()
w3 = df3[df3['pnl_dollar'] > 0]; l3 = df3[df3['pnl_dollar'] < 0]
gw3 = w3['pnl_dollar'].sum(); gl3 = abs(l3['pnl_dollar'].sum())
pf3 = gw3 / gl3 if gl3 > 0 else np.nan
print(f"Trades: {len(df3)} | Wins: {len(w3)} | Losses: {len(l3)} | WR: {len(w3)/len(df3)*100:.1f}% | PnL: ${df3['pnl_dollar'].sum():.2f} | PF: {pf3:.2f}")

# Scenario 4: Combined Filter (No US News 13-15 UTC + Bounded VWAP dist_vwap >= -1.5)
print("\n=== SCENARIO 4: Combined (No US News 13-15 UTC + Bounded VWAP dist_vwap >= -1.5) ===")
df4 = df[(~df['hour_utc'].isin([13, 14, 15])) & ~((df['direction'] == 'BUY') & (df['dist_vwap'] < -1.5))].copy()
w4 = df4[df4['pnl_dollar'] > 0]; l4 = df4[df4['pnl_dollar'] < 0]
gw4 = w4['pnl_dollar'].sum(); gl4 = abs(l4['pnl_dollar'].sum())
pf4 = gw4 / gl4 if gl4 > 0 else np.nan
print(f"Trades: {len(df4)} | Wins: {len(w4)} | Losses: {len(l4)} | WR: {len(w4)/len(df4)*100:.1f}% | PnL: ${df4['pnl_dollar'].sum():.2f} | PF: {pf4:.2f}")

# Scenario 5: Asian & London Session Only (00:00 - 12:00 UTC)
print("\n=== SCENARIO 5: Asian & Early European Only (00:00 - 12:00 UTC) ===")
df5 = df[df['hour_utc'] < 12].copy()
w5 = df5[df5['pnl_dollar'] > 0]; l5 = df5[df5['pnl_dollar'] < 0]
gw5 = w5['pnl_dollar'].sum(); gl5 = abs(l5['pnl_dollar'].sum())
pf5 = gw5 / gl5 if gl5 > 0 else np.nan
print(f"Trades: {len(df5)} | Wins: {len(w5)} | Losses: {len(l5)} | WR: {len(w5)/len(df5)*100:.1f}% | PnL: ${df5['pnl_dollar'].sum():.2f} | PF: {pf5:.2f}")

# Scenario 6: Pure Asia Session (00:00 - 07:00 UTC)
print("\n=== SCENARIO 6: Pure Asia Session (00:00 - 07:00 UTC) ===")
df6 = df[df['hour_utc'] < 7].copy()
w6 = df6[df6['pnl_dollar'] > 0]; l6 = df6[df6['pnl_dollar'] < 0]
gw6 = w6['pnl_dollar'].sum(); gl6 = abs(l6['pnl_dollar'].sum())
pf6 = gw6 / gl6 if gl6 > 0 else np.nan
print(f"Trades: {len(df6)} | Wins: {len(w6)} | Losses: {len(l6)} | WR: {len(w6)/len(df6)*100:.1f}% | PnL: ${df6['pnl_dollar'].sum():.2f} | PF: {pf6:.2f}")
