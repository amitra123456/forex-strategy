import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import shutil
import os

# Load simulation trades
df = pd.read_csv('research/september_2026_all_pairs_simulation_trades.csv')
df['entry_time'] = pd.to_datetime(df['entry_time'])
df['exit_time'] = pd.to_datetime(df['exit_time'])
df = df.sort_values('exit_time').reset_index(drop=True)

# Cumulative calculations
initial_capital = 10000.0
df['cum_pnl'] = df['pnl_dollar'].cumsum()
df['equity'] = initial_capital + df['cum_pnl']
df['peak_equity'] = df['equity'].cummax()
df['drawdown_dollar'] = df['equity'] - df['peak_equity']
df['drawdown_pct'] = (df['drawdown_dollar'] / df['peak_equity']) * 100.0

total_trades = len(df)
wins = df[df['pnl_dollar'] > 0]
losses = df[df['pnl_dollar'] <= 0]
win_rate = len(wins) / total_trades * 100.0
gross_profit = wins['pnl_dollar'].sum()
gross_loss = abs(losses['pnl_dollar'].sum())
profit_factor = gross_profit / gross_loss if gross_loss > 0 else 99.0
net_pnl = df['pnl_dollar'].sum()
net_return_pct = (net_pnl / initial_capital) * 100.0
net_r = df['pnl_r'].sum()
avg_win = wins['pnl_dollar'].mean()
avg_loss = abs(losses['pnl_dollar'].mean())
win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0
max_dd_dollar = df['drawdown_dollar'].min()
max_dd_pct = df['drawdown_pct'].min()

# Daily returns and Sharpe
df['date'] = df['exit_time'].dt.date
daily_pnl = df.groupby('date')['pnl_dollar'].sum()
# Assuming 22 trading days in September 2026
daily_returns = daily_pnl / initial_capital
sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0.0

print(f"Total Trades: {total_trades}")
print(f"Wins: {len(wins)}, Losses: {len(losses)}, Win Rate: {win_rate:.2f}%")
print(f"Net PnL: ${net_pnl:.2f} ({net_return_pct:.2f}%)")
print(f"Profit Factor: {profit_factor:.2f}")
print(f"Gross Profit: ${gross_profit:.2f}, Gross Loss: ${gross_loss:.2f}")
print(f"Net R: {net_r:.2f} R")
print(f"Avg Win: ${avg_win:.2f}, Avg Loss: ${avg_loss:.2f}, Ratio: {win_loss_ratio:.2f}")
print(f"Max DD: ${max_dd_dollar:.2f} ({max_dd_pct:.2f}%)")
print(f"Sharpe Ratio: {sharpe:.2f}")

# Strategy breakdown
print("\n--- STRATEGY BREAKDOWN ---")
strat_stats = {}
for strat, grp in df.groupby('strategy'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    nr = grp['pnl_r'].sum()
    aw = w['pnl_dollar'].mean() if len(w) > 0 else 0.0
    al = abs(l['pnl_dollar'].mean()) if len(l) > 0 else 0.0
    wl = aw / al if al > 0 else 0.0
    # Group DD
    grp_sorted = grp.sort_values('exit_time').copy()
    grp_sorted['cum'] = grp_sorted['pnl_dollar'].cumsum()
    grp_sorted['peak'] = grp_sorted['cum'].cummax()
    grp_dd = (grp_sorted['cum'] - grp_sorted['peak']).min()
    
    strat_stats[strat] = {
        'trades': len(grp),
        'wins': len(w),
        'losses': len(l),
        'win_rate': wr,
        'pf': pf,
        'net_pnl': net,
        'return_pct': (net / initial_capital) * 100.0,
        'net_r': nr,
        'avg_win': aw,
        'avg_loss': al,
        'wl_ratio': wl,
        'max_dd': grp_dd
    }
    print(f"{strat}: {len(grp)} trades, WR={wr:.1f}%, PF={pf:.2f}, Net=${net:.2f}, NetR={nr:.1f}R, MaxDD=${grp_dd:.2f}")

# Weekly breakdown
print("\n--- WEEKLY BREAKDOWN ---")
df['week'] = df['exit_time'].dt.isocalendar().week
week_labels = {
    36: "Week 36 (Sep 01 - Sep 06)",
    37: "Week 37 (Sep 07 - Sep 13)",
    38: "Week 38 (Sep 14 - Sep 20)",
    39: "Week 39 (Sep 21 - Sep 27)",
    40: "Week 40 (Sep 28 - Sep 30)"
}
for wk, grp in df.groupby('week'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    # Week DD
    grp_sorted = grp.sort_values('exit_time').copy()
    grp_sorted['cum'] = grp_sorted['pnl_dollar'].cumsum()
    grp_sorted['peak'] = grp_sorted['cum'].cummax()
    wk_dd = (grp_sorted['cum'] - grp_sorted['peak']).min()
    print(f"{week_labels.get(wk, f'Week {wk}')}: {len(grp)} trades, {len(w)}W/{len(l)}L, WR={wr:.1f}%, PF={pf:.2f}, Net=${net:.2f}, DD=${wk_dd:.2f}")

# Session breakdown
print("\n--- SESSION BREAKDOWN ---")
def get_session(dt):
    hour = dt.hour
    if 7 <= hour < 13:
        return 'London (07-13 UTC)'
    elif 13 <= hour < 20:
        return 'New York (13-20 UTC)'
    elif 20 <= hour < 24:
        return 'Late/Pacific (20-24 UTC)'
    else:
        return 'Asian (00-07 UTC)'

df['session'] = df['entry_time'].apply(get_session)
for sess, grp in df.groupby('session'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    share = (net / net_pnl) * 100.0 if net_pnl > 0 else 0.0
    print(f"{sess}: {len(grp)} trades, {len(w)}W/{len(l)}L, WR={wr:.1f}%, PF={pf:.2f}, Net=${net:.2f} ({share:.1f}%)")

# Exit reasons
print("\n--- EXIT REASONS ---")
for reason, grp in df.groupby('exit_reason'):
    w = grp[grp['pnl_dollar'] > 0]
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    avg = grp['pnl_dollar'].mean()
    print(f"{reason}: {len(grp)} trades, WR={wr:.1f}%, Net=${net:.2f}, Avg=${avg:.2f}")

# --- PLOTTING HIGH-RESOLUTION DUAL SUBPLOT EQUITY CURVE ---
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)

# Top: Equity Curve
times = [df['entry_time'].iloc[0]] + list(df['exit_time'])
equity_values = [initial_capital] + list(df['equity'])

ax1.plot(times, equity_values, color='#00C853', linewidth=2.0, label='Portfolio Equity ($10k base)')
ax1.fill_between(times, initial_capital, equity_values, color='#00C853', alpha=0.15)
ax1.axhline(initial_capital, color='#888888', linestyle='--', alpha=0.7, label='Initial Balance ($10,000)')

# Highlight Peak Equity
peak_val = df['equity'].max()
peak_time = df.loc[df['equity'] == peak_val, 'exit_time'].iloc[0]
ax1.scatter([peak_time], [peak_val], color='#FFD700', s=80, zorder=5, label=f'Peak Equity: ${peak_val:,.2f}')

ax1.set_title('Antigravity Institutional Portfolio — 100% Blind OOS September 2026 Audit\n(Strict Zero-Leakage: All 8 Pairs Trained Prior to Jan 2026 with 7-Day Purge Embargo)', fontsize=14, fontweight='bold', pad=15)
ax1.set_ylabel('Account Equity ($)', fontsize=12, fontweight='bold')
ax1.yaxis.set_major_formatter('${x:,.0f}')
ax1.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
ax1.grid(True, linestyle=':', alpha=0.6)

# Performance Text Box
textstr = '\n'.join((
    f'Net Return: +{net_return_pct:.2f}% (+${net_pnl:,.2f})',
    f'Profit Factor: {profit_factor:.2f}',
    f'Win Rate: {win_rate:.1f}% ({len(wins)}W / {len(losses)}L)',
    f'Net R Captured: +{net_r:.2f} R',
    f'Sharpe Ratio: {sharpe:.2f}',
    f'Max Drawdown: -{abs(max_dd_pct):.2f}% (-${abs(max_dd_dollar):,.2f})',
    f'Trades: {total_trades} (8 Pairs Running)'
))
props = dict(boxstyle='round,pad=0.8', facecolor='#F5F5F5', edgecolor='#B0BEC5', alpha=0.95)
ax1.text(0.72, 0.05, textstr, transform=ax1.transAxes, fontsize=10, verticalalignment='bottom', bbox=props, family='monospace')

# Bottom: Underwater Drawdown
dd_times = [df['entry_time'].iloc[0]] + list(df['exit_time'])
dd_values = [0.0] + list(df['drawdown_pct'])

ax2.plot(dd_times, dd_values, color='#D50000', linewidth=1.5, label='Drawdown (%)')
ax2.fill_between(dd_times, 0, dd_values, color='#D50000', alpha=0.3)
ax2.axhline(0, color='#888888', linestyle='--', alpha=0.7)
ax2.set_ylabel('Drawdown (%)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date (UTC)', fontsize=12, fontweight='bold')
ax2.yaxis.set_major_formatter('{x:.1f}%')
ax2.set_ylim([min(dd_values) * 1.25, 0.5])
ax2.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9)
ax2.grid(True, linestyle=':', alpha=0.6)

# Date formatting
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
fig.autofmt_xdate()

plt.tight_layout()

# Save image
out_img_research = 'research/september_2026_equity_curve.png'
out_img_artifact = r'C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\september_2026_equity_curve.png'

plt.savefig(out_img_research, dpi=300, bbox_inches='tight')
shutil.copyfile(out_img_research, out_img_artifact)
print(f"Successfully generated and saved equity curve to {out_img_research} and {out_img_artifact}")
