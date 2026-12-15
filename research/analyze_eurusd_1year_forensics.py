import sys
import os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import shutil
import json

# Load trades
csv_path = 'research/eurusd_1year_forensic_trades.csv'
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
df = pd.read_csv(csv_path)
df['entry_time'] = pd.to_datetime(df['entry_time'])
df['exit_time'] = pd.to_datetime(df['exit_time'])
df = df.sort_values('exit_time').reset_index(drop=True)

# Portfolio equity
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
net_r = df['pnl_r'].sum()
avg_win = wins['pnl_dollar'].mean()
avg_loss = abs(losses['pnl_dollar'].mean())
wl_ratio = avg_win / avg_loss if avg_loss > 0 else 0
max_dd_dollar = df['drawdown_dollar'].min()
max_dd_pct = df['drawdown_pct'].min()

# Daily returns and Sharpe
df['date'] = df['exit_time'].dt.date
daily_pnl = df.groupby('date')['pnl_dollar'].sum()
daily_returns = daily_pnl / initial_capital
sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0.0

print("=" * 85)
print("🏆 EUR/USD 1-YEAR PERFORMANCE AUDIT (OCTOBER 2025 - OCTOBER 2026)")
print("=" * 85)
print(f"Total Trades:           {total_trades}")
print(f"Winning Trades:         {len(wins)} ({win_rate:.2f}%)")
print(f"Losing Trades:          {len(losses)} ({100 - win_rate:.2f}%)")
print(f"Profit Factor:          {profit_factor:.2f}")
print(f"Net PnL:                +${net_pnl:,.2f} (+{(net_pnl/initial_capital)*100:.2f}%)")
print(f"Gross Profit / Loss:    +${gross_profit:,.2f} / -${gross_loss:,.2f}")
print(f"Net R Captured:         +{net_r:.2f} R")
print(f"Avg Win / Avg Loss:     +${avg_win:.2f} / -${avg_loss:.2f} (Payoff Ratio: {wl_ratio:.2f})")
print(f"Max Equity Drawdown:    -${abs(max_dd_dollar):,.2f} ({max_dd_pct:.2f}%)")
print(f"Annualized Sharpe:      {sharpe:.2f}")

# 1. Period Breakdown: In-Sample vs 100% Blind OOS
print("\n" + "=" * 85)
print("📊 IN-SAMPLE VS 100% BLIND OUT-OF-SAMPLE (OOS) BREAKDOWN")
print("=" * 85)
for is_oos_val, label in [(False, "In-Sample (Oct 01 - Dec 24, 2025)"), (True, "100% Pure OOS (Jan 01 - Oct 01, 2026)")]:
    sub = df[df['is_oos'] == is_oos_val]
    sub_w = sub[sub['pnl_dollar'] > 0]
    sub_l = sub[sub['pnl_dollar'] <= 0]
    gp = sub_w['pnl_dollar'].sum()
    gl = abs(sub_l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(sub_w) / len(sub) * 100.0 if len(sub) > 0 else 0
    pnl = sub['pnl_dollar'].sum()
    nr = sub['pnl_r'].sum()
    print(f"{label}:")
    print(f"   Trades: {len(sub)} | Wins: {len(sub_w)} | Losses: {len(sub_l)} | Win Rate: {wr:.1f}%")
    print(f"   Profit Factor: {pf:.2f} | Net PnL: +${pnl:,.2f} | Net R: +{nr:.2f} R")

# 2. Strategy Breakdown
print("\n" + "=" * 85)
print("⚙️ PERFORMANCE BY STRATEGY ENGINE")
print("=" * 85)
for strat, grp in df.groupby('strategy'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    pnl = grp['pnl_dollar'].sum()
    nr = grp['pnl_r'].sum()
    aw = w['pnl_dollar'].mean() if len(w) > 0 else 0
    al = abs(l['pnl_dollar'].mean()) if len(l) > 0 else 0
    print(f"{strat}:")
    print(f"   Trades: {len(grp)} | Wins: {len(w)} | Losses: {len(l)} | Win Rate: {wr:.1f}%")
    print(f"   Profit Factor: {pf:.2f} | Net PnL: +${pnl:,.2f} | Net R: +{nr:.2f} R | Avg Win: ${aw:.2f} | Avg Loss: ${al:.2f}")

# =============================================================================
# 3. LOSING TRADES FORENSIC DEEP-DIVE
# =============================================================================
print("\n" + "=" * 85)
print("🔬 LOSING TRADES FORENSIC DEEP DIVE (N = {})".format(len(losses)))
print("=" * 85)

# A. Exit Reason Analysis
print("\n--- A. EXIT REASONS ON LOSING TRADES ---")
loss_exit_reasons = losses['exit_reason'].value_counts()
for r, count in loss_exit_reasons.items():
    sub = losses[losses['exit_reason'] == r]
    total_loss_dollar = sub['pnl_dollar'].sum()
    avg_l = sub['pnl_dollar'].mean()
    share = (count / len(losses)) * 100.0
    print(f"   {r:<15}: {count:>3} trades ({share:>5.1f}%) | Total Loss: -${abs(total_loss_dollar):>8.2f} | Avg Loss: -${abs(avg_l):>6.2f}")

# B. Speed to Stop / Holding Duration Analysis
print("\n--- B. TIME DYNAMICS: SPEED TO LOSS & HOLDING DURATION ---")
print(f"   Average Bars Held on Wins:     {wins['bars_held'].mean():.1f} bars ({wins['bars_held'].mean()*15:.1f} mins)")
print(f"   Average Bars Held on Losses:   {losses['bars_held'].mean():.1f} bars ({losses['bars_held'].mean()*15:.1f} mins)")
print(f"   Median Bars Held on Losses:    {losses['bars_held'].median():.1f} bars")

fast_knives = losses[losses['bars_held'] <= 3]
medium_losses = losses[(losses['bars_held'] > 3) & (losses['bars_held'] <= 8)]
slow_bleeders = losses[losses['bars_held'] > 8]
print(f"   'Immediate Knives' (<= 3 bars / <= 45m): {len(fast_knives)} trades ({len(fast_knives)/len(losses)*100:.1f}%)")
print(f"   'Standard Loss'    (4 - 8 bars / 1-2 hrs):  {len(medium_losses)} trades ({len(medium_losses)/len(losses)*100:.1f}%)")
print(f"   'Slow Bleeders'    (> 8 bars / > 2 hrs):    {len(slow_bleeders)} trades ({len(slow_bleeders)/len(losses)*100:.1f}%)")

# C. Maximum Favorable Excursion (MFE): Did losing trades go green first?
print("\n--- C. ADVERSE EXCURSION FORENSICS (MFE ON LOSING TRADES) ---")
mfe_losses = losses['mfe_r']
print(f"   Average Peak Floating Profit on Losing Trades: +{mfe_losses.mean():.2f} R (+{losses['mfe_pips'].mean():.1f} pips)")
print(f"   Median Peak Floating Profit on Losing Trades:  +{mfe_losses.median():.2f} R")

mfe_zero = losses[losses['mfe_r'] < 0.2]
mfe_minor = losses[(losses['mfe_r'] >= 0.2) & (losses['mfe_r'] < 0.5)]
mfe_moderate = losses[(losses['mfe_r'] >= 0.5) & (losses['mfe_r'] < 1.0)]
mfe_high = losses[(losses['mfe_r'] >= 1.0) & (losses['mfe_r'] < 1.5)]
mfe_huge = losses[losses['mfe_r'] >= 1.5]

print(f"   Pure Knives (Peak MFE < 0.2 R):         {len(mfe_zero)} trades ({len(mfe_zero)/len(losses)*100:.1f}%) -> Immediate adverse move")
print(f"   Minor Bounce (0.2 R <= MFE < 0.5 R):    {len(mfe_minor)} trades ({len(mfe_minor)/len(losses)*100:.1f}%) -> Never reached traction")
print(f"   Substantial Run (0.5 R <= MFE < 1.0 R): {len(mfe_moderate)} trades ({len(mfe_moderate)/len(losses)*100:.1f}%) -> Reached half-target then reversed")
print(f"   Large Unrealized Win (1.0 R <= MFE < 1.5 R): {len(mfe_high)} trades ({len(mfe_high)/len(losses)*100:.1f}%) -> Was +1.0R to +1.5R before dying!")
print(f"   Massive Unrealized Win (MFE >= 1.5 R):  {len(mfe_huge)} trades ({len(mfe_huge)/len(losses)*100:.1f}%) -> Reached +1.5R+ (target was 2.5R)")

# D. Directional Bias Analysis (BUY vs SELL)
print("\n--- D. DIRECTIONAL BIAS (BUY VS SELL) ---")
for direction, grp in df.groupby('direction'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    print(f"   {direction:<4}: {len(grp):>3} trades | {len(w):>3}W / {len(l):>3}L | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net: +${net:>8.2f} | Losses Share: {len(l)/len(losses)*100:.1f}%")

# E. Temporal & Session Distribution of Losses
print("\n--- E. SESSION & TIME-OF-DAY PATTERNS OF LOSSES ---")
def get_session(hour):
    if 6 <= hour < 8: return "London Early Open (06-08 UTC)"
    elif 8 <= hour < 12: return "London Core Morning (08-12 UTC)"
    elif 12 <= hour < 14: return "London/NY Overlap Early (12-14 UTC)"
    elif 14 <= hour < 17: return "US Core Afternoon (14-17 UTC)"
    elif 17 <= hour < 19: return "London Fix / US Late (17-19 UTC)"
    else: return "Asian / Off-Hours (<06 or >19 UTC)"

df['session_bucket'] = df['entry_hour'].apply(get_session)
for sess, grp in df.groupby('session_bucket'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    print(f"   {sess:<35}: {len(grp):>3} trades | {len(w):>3}W/{len(l):>3}L | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net: +${net:>8.2f} | Losses: {len(l)}")

# F. Day of Week Patterns
print("\n--- F. DAY OF WEEK PATTERNS OF LOSSES ---")
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
for dow in dow_order:
    grp = df[df['entry_dow'] == dow]
    if len(grp) == 0: continue
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    print(f"   {dow:<9}: {len(grp):>3} trades | {len(w):>3}W/{len(l):>3}L | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net: +${net:>8.2f} | Loss Rate: {len(l)/len(grp)*100:.1f}%")

# G. Volatility / ATR Regimes at Entry
print("\n--- G. VOLATILITY / ATR REGIME AT ENTRY ---")
losses_atr = losses['entry_atr']
wins_atr = wins['entry_atr']
print(f"   Average ATR(14) at Entry on Wins:    {wins_atr.mean():.2f} pips")
print(f"   Average ATR(14) at Entry on Losses:  {losses_atr.mean():.2f} pips")

losses_ratio = losses['entry_atr_ratio']
wins_ratio = wins['entry_atr_ratio']
print(f"   Average ATR Ratio at Entry on Wins:   {wins_ratio.mean():.2f}")
print(f"   Average ATR Ratio at Entry on Losses: {losses_ratio.mean():.2f}")

# Categorize ATR ratio
df['vol_regime'] = pd.cut(df['entry_atr_ratio'], bins=[0, 0.85, 1.15, 10.0], labels=["Low Vol / Squeeze (<0.85)", "Normal Vol (0.85-1.15)", "High Vol / Expansion (>1.15)"])
for reg, grp in df.groupby('vol_regime'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    print(f"   {reg:<30}: {len(grp):>3} trades | {len(w):>3}W/{len(l):>3}L | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net: +${net:>8.2f}")

# H. MTF Trend Alignment: Countertrend vs Trend Alignment
print("\n--- H. MULTI-TIMEFRAME (D1) TREND ALIGNMENT AT ENTRY ---")
df['d1_aligned'] = ((df['direction'] == 'BUY') & (df['d1_trend'] == 'BULL')) | ((df['direction'] == 'SELL') & (df['d1_trend'] == 'BEAR'))
for aligned_val, label in [(True, "D1 Trend-Aligned Entries"), (False, "D1 Countertrend Entries")]:
    grp = df[df['d1_aligned'] == aligned_val]
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    print(f"   {label:<30}: {len(grp):>3} trades | {len(w):>3}W/{len(l):>3}L | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net: +${net:>8.2f}")

# I. ML Confidence Levels: Borderline vs High Conviction
print("\n--- I. MODEL 1 DIRECTIONAL CONFIDENCE AT ENTRY ---")
df['m1_confidence_margin'] = abs(df['p_m1'] - 0.50)
wins_conf = df[df['pnl_dollar'] > 0]['m1_confidence_margin']
losses_conf = df[df['pnl_dollar'] <= 0]['m1_confidence_margin']
print(f"   Average M1 Conviction Margin on Wins:   {wins_conf.mean():.4f}")
print(f"   Average M1 Conviction Margin on Losses: {losses_conf.mean():.4f}")

df['conf_bucket'] = pd.cut(df['m1_confidence_margin'], bins=[0, 0.08, 0.15, 1.0], labels=["Borderline (Margin < 0.08)", "Moderate (0.08 - 0.15)", "High Conviction (> 0.15)"])
for c_b, grp in df.groupby('conf_bucket'):
    w = grp[grp['pnl_dollar'] > 0]
    l = grp[grp['pnl_dollar'] <= 0]
    gp = w['pnl_dollar'].sum()
    gl = abs(l['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = len(w) / len(grp) * 100.0
    net = grp['pnl_dollar'].sum()
    print(f"   {c_b:<30}: {len(grp):>3} trades | {len(w):>3}W/{len(l):>3}L | WR: {wr:>5.1f}% | PF: {pf:>4.2f} | Net: +${net:>8.2f}")

# =============================================================================
# 4. PLOTTING VISUAL FORENSICS CHART
# =============================================================================
print("\n   Generating 4-panel visual forensics chart...")
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Equity Curve & Drawdown
ax1 = axes[0, 0]
times = [df['entry_time'].iloc[0]] + list(df['exit_time'])
equity_values = [initial_capital] + list(df['equity'])
ax1.plot(times, equity_values, color='#00C853', linewidth=2.0, label='EUR/USD Equity ($10k base)')
ax1.axhline(initial_capital, color='#888888', linestyle='--', alpha=0.7)
ax1.axvline(OOS_START, color='#D50000', linestyle=':', linewidth=1.5, label='Jan 01 2026 (Pure OOS Start)')
ax1.set_title('1-Year EUR/USD Equity Curve (Oct 2025 - Oct 2026)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Equity ($)', fontsize=10, fontweight='bold')
ax1.yaxis.set_major_formatter('${x:,.0f}')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
ax1.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
ax1.grid(True, linestyle=':', alpha=0.6)

# Panel 2: MFE on Losing Trades (How much profit was foregone?)
ax2 = axes[0, 1]
mfe_bins = [0, 0.2, 0.5, 0.8, 1.0, 1.5, 2.5]
mfe_labels = ['<0.2R\n(Knife)', '0.2-0.5R\n(Minor)', '0.5-0.8R\n(Bounce)', '0.8-1.0R\n(Half-TP)', '1.0-1.5R\n(Strong)', '>1.5R\n(Near-TP)']
mfe_counts = pd.cut(losses['mfe_r'], bins=mfe_bins, labels=mfe_labels).value_counts()[mfe_labels]
bars2 = ax2.bar(mfe_labels, mfe_counts, color=['#D50000', '#FF6D00', '#FFD600', '#AEEA00', '#00C853', '#00B0FF'], edgecolor='black', alpha=0.85)
ax2.set_title(f'Peak Floating Profit (MFE) Before Stop-Out (N={len(losses)} Losses)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Number of Losing Trades', fontsize=10, fontweight='bold')
for b in bars2:
    yval = b.get_height()
    pct = (yval / len(losses)) * 100.0
    ax2.text(b.get_x() + b.get_width()/2.0, yval + 1, f'{yval}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax2.grid(True, linestyle=':', alpha=0.6)

# Panel 3: Hour-of-Day Loss Distribution & Win Rate
ax3 = axes[1, 0]
hour_df = df.groupby('entry_hour').agg(
    total=('pnl_dollar', 'count'),
    losses=('pnl_dollar', lambda x: (x <= 0).sum()),
    net_pnl=('pnl_dollar', 'sum')
).reset_index()
hour_df['loss_rate'] = (hour_df['losses'] / hour_df['total']) * 100.0
ax3_twin = ax3.twinx()
bars3 = ax3.bar(hour_df['entry_hour'], hour_df['losses'], color='#D50000', alpha=0.7, label='Losing Trades Count')
line3 = ax3_twin.plot(hour_df['entry_hour'], hour_df['loss_rate'], color='#2979FF', linewidth=2.5, marker='o', label='Loss Rate (%)')
ax3.set_title('Loss Concentration by Entry Hour (UTC)', fontsize=12, fontweight='bold')
ax3.set_xlabel('Hour of Day (UTC)', fontsize=10, fontweight='bold')
ax3.set_ylabel('Number of Losses', fontsize=10, fontweight='bold', color='#D50000')
ax3_twin.set_ylabel('Loss Rate (%)', fontsize=10, fontweight='bold', color='#2979FF')
ax3.set_xticks(hour_df['entry_hour'])
ax3.grid(True, linestyle=':', alpha=0.6)

# Panel 4: D1 Trend Alignment Impact
ax4 = axes[1, 1]
align_data = []
for label, val in [("Trend-Aligned\n(BUY in BULL / SELL in BEAR)", True), ("Countertrend\n(BUY in BEAR / SELL in BULL)", False)]:
    grp = df[df['d1_aligned'] == val]
    w = (grp['pnl_dollar'] > 0).sum()
    l = (grp['pnl_dollar'] <= 0).sum()
    gp = grp[grp['pnl_dollar'] > 0]['pnl_dollar'].sum()
    gl = abs(grp[grp['pnl_dollar'] <= 0]['pnl_dollar'].sum())
    pf = gp / gl if gl > 0 else 99.0
    wr = (w / len(grp)) * 100.0 if len(grp) > 0 else 0
    align_data.append((label, len(grp), w, l, wr, pf))

x_pos = np.arange(len(align_data))
width = 0.35
ax4.bar(x_pos - width/2, [x[2] for x in align_data], width, label='Wins', color='#00C853', alpha=0.85)
ax4.bar(x_pos + width/2, [x[3] for x in align_data], width, label='Losses', color='#D50000', alpha=0.85)
ax4.set_xticks(x_pos)
ax4.set_xticklabels([f"{x[0]}\nWR: {x[4]:.1f}% | PF: {x[5]:.2f}" for x in align_data], fontsize=9, fontweight='bold')
ax4.set_title('D1 Multi-Timeframe Alignment: Wins vs. Losses', fontsize=12, fontweight='bold')
ax4.set_ylabel('Number of Trades', fontsize=10, fontweight='bold')
ax4.legend(loc='upper right', frameon=True)
ax4.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()

# Save chart
chart_path_research = 'research/eurusd_1year_losing_forensics.png'
chart_path_artifact = r'C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a\eurusd_1year_losing_forensics.png'
plt.savefig(chart_path_research, dpi=300, bbox_inches='tight')
shutil.copyfile(chart_path_research, chart_path_artifact)
print(f"✅ Successfully saved forensics chart to {chart_path_research} and {chart_path_artifact}")

# Save json metrics
summary_metrics = {
    "total_trades": total_trades,
    "wins": len(wins),
    "losses": len(losses),
    "win_rate": f"{win_rate:.2f}%",
    "profit_factor": round(profit_factor, 2),
    "net_pnl": round(net_pnl, 2),
    "net_r": round(net_r, 2),
    "avg_win": round(avg_win, 2),
    "avg_loss": round(avg_loss, 2),
    "wl_ratio": round(wl_ratio, 2),
    "max_dd_dollar": round(max_dd_dollar, 2),
    "max_dd_pct": f"{max_dd_pct:.2f}%",
    "sharpe": round(sharpe, 2),
    "loss_speed": {
        "fast_knives_pct": f"{len(fast_knives)/len(losses)*100:.1f}%",
        "medium_pct": f"{len(medium_losses)/len(losses)*100:.1f}%",
        "slow_bleeders_pct": f"{len(slow_bleeders)/len(losses)*100:.1f}%"
    },
    "mfe_distribution": {
        "mfe_under_02r_pct": f"{len(mfe_zero)/len(losses)*100:.1f}%",
        "mfe_02_to_05r_pct": f"{len(mfe_minor)/len(losses)*100:.1f}%",
        "mfe_05_to_10r_pct": f"{len(mfe_moderate)/len(losses)*100:.1f}%",
        "mfe_over_10r_pct": f"{len(losses[losses['mfe_r']>=1.0])/len(losses)*100:.1f}%"
    }
}
with open('research/eurusd_1year_forensic_summary.json', 'w') as f:
    json.dump(summary_metrics, f, indent=4)
