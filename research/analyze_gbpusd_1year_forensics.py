"""
GBP/USD 1-Year Forensic Analysis & Losing Trades Deep Dive
=========================================================
Analyzes the 1-year trade log (research/gbpusd_1year_forensic_trades.csv)
covering In-Sample (Oct-Dec 2025), Purge Embargo (Dec 25-31, 2025), and Pure OOS (Jan-Oct 2026).
Generates detailed statistical reports and multi-panel forensic charts.
"""

import sys
import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "research" / "gbpusd_1year_forensic_trades.csv"
OUTPUT_PLOT = PROJECT_ROOT / "research" / "gbpusd_1year_losing_forensics.png"
ARTIFACT_DIR = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")

def analyze():
    df = pd.read_csv(CSV_PATH)
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    df.sort_values("exit_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    initial_capital = 10000.0
    df["cum_pnl"] = df["pnl_dollar"].cumsum()
    df["equity"] = initial_capital + df["cum_pnl"]
    df["peak_equity"] = df["equity"].cummax()
    df["drawdown_dollar"] = df["equity"] - df["peak_equity"]
    df["drawdown_pct"] = (df["drawdown_dollar"] / df["peak_equity"]) * 100.0

    total_trades = len(df)
    wins = df[df["pnl_dollar"] > 0]
    losses = df[df["pnl_dollar"] <= 0]
    win_rate = len(wins) / total_trades * 100.0
    gross_profit = wins["pnl_dollar"].sum()
    gross_loss = abs(losses["pnl_dollar"].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 99.0
    net_pnl = df["pnl_dollar"].sum()
    net_r = df["pnl_r"].sum()
    avg_win = wins["pnl_dollar"].mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses["pnl_dollar"].mean()) if len(losses) > 0 else 0.0
    wl_ratio = avg_win / avg_loss if avg_loss > 0 else 0.0
    max_dd_dollar = df["drawdown_dollar"].min()
    max_dd_pct = df["drawdown_pct"].min()

    # Daily Sharpe
    df["exit_date"] = df["exit_time"].dt.date
    daily_pnl = df.groupby("exit_date")["pnl_dollar"].sum()
    daily_returns = daily_pnl / initial_capital
    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0.0

    print("=" * 85)
    print("🏆 GBP/USD 1-YEAR PORTFOLIO AUDIT (OCTOBER 2025 - OCTOBER 2026)")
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

    # =========================================================================
    # 1. IN-SAMPLE VS 100% BLIND OOS BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 85)
    print("📊 IN-SAMPLE VS 100% BLIND OUT-OF-SAMPLE (OOS) BREAKDOWN")
    print("=" * 85)
    for spl_val, label in [
        ("IN_SAMPLE", "In-Sample (Oct 01 - Dec 24, 2025)"),
        ("EMBARGO",   "Purge Embargo (Dec 25 - Dec 31, 2025)"),
        ("OOS",       "100% Pure Blind OOS (Jan 01 - Oct 01, 2026)")
    ]:
        sub = df[df["split_label"] == spl_val]
        if len(sub) == 0: continue
        sub_w = sub[sub["pnl_dollar"] > 0]
        sub_l = sub[sub["pnl_dollar"] <= 0]
        gp = sub_w["pnl_dollar"].sum()
        gl = abs(sub_l["pnl_dollar"].sum())
        pf = gp / gl if gl > 0 else 99.0
        wr = len(sub_w) / len(sub) * 100.0
        pnl = sub["pnl_dollar"].sum()
        nr = sub["pnl_r"].sum()
        aw = sub_w["pnl_dollar"].mean() if len(sub_w) > 0 else 0.0
        al = abs(sub_l["pnl_dollar"].mean()) if len(sub_l) > 0 else 0.0
        print(f"\n{label}:")
        print(f"   Trades: {len(sub):>3} | Wins: {len(sub_w):>3} | Losses: {len(sub_l):>3} | Win Rate: {wr:>5.1f}%")
        print(f"   Profit Factor: {pf:>5.2f} | Net PnL: +${pnl:>9,.2f} | Net R: +{nr:>6.2f} R")
        print(f"   Avg Win: ${aw:>6.2f} | Avg Loss: -${al:>6.2f} | Payoff: {aw/al if al>0 else 0:.2f}")

    # =========================================================================
    # 2. STRATEGY BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 85)
    print("⚙️ PERFORMANCE BY STRATEGY ENGINE (1-YEAR TOTAL & OOS ONLY)")
    print("=" * 85)
    for strat in sorted(df["strategy"].unique()):
        grp = df[df["strategy"] == strat]
        w = grp[grp["pnl_dollar"] > 0]
        l = grp[grp["pnl_dollar"] <= 0]
        gp = w["pnl_dollar"].sum()
        gl = abs(l["pnl_dollar"].sum())
        pf = gp / gl if gl > 0 else 99.0
        wr = len(w) / len(grp) * 100.0
        pnl = grp["pnl_dollar"].sum()
        nr = grp["pnl_r"].sum()
        aw = w["pnl_dollar"].mean() if len(w) > 0 else 0
        al = abs(l["pnl_dollar"].mean()) if len(l) > 0 else 0

        # OOS only
        grp_oos = grp[grp["is_oos"]]
        w_oos = grp_oos[grp_oos["pnl_dollar"] > 0]
        l_oos = grp_oos[grp_oos["pnl_dollar"] <= 0]
        gp_oos = w_oos["pnl_dollar"].sum()
        gl_oos = abs(l_oos["pnl_dollar"].sum())
        pf_oos = gp_oos / gl_oos if gl_oos > 0 else 99.0
        wr_oos = len(w_oos) / len(grp_oos) * 100.0 if len(grp_oos) > 0 else 0
        pnl_oos = grp_oos["pnl_dollar"].sum()
        nr_oos = grp_oos["pnl_r"].sum()

        print(f"\n--- {strat} ---")
        print(f"   [1-Year Total] Trades: {len(grp):>3} | WR: {wr:>5.1f}% | PF: {pf:>5.2f} | Net: +${pnl:>9,.2f} (+{nr:>5.1f}R)")
        print(f"                  Avg Win: ${aw:>6.2f} | Avg Loss: -${al:>6.2f} | Payoff: {aw/al if al>0 else 0:.2f}")
        print(f"   [2026 OOS]     Trades: {len(grp_oos):>3} | WR: {wr_oos:>5.1f}% | PF: {pf_oos:>5.2f} | Net: +${pnl_oos:>9,.2f} (+{nr_oos:>5.1f}R)")

    # =========================================================================
    # 3. LOSING TRADES FORENSIC DEEP-DIVE
    # =========================================================================
    print("\n" + "=" * 85)
    print(f"🔬 FORENSIC DEEP DIVE INTO LOSING TRADES (N = {len(losses):,})")
    print("=" * 85)

    # A. Exit Reasons
    print("\n--- A. EXIT REASONS ON LOSING TRADES ---")
    loss_exit_reasons = losses["exit_reason"].value_counts()
    for r, count in loss_exit_reasons.items():
        sub = losses[losses["exit_reason"] == r]
        tot_l = sub["pnl_dollar"].sum()
        avg_l = sub["pnl_dollar"].mean()
        share = (count / len(losses)) * 100.0
        print(f"   {r:<15}: {count:>3} trades ({share:>5.1f}%) | Total Loss: -${abs(tot_l):>8.2f} | Avg Loss: -${abs(avg_l):>6.2f}")

    # B. Holding Duration / Speed to Stop
    print("\n--- B. TIME DYNAMICS: SPEED TO LOSS & HOLDING DURATION ---")
    print(f"   Average Bars Held on Wins:     {wins['bars_held'].mean():.1f} bars ({wins['bars_held'].mean()*15:.1f} mins)")
    print(f"   Average Bars Held on Losses:   {losses['bars_held'].mean():.1f} bars ({losses['bars_held'].mean()*15:.1f} mins)")
    print(f"   Median Bars Held on Losses:    {losses['bars_held'].median():.1f} bars")

    fast_knives = losses[losses["bars_held"] <= 3]
    medium_losses = losses[(losses["bars_held"] > 3) & (losses["bars_held"] <= 8)]
    slow_bleeders = losses[losses["bars_held"] > 8]
    print(f"   'Immediate Knives' (<= 3 bars / <= 45m): {len(fast_knives):>3} trades ({len(fast_knives)/len(losses)*100:>5.1f}%) | Loss: -${abs(fast_knives['pnl_dollar'].sum()):>8.2f}")
    print(f"   'Standard Loss'    (4 - 8 bars / 1-2 hrs):  {len(medium_losses):>3} trades ({len(medium_losses)/len(losses)*100:>5.1f}%) | Loss: -${abs(medium_losses['pnl_dollar'].sum()):>8.2f}")
    print(f"   'Slow Bleeders'    (> 8 bars / > 2 hrs):    {len(slow_bleeders):>3} trades ({len(slow_bleeders)/len(losses)*100:>5.1f}%) | Loss: -${abs(slow_bleeders['pnl_dollar'].sum()):>8.2f}")

    # C. Maximum Favorable Excursion (MFE): Did losing trades go green first?
    print("\n--- C. ADVERSE EXCURSION FORENSICS (MFE ON LOSING TRADES) ---")
    mfe_losses = losses["mfe_r"]
    print(f"   Average Peak Floating Profit on Losing Trades: +{mfe_losses.mean():.2f} R (+{losses['mfe_pips'].mean():.1f} pips)")
    print(f"   Median Peak Floating Profit on Losing Trades:  +{mfe_losses.median():.2f} R")

    mfe_zero = losses[losses["mfe_r"] < 0.2]
    mfe_minor = losses[(losses["mfe_r"] >= 0.2) & (losses["mfe_r"] < 0.5)]
    mfe_moderate = losses[(losses["mfe_r"] >= 0.5) & (losses["mfe_r"] < 1.0)]
    mfe_high = losses[(losses["mfe_r"] >= 1.0) & (losses["mfe_r"] < 1.5)]
    mfe_extreme = losses[losses["mfe_r"] >= 1.5]

    print(f"   MFE < 0.2 R (Immediate adverse drift / no profit):   {len(mfe_zero):>3} trades ({len(mfe_zero)/len(losses)*100:>5.1f}%) | Total Loss: -${abs(mfe_zero['pnl_dollar'].sum()):>8.2f}")
    print(f"   0.2 R <= MFE < 0.5 R (Minor green, never developed): {len(mfe_minor):>3} trades ({len(mfe_minor)/len(losses)*100:>5.1f}%) | Total Loss: -${abs(mfe_minor['pnl_dollar'].sum()):>8.2f}")
    print(f"   0.5 R <= MFE < 1.0 R (Moderate profit forfeited):    {len(mfe_moderate):>3} trades ({len(mfe_moderate)/len(losses)*100:>5.1f}%) | Total Loss: -${abs(mfe_moderate['pnl_dollar'].sum()):>8.2f}")
    print(f"   1.0 R <= MFE < 1.5 R (Substantial profit reversed):  {len(mfe_high):>3} trades ({len(mfe_high)/len(losses)*100:>5.1f}%) | Total Loss: -${abs(mfe_high['pnl_dollar'].sum()):>8.2f}")
    print(f"   MFE >= 1.5 R         (Massive +1.5R+ round trip):    {len(mfe_extreme):>3} trades ({len(mfe_extreme)/len(losses)*100:>5.1f}%) | Total Loss: -${abs(mfe_extreme['pnl_dollar'].sum()):>8.2f}")

    # D. Day of Week Analysis
    print("\n--- D. DAY OF WEEK DISTRIBUTION ---")
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Sunday"]
    for day in dow_order:
        sub = df[df["entry_dow"] == day]
        if len(sub) == 0: continue
        w_d = sub[sub["pnl_dollar"] > 0]
        l_d = sub[sub["pnl_dollar"] <= 0]
        gp_d = w_d["pnl_dollar"].sum()
        gl_d = abs(l_d["pnl_dollar"].sum())
        pf_d = gp_d / gl_d if gl_d > 0 else 99.0
        wr_d = len(w_d) / len(sub) * 100.0
        net_d = sub["pnl_dollar"].sum()
        print(f"   {day:<10}: {len(sub):>3} trades | Wins: {len(w_d):>3} | Losses: {len(l_d):>3} | WR: {wr_d:>5.1f}% | PF: {pf_d:>5.2f} | Net: +${net_d:>8.2f}")

    # Friday afternoon check
    fri_late = df[(df["entry_dow"] == "Friday") & (df["entry_hour"] >= 14)]
    fri_late_w = fri_late[fri_late["pnl_dollar"] > 0]
    fri_late_l = fri_late[fri_late["pnl_dollar"] <= 0]
    print(f"   >>> Friday After 14:00 UTC: {len(fri_late)} trades | Wins: {len(fri_late_w)} | Losses: {len(fri_late_l)} | WR: {len(fri_late_w)/len(fri_late)*100 if len(fri_late)>0 else 0:.1f}% | Net: ${fri_late['pnl_dollar'].sum():.2f}")

    # E. Hour of Day Distribution
    print("\n--- E. ENTRY HOUR DISTRIBUTION (UTC) ---")
    hour_stats = []
    for h in sorted(df["entry_hour"].unique()):
        sub = df[df["entry_hour"] == h]
        w_h = sub[sub["pnl_dollar"] > 0]
        l_h = sub[sub["pnl_dollar"] <= 0]
        gp_h = w_h["pnl_dollar"].sum()
        gl_h = abs(l_h["pnl_dollar"].sum())
        pf_h = gp_h / gl_h if gl_h > 0 else 99.0
        wr_h = len(w_h) / len(sub) * 100.0
        net_h = sub["pnl_dollar"].sum()
        hour_stats.append({"hour": h, "trades": len(sub), "wins": len(w_h), "losses": len(l_h), "wr": wr_h, "pf": pf_h, "net": net_h})
        print(f"   Hour {h:02d}:00 UTC: {len(sub):>3} trades | Wins: {len(w_h):>3} | Losses: {len(l_h):>3} | WR: {wr_h:>5.1f}% | PF: {pf_h:>5.2f} | Net: ${net_h:>8.2f}")

    # F. Directional Skew (BUY vs SELL)
    print("\n--- F. DIRECTIONAL SKEW (BUY vs SELL) ---")
    for d in ["BUY", "SELL"]:
        sub = df[df["direction"] == d]
        w_d = sub[sub["pnl_dollar"] > 0]
        l_d = sub[sub["pnl_dollar"] <= 0]
        gp_d = w_d["pnl_dollar"].sum()
        gl_d = abs(l_d["pnl_dollar"].sum())
        pf_d = gp_d / gl_d if gl_d > 0 else 99.0
        wr_d = len(w_d) / len(sub) * 100.0
        net_d = sub["pnl_dollar"].sum()
        print(f"   {d:<5}: {len(sub):>3} trades | Wins: {len(w_d):>3} | Losses: {len(l_d):>3} | WR: {wr_d:>5.1f}% | PF: {pf_d:>5.2f} | Net: +${net_d:>8.2f}")

    # G. Multi-Timeframe Alignment (D1 TrendNet)
    print("\n--- G. MULTI-TIMEFRAME D1 TRENDNET ALIGNMENT ---")
    df["d1_aligned"] = ((df["direction"] == "BUY") & (df["d1_trend"] == "BULL")) | ((df["direction"] == "SELL") & (df["d1_trend"] == "BEAR"))
    for aligned, lbl in [(True, "D1 Trend-Aligned (With Major Trend)"), (False, "D1 Counter-Trend (Against Major Trend)")]:
        sub = df[df["d1_aligned"] == aligned]
        w_a = sub[sub["pnl_dollar"] > 0]
        l_a = sub[sub["pnl_dollar"] <= 0]
        gp_a = w_a["pnl_dollar"].sum()
        gl_a = abs(l_a["pnl_dollar"].sum())
        pf_a = gp_a / gl_a if gl_a > 0 else 99.0
        wr_a = len(w_a) / len(sub) * 100.0
        net_a = sub["pnl_dollar"].sum()
        print(f"   {lbl:<40}: {len(sub):>3} trades | Wins: {len(w_a):>3} | Losses: {len(l_a):>3} | WR: {wr_a:>5.1f}% | PF: {pf_a:>5.2f} | Net: +${net_a:>8.2f}")

    # Strategy specific D1 alignment
    print("\n   D1 Alignment by Strategy Engine:")
    for strat in sorted(df["strategy"].unique()):
        sub_strat = df[df["strategy"] == strat]
        for aligned, lbl in [(True, "Aligned"), (False, "Counter")]:
            sub_a = sub_strat[sub_strat["d1_aligned"] == aligned]
            if len(sub_a) == 0: continue
            w = sub_a[sub_a["pnl_dollar"] > 0]
            l = sub_a[sub_a["pnl_dollar"] <= 0]
            gp = w["pnl_dollar"].sum()
            gl = abs(l["pnl_dollar"].sum())
            pf = gp / gl if gl > 0 else 99.0
            wr = len(w) / len(sub_a) * 100.0
            net = sub_a["pnl_dollar"].sum()
            print(f"      {strat:<22} [{lbl:<7}]: {len(sub_a):>3} trades | WR: {wr:>5.1f}% | PF: {pf:>5.2f} | Net: +${net:>8.2f}")

    # H. ML Conviction Margins
    print("\n--- H. ML CONVICTION MARGINS ON WINS VS LOSSES ---")
    print(f"   Wins   - Mean P(M1): {wins['p_m1'].mean():.3f} | Mean P(SM1): {wins['p_sm1'].mean():.3f} | Mean P(H1): {wins['p_h1'].mean():.3f}")
    print(f"   Losses - Mean P(M1): {losses['p_m1'].mean():.3f} | Mean P(SM1): {losses['p_sm1'].mean():.3f} | Mean P(H1): {losses['p_h1'].mean():.3f}")

    # =========================================================================
    # PLOT: 4-PANEL VISUAL FORENSICS CHART
    # =========================================================================
    print("\n" + "=" * 85)
    print("📈 GENERATING 4-PANEL VISUAL FORENSICS CHART...")
    print("=" * 85)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
    plt.subplots_adjust(hspace=0.32, wspace=0.22)

    # 1. Equity Curve
    ax1 = axes[0, 0]
    ax1.plot(df["exit_time"], df["equity"], color="#10b981", lw=2.2, label=f"Portfolio Equity (Final: ${df['equity'].iloc[-1]:,.2f})")
    ax1.axhline(10000, color="#6b7280", linestyle="--", lw=1.2, alpha=0.7)
    ax1.axvline(pd.Timestamp("2026-01-01", tz="UTC"), color="#f59e0b", linestyle="-.", lw=1.8, label="100% Pure OOS Split (2026-01-01)")
    ax1.fill_between(df["exit_time"], 10000, df["equity"], where=(df["equity"] >= 10000), color="#10b981", alpha=0.12)
    ax1.fill_between(df["exit_time"], 10000, df["equity"], where=(df["equity"] < 10000), color="#ef4444", alpha=0.15)
    ax1.set_title("Panel 1: GBP/USD 1-Year Cumulative Equity Curve ($10,000 Starting)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Account Balance ($USD)", fontsize=10)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    # 2. Peak Floating Profit (MFE) on Losing Trades
    ax2 = axes[0, 1]
    mfe_bins = [0, 0.2, 0.5, 0.8, 1.0, 1.5, 3.0]
    mfe_counts = pd.cut(losses["mfe_r"], bins=mfe_bins).value_counts().sort_index()
    mfe_labels = ["0 - 0.2R\n(Immediate Knife)", "0.2 - 0.5R\n(Minor Green)", "0.5 - 0.8R\n(Moderate)", "0.8 - 1.0R\n(Substantial)", "1.0 - 1.5R\n(Reversed)", ">= 1.5R\n(Massive Reversal)"]
    bar_colors = ["#ef4444", "#f97316", "#eab308", "#84cc16", "#06b6d4", "#8b5cf6"]
    bars = ax2.bar(mfe_labels, mfe_counts.values, color=bar_colors, edgecolor="black", lw=0.8, alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{h}\n({h/len(losses)*100:.1f}%)", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_title(f"Panel 2: Peak Floating Profit (MFE) on Losing Trades (N = {len(losses)})", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylabel("Number of Losing Trades", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6, axis="y")

    # 3. Loss Concentration by Hour of Day
    ax3 = axes[1, 0]
    h_df = pd.DataFrame(hour_stats)
    w_bar = 0.38
    x_pos = np.arange(len(h_df))
    ax3.bar(x_pos - w_bar/2, h_df["wins"], width=w_bar, color="#10b981", label="Winning Trades", edgecolor="black", lw=0.6, alpha=0.85)
    ax3.bar(x_pos + w_bar/2, h_df["losses"], width=w_bar, color="#ef4444", label="Losing Trades", edgecolor="black", lw=0.6, alpha=0.85)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"{h:02d}" for h in h_df["hour"]], fontsize=9)
    ax3.set_title("Panel 3: Trade Outcomes by Entry Hour (UTC)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel("Hour of Day (UTC)", fontsize=10)
    ax3.set_ylabel("Trade Count", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax3.legend(loc="upper right", frameon=True, fontsize=9)

    # 4. D1 TrendNet Alignment (Aligned vs Counter-trend)
    ax4 = axes[1, 1]
    align_summary = df.groupby(["strategy", "d1_aligned"])["pnl_dollar"].sum().unstack(fill_value=0)
    strat_labels = align_summary.index.tolist()
    y_pos = np.arange(len(strat_labels))
    b_height = 0.35
    ax4.barh(y_pos - b_height/2, align_summary[True], height=b_height, color="#3b82f6", label="D1 Trend-Aligned", edgecolor="black", lw=0.6, alpha=0.85)
    ax4.barh(y_pos + b_height/2, align_summary[False], height=b_height, color="#f43f5e", label="D1 Counter-Trend", edgecolor="black", lw=0.6, alpha=0.85)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(strat_labels, fontsize=9, fontweight="bold")
    ax4.axvline(0, color="#6b7280", linestyle="--", lw=1.0)
    ax4.set_title("Panel 4: Net PnL ($) by Strategy & D1 Trend Alignment", fontsize=12, fontweight="bold", pad=10)
    ax4.set_xlabel("Net PnL ($USD)", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.6, axis="x")
    ax4.legend(loc="lower right", frameon=True, fontsize=9)

    plt.suptitle("GBP/USD 1-Year Comprehensive Trading Audit & Loss Anatomy Forensics", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(OUTPUT_PLOT)
    plt.close()
    print(f"✅ Saved visual forensics plot to: {OUTPUT_PLOT}")

    # Copy to artifact directory
    if ARTIFACT_DIR.exists():
        art_dest = ARTIFACT_DIR / OUTPUT_PLOT.name
        shutil.copy(OUTPUT_PLOT, art_dest)
        print(f"✅ Copied chart to artifact directory: {art_dest}")

if __name__ == "__main__":
    analyze()
