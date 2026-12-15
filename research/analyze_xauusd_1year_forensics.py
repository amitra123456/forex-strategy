"""
XAU/USD 1-Year Forensic Loss Analysis Engine
=============================================
Analyzes research/xauusd_1year_forensic_trades.csv to uncover:
1. Overall In-Sample vs 100% Pure Blind OOS Performance (by Strategy & Portfolio).
2. Deep Autopsy of All Losing Trades:
   - Failure Modes (Immediate Directional Fail vs Round-Trip Reversals)
   - Maximum Favorable Excursion (MFE) distribution on losses (profit givebacks)
   - Session & Hour-of-Day loss clustering
   - Day-of-Week loss clustering
   - Directional loss skew (Long vs Short)
   - Model conviction at entry on losing trades
   - Bars held & duration analysis on losses
   - Volatility / ATR dynamics
3. Exports a 4-panel diagnostic plot: xauusd_1year_losing_forensics.png.
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BRAIN_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
CSV_PATH = PROJECT_ROOT / "research" / "xauusd_1year_forensic_trades.csv"

SPLIT_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

def compute_metrics(sub_df, capital_base=10000.0):
    if len(sub_df) == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "wr": 0.0,
            "net_pnl": 0.0, "net_r": 0.0, "pf": 0.0, "max_dd_pct": 0.0,
            "avg_trade_pnl": 0.0, "avg_win_r": 0.0, "avg_loss_r": 0.0
        }
    trades = len(sub_df)
    wins_df = sub_df[sub_df["pnl_dollar"] > 0]
    losses_df = sub_df[sub_df["pnl_dollar"] <= 0]
    wins = len(wins_df)
    losses = len(losses_df)
    wr = (wins / trades) * 100.0 if trades > 0 else 0.0
    net_pnl = sub_df["pnl_dollar"].sum()
    net_r = sub_df["pnl_r"].sum()

    gross_profit = wins_df["pnl_dollar"].sum()
    gross_loss = abs(losses_df["pnl_dollar"].sum())
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    # Max Drawdown
    equity = capital_base + sub_df["pnl_dollar"].cumsum()
    peak = equity.cummax()
    dd = (equity - peak) / peak * 100.0
    max_dd_pct = abs(dd.min()) if len(dd) > 0 else 0.0

    avg_win_r = wins_df["pnl_r"].mean() if len(wins_df) > 0 else 0.0
    avg_loss_r = losses_df["pnl_r"].mean() if len(losses_df) > 0 else 0.0

    return {
        "trades": trades, "wins": wins, "losses": losses, "wr": wr,
        "net_pnl": net_pnl, "net_r": net_r, "pf": pf, "max_dd_pct": max_dd_pct,
        "avg_trade_pnl": net_pnl / trades if trades > 0 else 0.0,
        "avg_win_r": avg_win_r, "avg_loss_r": avg_loss_r
    }

def main():
    print("=" * 95)
    print("🔍 XAU/USD 1-YEAR LOSS FORENSICS & PATTERN DISCOVERY")
    print("=" * 95)

    df = pd.read_csv(CSV_PATH)
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True)
    df.sort_values("entry_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Periods
    is_df = df[df["is_in_sample"]].copy()
    embargo_df = df[df["is_embargo"]].copy()
    oos_df = df[df["is_oos"]].copy()

    m_all = compute_metrics(df)
    m_is = compute_metrics(is_df)
    m_oos = compute_metrics(oos_df)

    print("\n--- 1. OVERALL PORTFOLIO PERFORMANCE SUMMARY ---")
    print(f"{'Metric':<25} | {'1-Year Total':<18} | {'In-Sample (Pre-2026)':<22} | {'2026 Pure OOS':<18}")
    print("-" * 90)
    print(f"{'Total Trades':<25} | {m_all['trades']:<18} | {m_is['trades']:<22} | {m_oos['trades']:<18}")
    print(f"{'Win Rate':<25} | {m_all['wr']:>5.1f}%             | {m_is['wr']:>5.1f}%                 | {m_oos['wr']:>5.1f}%")
    print(f"{'Profit Factor':<25} | {m_all['pf']:>5.2f}              | {m_is['pf']:>5.2f}                 | {m_oos['pf']:>5.2f}")
    print(f"{'Net Profit ($)':<25} | +${m_all['net_pnl']:>8.2f}         | +${m_is['net_pnl']:>8.2f}            | +${m_oos['net_pnl']:>8.2f}")
    print(f"{'Net Return (R)':<25} | +{m_all['net_r']:>6.1f} R           | +{m_is['net_r']:>6.1f} R              | +{m_oos['net_r']:>6.1f} R")
    print(f"{'Max Drawdown':<25} | -{m_all['max_dd_pct']:>5.2f}%            | -{m_is['max_dd_pct']:>5.2f}%               | -{m_oos['max_dd_pct']:>5.2f}%")
    print(f"{'Avg Win / Loss (R)':<25} | +{m_all['avg_win_r']:.2f}R / {m_all['avg_loss_r']:.2f}R   | +{m_is['avg_win_r']:.2f}R / {m_is['avg_loss_r']:.2f}R      | +{m_oos['avg_win_r']:.2f}R / {m_oos['avg_loss_r']:.2f}R")

    print("\n--- 2. BREAKDOWN BY SUB-ENGINE ---")
    for strat in ["M1_M3_MOMENTUM", "SM1_SWING_ALPHA"]:
        sub_all = df[df["strategy"] == strat]
        sub_is = is_df[is_df["strategy"] == strat]
        sub_oos = oos_df[oos_df["strategy"] == strat]
        ma = compute_metrics(sub_all)
        mi = compute_metrics(sub_is)
        mo = compute_metrics(sub_oos)
        print(f"\n▶ Strategy: {strat}")
        print(f"   1-Year: {ma['trades']} trades | {ma['wr']:.1f}% WR | PF {ma['pf']:.2f} | Net: +${ma['net_pnl']:.2f} (+{ma['net_r']:.1f}R)")
        print(f"   In-Sample: {mi['trades']} trades | {mi['wr']:.1f}% WR | PF {mi['pf']:.2f} | Net: +${mi['net_pnl']:.2f} (+{mi['net_r']:.1f}R)")
        print(f"   2026 OOS:  {mo['trades']} trades | {mo['wr']:.1f}% WR | PF {mo['pf']:.2f} | Net: +${mo['net_pnl']:.2f} (+{mo['net_r']:.1f}R)")

    # =========================================================================
    # LOSING TRADES AUTOPSY
    # =========================================================================
    losing_trades = df[df["pnl_dollar"] <= 0].copy()
    total_losses = len(losing_trades)
    print("\n" + "=" * 95)
    print(f"💀 FORENSIC AUTOPSY OF LOSING TRADES (Total Losses: {total_losses} / {len(df)} trades | Loss Rate: {total_losses/len(df)*100:.1f}%)")
    print(f"   Total Dollar Capital Lost: -${abs(losing_trades['pnl_dollar'].sum()):.2f} (-{abs(losing_trades['pnl_r'].sum()):.1f} R)")
    print("=" * 95)

    # 1. Failure Modes
    fm_counts = losing_trades["failure_mode"].value_counts()
    print("\n[PATTERN 1: FAILURE MODE ANATOMY]")
    for fm, cnt in fm_counts.items():
        pct = (cnt / total_losses) * 100.0
        fm_loss = abs(losing_trades[losing_trades["failure_mode"] == fm]["pnl_dollar"].sum())
        print(f"   • {fm:<30} : {cnt:>2} losses ({pct:>5.1f}%) | -${fm_loss:>7.2f}")

    # 2. MFE Distribution on Losses (Profit Givebacks)
    print("\n[PATTERN 2: MAXIMUM FAVORABLE EXCURSION (MFE) ON LOSING TRADES]")
    mfe_05 = len(losing_trades[losing_trades["mfe_r"] >= 0.5])
    mfe_08 = len(losing_trades[losing_trades["mfe_r"] >= 0.8])
    mfe_10 = len(losing_trades[losing_trades["mfe_r"] >= 1.0])
    mfe_15 = len(losing_trades[losing_trades["mfe_r"] >= 1.5])
    print(f"   • Reached >= +0.5 R before reversal : {mfe_05:>2} / {total_losses} ({mfe_05/total_losses*100:.1f}%)")
    print(f"   • Reached >= +0.8 R before reversal : {mfe_08:>2} / {total_losses} ({mfe_08/total_losses*100:.1f}%)")
    print(f"   • Reached >= +1.0 R before reversal : {mfe_10:>2} / {total_losses} ({mfe_10/total_losses*100:.1f}%) [Full Round-Trips!]")
    print(f"   • Reached >= +1.5 R before reversal : {mfe_15:>2} / {total_losses} ({mfe_15/total_losses*100:.1f}%)")
    print(f"   • Immediate Directional Fail (<0.5R): {total_losses - mfe_05:>2} / {total_losses} ({(total_losses - mfe_05)/total_losses*100:.1f}%)")

    # 3. Session Distribution on Losses
    print("\n[PATTERN 3: SESSION DISTRIBUTION OF LOSSES]")
    sess_losses = losing_trades.groupby("entry_session").agg(
        losses=("trade_id", "count"),
        total_lost=("pnl_dollar", lambda x: abs(x.sum())),
        avg_mfe_r=("mfe_r", "mean")
    )
    sess_all = df.groupby("entry_session").agg(total_trades=("trade_id", "count"))
    sess_merged = sess_losses.join(sess_all)
    sess_merged["loss_rate"] = (sess_merged["losses"] / sess_merged["total_trades"]) * 100.0
    print(sess_merged[["total_trades", "losses", "loss_rate", "total_lost", "avg_mfe_r"]])

    # 4. Hourly Clustering
    print("\n[PATTERN 4: TOP HOURLY LOSS CLUSTERS (UTC)]")
    hour_losses = losing_trades.groupby("entry_hour").agg(
        losses=("trade_id", "count"),
        total_lost=("pnl_dollar", lambda x: abs(x.sum())),
        round_trips=("mfe_r", lambda x: (x >= 0.8).sum())
    ).sort_values("losses", ascending=False)
    print(hour_losses.head(8))

    # 5. Day of Week Losses
    print("\n[PATTERN 5: DAY OF WEEK LOSS DISTRIBUTION]")
    dow_losses = losing_trades.groupby("entry_day").agg(
        losses=("trade_id", "count"),
        total_lost=("pnl_dollar", lambda x: abs(x.sum()))
    )
    dow_all = df.groupby("entry_day").agg(total=("trade_id", "count"))
    dow_merged = dow_losses.join(dow_all)
    dow_merged["loss_rate"] = (dow_merged["losses"] / dow_merged["total"]) * 100.0
    print(dow_merged[["total", "losses", "loss_rate", "total_lost"]])

    # 6. Directional Bias of Losses
    print("\n[PATTERN 6: DIRECTIONAL LOSS SKEW (BUY vs SELL)]")
    dir_losses = losing_trades.groupby(["strategy", "direction"]).agg(
        losses=("trade_id", "count"),
        total_lost=("pnl_dollar", lambda x: abs(x.sum())),
        avg_mfe=("mfe_r", "mean")
    )
    dir_all = df.groupby(["strategy", "direction"]).agg(total=("trade_id", "count"))
    dir_merged = dir_losses.join(dir_all)
    dir_merged["loss_rate"] = (dir_merged["losses"] / dir_merged["total"]) * 100.0
    print(dir_merged[["total", "losses", "loss_rate", "total_lost", "avg_mfe"]])

    # 7. Holding Duration on Losses
    print("\n[PATTERN 7: HOLDING DURATION & BARS HELD ON LOSSES]")
    bars_summary = losing_trades.groupby("exit_reason").agg(
        count=("trade_id", "count"),
        avg_bars=("bars_held", "mean"),
        min_bars=("bars_held", "min"),
        max_bars=("bars_held", "max"),
        avg_loss=("pnl_dollar", "mean")
    )
    print(bars_summary)

    # 8. Model Conviction on Losses
    print("\n[PATTERN 8: ENTRY CONVICTION DISTRIBUTION ON LOSSES]")
    losing_trades["conviction_tier"] = pd.cut(
        losing_trades["entry_p_alpha"],
        bins=[0.0, 0.35, 0.40, 0.45, 0.50, 1.0],
        labels=["<0.35 (Low)", "0.35-0.40 (Borderline)", "0.40-0.45 (Moderate)", "0.45-0.50 (High)", ">0.50 (Elite)"]
    )
    print(losing_trades["conviction_tier"].value_counts(sort=False))

    # =========================================================================
    # GENERATE 4-PANEL DIAGNOSTIC CHART
    # =========================================================================
    print("\nGenerating 4-panel forensic diagnostic chart...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panel 1: Cumulative Equity Curve (IS vs OOS)
    ax1 = axes[0, 0]
    df["cum_dollar"] = df["pnl_dollar"].cumsum()
    ax1.plot(df["entry_time"], df["cum_dollar"], color="#10B981", lw=2.2, label="XAU/USD Portfolio Equity")
    ax1.axvline(SPLIT_CUTOFF, color="#EF4444", ls="--", lw=1.5, label="In-Sample Cutoff (Dec 24, 2025)")
    ax1.axvline(OOS_START, color="#3B82F6", ls=":", lw=1.5, label="100% Pure OOS Start (Jan 01, 2026)")
    ax1.axhline(0, color="gray", ls="-", alpha=0.5)
    ax1.fill_between(df["entry_time"], 0, df["cum_dollar"], color="#10B981", alpha=0.1)
    ax1.set_title("XAU/USD 1-Year Cumulative Net Equity ($10k base)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Net P/L ($)", fontsize=11)
    ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("${x:,.0f}"))
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Failure Modes Pie / Bar Chart
    ax2 = axes[0, 1]
    fm_labels = [f"{k}\n({v} trades)" for k, v in fm_counts.items()]
    colors = ["#EF4444", "#F59E0B", "#6366F1", "#8B5CF6", "#EC4899"]
    ax2.bar(fm_counts.index, fm_counts.values, color=colors[:len(fm_counts)], edgecolor="black", alpha=0.85)
    ax2.set_title("Losing Trades Breakdown by Failure Mode", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Loss Count", fontsize=11)
    ax2.set_xticklabels([k.replace("_", "\n") for k in fm_counts.index], fontsize=9, rotation=15)
    for i, v in enumerate(fm_counts.values):
        ax2.text(i, v + 0.3, f"{v} ({v/total_losses*100:.1f}%)", ha="center", fontsize=9, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)

    # Panel 3: MFE (Peak Floating Profit) on Losing Trades (Round-Trip Anatomy)
    ax3 = axes[1, 0]
    ax3.hist(losing_trades["mfe_r"], bins=np.arange(0, 2.5, 0.15), color="#F59E0B", edgecolor="black", alpha=0.85)
    ax3.axvline(0.5, color="#3B82F6", ls="--", lw=1.5, label="+0.5R Floating Threshold")
    ax3.axvline(0.8, color="#10B981", ls="--", lw=1.5, label="+0.8R Alpha Flip Trigger")
    ax3.axvline(1.0, color="#EF4444", ls="--", lw=1.5, label="+1.0R Alpha Decay Trigger")
    ax3.set_title("MFE (Peak Profit Reached) on Losing Trades (Round-Trip Anatomy)", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Peak Favorable Excursion (R multiples)", fontsize=11)
    ax3.set_ylabel("Loss Count", fontsize=11)
    ax3.legend(loc="upper right", fontsize=10)
    ax3.grid(True, alpha=0.3)

    # Panel 4: Loss Clustering by UTC Hour of Day
    ax4 = axes[1, 1]
    all_hours = pd.DataFrame({"hour": range(24)})
    h_cnt = losing_trades["entry_hour"].value_counts().reset_index()
    h_cnt.columns = ["hour", "losses"]
    h_merged = all_hours.merge(h_cnt, on="hour", how="left").fillna(0)

    ax4.bar(h_merged["hour"], h_merged["losses"], color="#EF4444", edgecolor="black", alpha=0.8)
    ax4.axvspan(13, 16, color="purple", alpha=0.15, label="US Macro News / London Fix Blackout")
    ax4.set_title("XAU/USD Loss Distribution by UTC Hour of Entry", fontsize=13, fontweight="bold")
    ax4.set_xlabel("UTC Hour", fontsize=11)
    ax4.set_ylabel("Number of Losses", fontsize=11)
    ax4.set_xticks(range(0, 24, 2))
    ax4.legend(loc="upper right", fontsize=9)
    ax4.grid(True, axis="y", alpha=0.3)

    plot_path = BRAIN_DIR / "xauusd_1year_losing_forensics.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved diagnostic plot to: {plot_path}")

if __name__ == "__main__":
    main()
