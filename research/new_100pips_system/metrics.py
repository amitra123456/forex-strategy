"""
Performance & Risk Metrics Evaluator
Specifically tailored for the 100 pips/day target and 50 pips max drawdown constraint.
"""

import sys
from typing import Dict, List, Any
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def compute_portfolio_metrics(trades_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes rigorous portfolio-level performance and risk metrics.
    """
    if trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_pips": 0.0,
            "max_drawdown_pips": 0.0,
            "avg_pips_per_day": 0.0,
            "days_traded": 0,
            "pct_days_positive": 0.0,
            "pct_days_ge_100_pips": 0.0,
            "worst_day_pips": 0.0,
            "best_day_pips": 0.0,
            "meets_target": False,
        }
    
    df_t = trades_df.copy()
    df_t["exit_time"] = pd.to_datetime(df_t["exit_time"], utc=True)
    df_t["exit_date"] = df_t["exit_time"].dt.date
    
    total_trades = len(df_t)
    wins = df_t[df_t["pips"] > 0]
    losses = df_t[df_t["pips"] <= 0]
    
    win_rate = (len(wins) / total_trades) * 100.0 if total_trades > 0 else 0.0
    gross_win = wins["pips"].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses["pips"].sum()) if len(losses) > 0 else 0.0001
    profit_factor = gross_win / gross_loss
    total_pips = df_t["pips"].sum()
    
    # Chronological trade sequence for cumulative drawdown
    df_t.sort_values("exit_time", inplace=True)
    cum_pips = df_t["pips"].cumsum()
    peak_pips = cum_pips.cummax()
    drawdown_curve = cum_pips - peak_pips
    max_dd_pips = abs(drawdown_curve.min()) if len(drawdown_curve) > 0 else 0.0
    
    # Daily aggregation
    daily_pnl = df_t.groupby("exit_date")["pips"].sum()
    days_traded = len(daily_pnl)
    avg_pips_per_day = daily_pnl.mean() if days_traded > 0 else 0.0
    median_daily_pips = daily_pnl.median() if days_traded > 0 else 0.0
    pct_days_positive = (daily_pnl > 0).mean() * 100.0 if days_traded > 0 else 0.0
    pct_days_ge_100_pips = (daily_pnl >= 100.0).mean() * 100.0 if days_traded > 0 else 0.0
    pct_days_ge_50_pips = (daily_pnl >= 50.0).mean() * 100.0 if days_traded > 0 else 0.0
    worst_day_pips = daily_pnl.min() if days_traded > 0 else 0.0
    best_day_pips = daily_pnl.max() if days_traded > 0 else 0.0
    
    # Check if target is met: avg daily pips >= 90 (near 100) and max_dd <= 50.0
    meets_target = (avg_pips_per_day >= 90.0) and (max_dd_pips <= 50.0)
    
    return {
        "total_trades": total_trades,
        "win_rate": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_pips": round(total_pips, 1),
        "max_drawdown_pips": round(max_dd_pips, 1),
        "avg_pips_per_day": round(avg_pips_per_day, 1),
        "median_daily_pips": round(median_daily_pips, 1),
        "days_traded": days_traded,
        "pct_days_positive": round(pct_days_positive, 1),
        "pct_days_ge_100_pips": round(pct_days_ge_100_pips, 1),
        "pct_days_ge_50_pips": round(pct_days_ge_50_pips, 1),
        "worst_day_pips": round(worst_day_pips, 1),
        "best_day_pips": round(best_day_pips, 1),
        "avg_win_pips": round(wins["pips"].mean(), 1) if len(wins) > 0 else 0.0,
        "avg_loss_pips": round(abs(losses["pips"].mean()), 1) if len(losses) > 0 else 0.0,
        "meets_target": meets_target,
    }


def print_metrics_summary(m: Dict[str, Any], title: str = "PORTFOLIO PERFORMANCE REPORT"):
    print("\n" + "=" * 70)
    print(f"[REPORT] {title}")
    print("=" * 70)
    print(f"Total Trades         : {m['total_trades']:,}")
    print(f"Win Rate             : {m['win_rate']}%")
    print(f"Profit Factor        : {m['profit_factor']}")
    print(f"Total Net Pips       : {m['total_pips']:,} pips")
    print(f"MAX DRAWDOWN         : {m['max_drawdown_pips']} pips  (Target <= 50.0 pips: {'PASS' if m['max_drawdown_pips'] <= 50.0 else 'FAIL'})")
    print(f"Average Pips / Day   : {m['avg_pips_per_day']} pips/day  (Target ~100 pips/day: {'PASS' if m['avg_pips_per_day'] >= 90.0 else 'IN PROGRESS'})")
    print(f"Median Pips / Day    : {m['median_daily_pips']} pips/day")
    print(f"Days Traded          : {m['days_traded']} days")
    print(f"% Days Profitable    : {m['pct_days_positive']}%")
    print(f"% Days >= 100 Pips   : {m['pct_days_ge_100_pips']}%")
    print(f"% Days >= 50 Pips    : {m['pct_days_ge_50_pips']}%")
    print(f"Best Day             : +{m['best_day_pips']} pips")
    print(f"Worst Day            : {m['worst_day_pips']} pips")
    print(f"Average Win / Loss   : +{m['avg_win_pips']} pips / -{m['avg_loss_pips']} pips")
    print("=" * 70 + "\n")
