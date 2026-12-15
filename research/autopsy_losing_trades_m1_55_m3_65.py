"""
Forensic Autopsy of Losing Trades on EUR/USD
Configuration:
- Model 1 Threshold: Long >= 0.55, Short <= 0.45
- Model 3 Gate Cutoff: >= 0.65
- Out-of-Sample Holdout Set: Dec 2025 - Sep 2026 (20,000 bars)
- Zero Breakeven, 0.8p broker spread, Rolling Alpha Exit enabled.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from analysis.simulation_engine import run_forex_simulation
from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities
from research.causal_feature_pipeline import extract_causal_m1_features

print("=" * 85)
print("🔬 FORENSIC AUTOPSY: EUR/USD LOSING TRADES (M1=0.55/0.45, M3=0.65)")
print("=" * 85)

# 1. Load Data
df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)
symbol = "EURUSD"
pip_mult = 10000.0

# 2. Compute Probabilities
print("Generating 100% causal probabilities...")
p1 = compute_research_m1_probabilities(df, symbol, "lgbm_m1_eurusd_research.joblib")
p3_l = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=1)
p3_s = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=-1)

# 3. Extract Entry Features for Correlation
print("Extracting entry bar feature matrix...")
feat_df = extract_causal_m1_features(df, symbol)

# 4. Run Simulation
print("Executing simulation...")
trades, eq, m = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False,  # STRICT PROHIBITION IN GEMINI.md
    spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True, capital=10000.0, lot_size=0.20
)

trades_df = pd.DataFrame(trades)
n_trades = len(trades_df)
print(f"\nTotal Executed Trades: {n_trades}")
print(f"Wins: {m.get('win_count')} ({m.get('win_rate_pct')}%) | Losses: {m.get('loss_count')} ({100.0 - m.get('win_rate_pct'):.1f}%)")
print(f"Profit Factor: {m.get('profit_factor'):.2f} | Net Pips: {m.get('total_pips'):+.1f}p | Max DD: {m.get('max_dd_pct'):.2f}%")

# Tag Wins vs Losses
trades_df["is_win"] = (trades_df["pnl"] > 0).astype(int)
trades_df["is_loss"] = (trades_df["pnl"] <= 0).astype(int)
trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], utc=True)
trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"], utc=True)
trades_df["entry_hour"] = trades_df["entry_time"].dt.hour
trades_df["entry_dow"] = trades_df["entry_time"].dt.dayofweek

winners = trades_df[trades_df["is_win"] == 1]
losers = trades_df[trades_df["is_loss"] == 1]

# =============================================================================
# AUTOPSY DIMENSION 1: EXIT REASON BREAKDOWN
# =============================================================================
print("\n" + "=" * 80)
print("1. EXIT REASON BREAKDOWN (Why did the trades terminate?)")
print("=" * 80)
reason_summary = trades_df.groupby(["reason", "is_win"]).size().unstack(fill_value=0)
reason_summary["Total"] = reason_summary.sum(axis=1)
reason_summary["Win Rate (%)"] = (reason_summary.get(1, 0) / reason_summary["Total"]) * 100.0
reason_summary["Loss Count"] = reason_summary.get(0, 0)
reason_summary["Avg Loss Pips"] = [
    trades_df[(trades_df["reason"] == r) & (trades_df["is_win"] == 0)]["pips"].mean()
    for r in reason_summary.index
]
print(reason_summary[["Total", "Loss Count", "Win Rate (%)", "Avg Loss Pips"]].to_string())

# =============================================================================
# AUTOPSY DIMENSION 2: DIRECTIONAL BIAS (Long vs Short)
# =============================================================================
print("\n" + "=" * 80)
print("2. DIRECTIONAL ASYMMETRY (Long vs Short)")
print("=" * 80)
dir_summary = trades_df.groupby("direction").agg(
    Trades=("pnl", "count"),
    Wins=("is_win", "sum"),
    Losses=("is_loss", "sum"),
    Net_Pips=("pips", "sum"),
    Avg_Pips=("pips", "mean")
)
dir_summary["Win Rate (%)"] = (dir_summary["Wins"] / dir_summary["Trades"]) * 100.0
dir_summary["Profit Factor"] = [
    trades_df[(trades_df["direction"] == d) & (trades_df["pnl"] > 0)]["pnl"].sum() /
    abs(trades_df[(trades_df["direction"] == d) & (trades_df["pnl"] < 0)]["pnl"].sum() + 1e-5)
    for d in dir_summary.index
]
print(dir_summary[["Trades", "Wins", "Losses", "Win Rate (%)", "Profit Factor", "Net_Pips", "Avg_Pips"]].to_string())

# =============================================================================
# AUTOPSY DIMENSION 3: SESSION & HOURLY CLUSTERING OF LOSSES
# =============================================================================
print("\n" + "=" * 80)
print("3. HOURLY & SESSION ANALYSIS (When do the losses happen?)")
print("=" * 80)

# Define Session Blocks
def get_session_name(h):
    if 0 <= h < 7: return "Asian (00:00-06:45 UTC)"
    elif 7 <= h < 11: return "London Morning (07:00-10:45 UTC)"
    elif 11 <= h < 16: return "NY Overlap (11:00-15:45 UTC)"
    elif 16 <= h < 21: return "Late NY / Fix (16:00-20:45 UTC)"
    else: return "Asian Open (21:00-23:45 UTC)"

trades_df["session_block"] = trades_df["entry_hour"].apply(get_session_name)
sess_summary = trades_df.groupby("session_block").agg(
    Trades=("pnl", "count"),
    Wins=("is_win", "sum"),
    Losses=("is_loss", "sum"),
    Net_Pips=("pips", "sum")
)
sess_summary["Win Rate (%)"] = (sess_summary["Wins"] / sess_summary["Trades"]) * 100.0
sess_summary["Profit Factor"] = [
    trades_df[(trades_df["session_block"] == s) & (trades_df["pnl"] > 0)]["pnl"].sum() /
    abs(trades_df[(trades_df["session_block"] == s) & (trades_df["pnl"] < 0)]["pnl"].sum() + 1e-5)
    for s in sess_summary.index
]
print("\nSession Performance Breakdown:")
print(sess_summary[["Trades", "Wins", "Losses", "Win Rate (%)", "Profit Factor", "Net_Pips"]].to_string())

# Hourly Breakdown
print("\nHourly Loss Concentration (Hours with highest losses):")
hour_summary = trades_df.groupby("entry_hour").agg(
    Trades=("pnl", "count"),
    Losses=("is_loss", "sum"),
    Net_Pips=("pips", "sum")
)
hour_summary["Loss Rate (%)"] = (hour_summary["Losses"] / hour_summary["Trades"]) * 100.0
hour_summary.sort_values("Losses", ascending=False, inplace=True)
print(hour_summary.head(10).to_string())

# =============================================================================
# AUTOPSY DIMENSION 4: DURATION & BARS HELD (How long did losers stay open?)
# =============================================================================
print("\n" + "=" * 80)
print("4. DURATION & HOLDING TIME AUDIT")
print("=" * 80)
print(f"Average Bars Held (Winners): {winners['bars_held'].mean():.2f} bars ({winners['bars_held'].mean()*15:.1f} mins)")
print(f"Average Bars Held (Losers) : {losers['bars_held'].mean():.2f} bars ({losers['bars_held'].mean()*15:.1f} mins)")
print("\nLosers Bars Held Distribution:")
print(losers["bars_held"].value_counts().sort_index().to_frame(name="Loser Count").T)

# =============================================================================
# AUTOPSY DIMENSION 5: FEATURE ANATOMY (Winners vs Losers at Entry)
# =============================================================================
print("\n" + "=" * 80)
print("5. FEATURE ANATOMY: WINNERS VS LOSERS AT ENTRY BAR")
print("=" * 80)

# Merge features at entry time
df["entry_time"] = df["time"]
feat_df["entry_time"] = df["time"]
trades_merged = trades_df.merge(feat_df, on="entry_time", how="left")

diff_records = []
for col in feat_df.columns:
    if col == "entry_time": continue
    if not np.issubdtype(feat_df[col].dtype, np.number): continue
    w_mean = trades_merged[trades_merged["is_win"] == 1][col].mean()
    l_mean = trades_merged[trades_merged["is_win"] == 0][col].mean()
    w_std = trades_merged[trades_merged["is_win"] == 1][col].std() + 1e-8
    cohen_d = (w_mean - l_mean) / w_std
    diff_records.append({
        "feature": col,
        "win_mean": w_mean,
        "loss_mean": l_mean,
        "diff": w_mean - l_mean,
        "effect_size_d": cohen_d
    })

diff_df = pd.DataFrame(diff_records)
diff_df["abs_effect"] = diff_df["effect_size_d"].abs()
diff_df.sort_values("abs_effect", ascending=False, inplace=True)

print("Top 15 Features Distinguishing Winners from Losers at Entry:")
print(diff_df.head(15)[["feature", "win_mean", "loss_mean", "effect_size_d"]].to_string(index=False))

# Save full autopsy report data to CSV
trades_df.to_csv(root_dir / "research" / "eurusd_losing_trades_autopsy.csv", index=False)
print(f"\n💾 Saved full trade-by-trade log to research/eurusd_losing_trades_autopsy.csv")
