import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS

params = get_pair_parameters("GBPJPY")
df = pd.read_parquet("data/historical/GBPJPY_M15.parquet")
df["time"] = pd.to_datetime(df["time"])

cutoff = df["time"].max() - pd.Timedelta(days=540)
df_eval = df[df["time"] >= cutoff].reset_index(drop=True)

sess_str = params.get("session_window", "All Sessions (24/5 Global)")
sess_allowed = MASTER_SESSION_WINDOWS.get(sess_str, [(0, 24)])

trades, eq, metrics = run_forex_simulation(
    df=df_eval,
    symbol="GBPJPY",
    target_mode=params.get("target_mode", "Dynamic ATR Multipliers"),
    sl_atr_mult=float(params.get("sl_atr_mult", 2.0)),
    sl_buffer_pips=float(params.get("sl_buffer_pips", 0.0)),
    tp_atr_mult=float(params.get("tp_atr_mult", 2.1)),
    max_hold_bars=int(params.get("max_hold_bars", 10)),
    session_allowed=sess_allowed,
    lot_size=float(params.get("lot_size", 0.2)),
    capital=10000.0,
    long_thresh=float(params.get("long_thresh", 0.65)),
    short_thresh=float(params.get("short_thresh", 0.35)),
    use_model3_gate=bool(params.get("use_model3", True)),
    model3_threshold=float(params.get("model3_threshold", 0.70)),
    long_slope_mode=params.get("long_slope_filter", "Off"),
    short_slope_mode=params.get("short_slope_filter", "Off"),
    enable_rolling_alpha_exit=bool(params.get("enable_rolling_alpha_exit", True)),
    enable_rolling_grace_10m=bool(params.get("enable_rolling_grace_10m", True))
)

df_tr = pd.DataFrame(trades)
print("=== TRADES BREAKDOWN ===")
print("Total Trades:", len(df_tr))
print("Columns:", df_tr.columns.tolist())

# Profit Factor formula: Gross Profit / Gross Loss
if "pnl" in df_tr.columns:
    wins = df_tr[df_tr["pnl"] > 0]["pnl"]
    losses = df_tr[df_tr["pnl"] < 0]["pnl"]
elif "pnl_dollar" in df_tr.columns:
    wins = df_tr[df_tr["pnl_dollar"] > 0]["pnl_dollar"]
    losses = df_tr[df_tr["pnl_dollar"] < 0]["pnl_dollar"]
elif "pips" in df_tr.columns:
    wins = df_tr[df_tr["pips"] > 0]["pips"]
    losses = df_tr[df_tr["pips"] < 0]["pips"]

print("\nMetrics profit_factor:", metrics.get("profit_factor"))
print("Metrics win_rate_pct:", metrics.get("win_rate_pct"))
print("Metrics win_loss_payoff:", metrics.get("win_loss_payoff"))
print("Metrics avg_win_dollar:", metrics.get("avg_win_dollar"))
print("Metrics avg_loss_dollar:", metrics.get("avg_loss_dollar"))
print("Metrics gross_profit:", metrics.get("gross_profit"))
print("Metrics gross_loss:", metrics.get("gross_loss"))

# Print exit reasons
if "reason" in df_tr.columns:
    print("\nExit reason counts:")
    print(df_tr["reason"].value_counts())
    print("\nExit reason metrics:")
    print(df_tr.groupby("reason")["pips"].agg(["count", "mean", "sum", "min", "max"]))

print("\nLosses breakdown:")
losses_df = df_tr[df_tr["pips"] < 0]
print(f"Number of losing trades: {len(losses_df)}")
print(losses_df["reason"].value_counts())
print("Losing trades summary:")
print(losses_df["pips"].describe())

print("\nWins breakdown:")
wins_df = df_tr[df_tr["pips"] > 0]
print(f"Number of winning trades: {len(wins_df)}")
print(wins_df["reason"].value_counts())
print("Winning trades summary:")
print(wins_df["pips"].describe())

print("\nTop 10 winning trades (by pips):")
print(df_tr.sort_values("pips", ascending=False)[["entry_time", "direction", "pips", "reason", "bars_held"]].head(10))

print("\nTop 10 losing trades (by pips):")
print(df_tr.sort_values("pips", ascending=True)[["entry_time", "direction", "pips", "reason", "bars_held"]].head(10))

