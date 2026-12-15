import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from analysis.simulation_engine import run_forex_simulation
from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities
from research.causal_feature_pipeline import extract_causal_m1_features, extract_causal_m3_features
from config.sessions import get_pair_default_session, MASTER_SESSION_WINDOWS

symbol = "EURUSD"
print("=" * 85)
print("🔬 DETAILED PATTERN ANALYSIS OF LOSING TRADES IN CURRENT RESEARCH CONFIG")
print("=" * 85)

# 1. Load Data
df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)
df["time"] = pd.to_datetime(df["time"], utc=True)
pip_mult = 10000.0

# 2. Compute Probabilities
print("Generating 100% causal probabilities...")
p1 = compute_research_m1_probabilities(df, symbol, "lgbm_m1_eurusd_research.joblib")
p3_l = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=1)
p3_s = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=-1)

# 3. Extract Causal Features for entry inspection
feat_m1 = extract_causal_m1_features(df, symbol)
feat_m3_l = extract_causal_m3_features(df, symbol, p1, direction=1)
feat_m3_s = extract_causal_m3_features(df, symbol, p1, direction=-1)

# Current default session
def_sess = get_pair_default_session(symbol)
session_tuples = MASTER_SESSION_WINDOWS.get(def_sess, [(11, 16)])

print(f"Session Configuration: {def_sess} -> {session_tuples}")

# Run simulation with Current Research Settings:
# M1: 0.55 / 0.45, M3: 0.70 (and also test 0.65), Dynamic ATR TP=2.6, SL=2.3 + 1.5p, Rolling Alpha Exit=True, Macro Armor=True
trades, eq, m = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=session_tuples, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    enable_rolling_grace_10m=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

trades_df = pd.DataFrame(trades)
n_tot = len(trades_df)
trades_df["is_win"] = (trades_df["pnl"] > 0).astype(int)
trades_df["is_loss"] = (trades_df["pnl"] <= 0).astype(int)
trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"], utc=True)
trades_df["exit_time"] = pd.to_datetime(trades_df["exit_time"], utc=True)
trades_df["entry_hour"] = trades_df["entry_time"].dt.hour
trades_df["entry_dow"] = trades_df["entry_time"].dt.dayofweek

wins = trades_df[trades_df["is_win"] == 1]
losers = trades_df[trades_df["is_loss"] == 1]
n_wins = len(wins)
n_losers = len(losers)

print(f"\nExecution Summary:")
print(f"Total Trades : {n_tot}")
print(f"Winners      : {n_wins} ({n_wins/n_tot*100:.1f}%) | Net Gain: {wins['pips'].sum():+.1f} pips")
print(f"Losers       : {n_losers} ({n_losers/n_tot*100:.1f}%) | Net Loss: {losers['pips'].sum():+.1f} pips")
print(f"Profit Factor: {m.get('profit_factor'):.2f} | Net Total: {m.get('total_pips'):+.1f} pips | Max DD: {m.get('max_dd_pct'):.2f}%")

# Compute MFE and MAE
df_indexed = df.set_index("time").sort_index()
mfe_list = []
mae_list = []

for idx, row in trades_df.iterrows():
    e_t = row["entry_time"]
    x_t = row["exit_time"]
    d = row["direction"]
    e_p = row["entry_price"]
    
    t_bars = df_indexed.loc[e_t:x_t]
    if len(t_bars) > 0:
        if d == "BUY":
            mfe = (t_bars["high"].max() - e_p) * pip_mult
            mae = (e_p - t_bars["low"].min()) * pip_mult
        else:
            mfe = (e_p - t_bars["low"].min()) * pip_mult
            mae = (t_bars["high"].max() - e_p) * pip_mult
    else:
        mfe, mae = 0.0, 0.0
    mfe_list.append(mfe)
    mae_list.append(mae)

trades_df["mfe_pips"] = mfe_list
trades_df["mae_pips"] = mae_list

# Refresh losers dataframe with excursions
losers = trades_df[trades_df["is_loss"] == 1].copy()

# ==============================================================================
# PATTERN CLUSTERING: 3 DISTINCT MICROSTRUCTURE LOSS ARCHETYPES
# ==============================================================================
# Archetype 1: Immediate Counter-Trend Rejection (Fast SL, low MFE)
losers["archetype"] = "Unknown"
arch1_mask = (losers["reason"] == "Stop-Loss") & (losers["mfe_pips"] < 4.0)
# Archetype 2: Bull/Bear Trap Reversal (Was up nicely >= +5 pips, then reversed all the way to SL)
arch2_mask = (losers["reason"] == "Stop-Loss") & (losers["mfe_pips"] >= 4.0)
# Archetype 3: Alpha Decay & Chop (Exited via Rolling Conviction Exit at partial loss)
arch3_mask = (losers["reason"] == "Rolling Conviction Exit")

losers.loc[arch1_mask, "archetype"] = "1. Immediate Counter-Trend Rejection (Fast SL, MFE < 4p)"
losers.loc[arch2_mask, "archetype"] = "2. False Breakout / Reversal Trap (SL, MFE >= 4p)"
losers.loc[arch3_mask, "archetype"] = "3. Alpha Decay / Chop (Rolling Conviction Exit)"

print("\n" + "=" * 80)
print("1. THE 3 PRIMARY LOSS ARCHETYPES")
print("=" * 80)
arch_summary = losers.groupby("archetype").agg(
    Count=("pips", "count"),
    Avg_Pips=("pips", "mean"),
    Total_Pips=("pips", "sum"),
    Avg_Bars=("bars_held", "mean"),
    Avg_MFE=("mfe_pips", "mean"),
    Avg_MAE=("mae_pips", "mean")
)
arch_summary["Pct_of_Losers"] = (arch_summary["Count"] / n_losers) * 100.0
print(arch_summary[["Count", "Pct_of_Losers", "Avg_Pips", "Total_Pips", "Avg_Bars", "Avg_MFE", "Avg_MAE"]].to_string())

# ==============================================================================
# 2. DIRECTIONAL ASYMMETRY AMONG LOSERS
# ==============================================================================
print("\n" + "=" * 80)
print("2. DIRECTIONAL BREAKDOWN OF LOSING TRADES")
print("=" * 80)
dir_losers = losers.groupby("direction").agg(
    Loss_Count=("pips", "count"),
    Avg_Loss=("pips", "mean"),
    Total_Loss=("pips", "sum"),
    SL_Hits=("reason", lambda s: (s == "Stop-Loss").sum()),
    Conv_Exits=("reason", lambda s: (s == "Rolling Conviction Exit").sum())
)
dir_losers["Pct_of_All_Losses"] = (dir_losers["Loss_Count"] / n_losers) * 100.0
print(dir_losers.to_string())

# ==============================================================================
# 3. FEATURE DIFFERENCES & DECISION TREE PATTERN EXTRACTION
# ==============================================================================
print("\n" + "=" * 80)
print("3. MACHINE LEARNING PATTERN EXTRACTION (DECISION TREE ON LOSERS VS WINNERS)")
print("=" * 80)

# Merge features at entry bar
feat_m1_indexed = feat_m1.copy()
feat_m1_indexed["entry_time"] = df["time"]
trades_merged = trades_df.merge(feat_m1_indexed, on="entry_time", how="left")

features_for_tree = [
    'rsi_14', 'vol_ratio', 'dist_ema20_atr', 'dist_ema50_atr', 'dist_ema100_atr', 'dist_ema200_atr',
    'prior_run_3_atr', 'prior_run_6_atr', 'rel_atr_ratio', 'candle_body_ratio',
    'upper_wick_ratio', 'lower_wick_ratio', 'asian_range_vs_atr', 'dist_to_asian_high_atr',
    'dist_to_asian_low_atr', 'asian_high_sweep', 'asian_low_sweep', 'bb_pct_b', 'bb_bandwidth',
    'eur_vs_usd_flow_3', 'eur_vs_usd_flow_6', 'dxy_m15_ret_3',
    'bund_vs_us10y_1d', 'bund_ret_1d', 'us10y_diff_1d', 'vix_diff_1d', 'risk_sentiment'
]

X_tree = trades_merged[features_for_tree].fillna(0.0)
y_tree = trades_merged["is_loss"]  # 1 = Loss, 0 = Win

dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, random_state=42)
dt.fit(X_tree, y_tree)

tree_rules = export_text(dt, feature_names=features_for_tree)
print("Extracted Microstructure Patterns Leading to Losses (1 = Loss, 0 = Win):")
print(tree_rules)

# Save all losing trades with full details to CSV
losers_merged = trades_merged[trades_merged["is_loss"] == 1].copy()
losers_merged.to_csv(root_dir / "research" / "current_setting_losing_trades_detail.csv", index=False)
print(f"\n💾 Saved all {len(losers_merged)} detailed losing trades to research/current_setting_losing_trades_detail.csv")
