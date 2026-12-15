import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from research.causal_feature_pipeline import extract_causal_m1_features

# Load autopsy trades
df_trades = pd.read_csv(root_dir / "research" / "eurusd_losing_trades_autopsy.csv")
df_trades["entry_time"] = pd.to_datetime(df_trades["entry_time"], utc=True)
df_trades["exit_time"] = pd.to_datetime(df_trades["exit_time"], utc=True)

# Load raw 15m data
df_raw = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)
df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True)

# Extract causal features
feat_df = extract_causal_m1_features(df_raw, "EURUSD")
feat_df["time"] = df_raw["time"]

df_raw_indexed = df_raw.set_index("time").sort_index()

# Calculate MFE and MAE
mfe_pips = []
mae_pips = []
for idx, row in df_trades.iterrows():
    entry_t = row["entry_time"]
    exit_t = row["exit_time"]
    direction = row["direction"]
    entry_p = row["entry_price"]
    
    trade_bars = df_raw_indexed.loc[entry_t:exit_t]
    if len(trade_bars) > 0:
        if direction == "BUY":
            max_p = trade_bars["high"].max()
            min_p = trade_bars["low"].min()
            mfe = (max_p - entry_p) * 10000.0
            mae = (entry_p - min_p) * 10000.0
        else:
            min_p = trade_bars["low"].min()
            max_p = trade_bars["high"].max()
            mfe = (entry_p - min_p) * 10000.0
            mae = (max_p - entry_p) * 10000.0
    else:
        mfe = 0.0
        mae = 0.0
    mfe_pips.append(mfe)
    mae_pips.append(mae)

df_trades["mfe_pips"] = mfe_pips
df_trades["mae_pips"] = mae_pips

# Merge features
feat_df_renamed = feat_df.rename(columns={"time": "entry_time"})
df_merged = df_trades.merge(feat_df_renamed, on="entry_time", how="left")

losers = df_merged[df_merged["is_loss"] == 1].copy()
winners = df_merged[df_merged["is_win"] == 1].copy()

print("=" * 80)
print(f"TOTAL TRADES: {len(df_trades)} | WINNERS: {len(winners)} | LOSERS: {len(losers)}")
print("=" * 80)

print("\n--- SECTION A: WHY DO HARD STOP-LOSS HITS OCCUR? (157 TRADES) ---")
sl_losers = losers[losers["reason"] == "Stop-Loss"]
print(f"Count of SL Losers: {len(sl_losers)}")
print(f"Avg SL hit: {sl_losers['pips'].mean():.2f} pips | Total Drag: {sl_losers['pips'].sum():.1f} pips")
print(f"SL Losers Avg MFE (Max profit before reversal): {sl_losers['mfe_pips'].mean():.2f} pips")
print(f"SL Losers with MFE >= 6 pips (Were nicely in profit first): {(sl_losers['mfe_pips'] >= 6.0).sum()} ({(sl_losers['mfe_pips'] >= 6.0).mean()*100:.1f}%)")
print(f"SL Losers with MFE >= 8 pips: {(sl_losers['mfe_pips'] >= 8.0).sum()} ({(sl_losers['mfe_pips'] >= 8.0).mean()*100:.1f}%)")
print(f"SL Losers with MFE >= 10 pips: {(sl_losers['mfe_pips'] >= 10.0).sum()} ({(sl_losers['mfe_pips'] >= 10.0).mean()*100:.1f}%)")
print(f"SL Losers with MFE < 2 pips (Instant counter-trend adverse spike): {(sl_losers['mfe_pips'] < 2.0).sum()} ({(sl_losers['mfe_pips'] < 2.0).mean()*100:.1f}%)")

print("\n--- SECTION B: THE IMPACT OF ROLLING CONVICTION EXIT (84 LOSERS) ---")
conv_losers = losers[losers["reason"] == "Rolling Conviction Exit"]
print(f"Count of Conviction Losers: {len(conv_losers)}")
print(f"Avg loss for Conviction Exits: {conv_losers['pips'].mean():.2f} pips vs Stop-Loss: {sl_losers['pips'].mean():.2f} pips")
print(f"Saved pips by Conviction Exit vs Full SL: {(abs(sl_losers['pips'].mean()) - abs(conv_losers['pips'].mean())) * len(conv_losers):.1f} pips saved!")

print("\n--- SECTION C: DIRECTIONAL BREAKDOWN BY SESSION ---")
dir_sess = df_merged.groupby(["session_block", "direction"]).agg(
    trades=('pips', 'count'),
    wins=('is_win', 'sum'),
    losses=('is_loss', 'sum'),
    net_pips=('pips', 'sum'),
    avg_pips=('pips', 'mean')
)
dir_sess["win_rate"] = dir_sess["wins"] / dir_sess["trades"] * 100
print(dir_sess)

print("\n--- SECTION D: TOXIC HOURS ANALYSIS ---")
print("Top 5 Worst Hours by Net Pips:")
worst_hours = df_merged.groupby("entry_hour").agg(
    trades=('pips', 'count'),
    wins=('is_win', 'sum'),
    losses=('is_loss', 'sum'),
    sl_hits=('reason', lambda s: (s == 'Stop-Loss').sum()),
    net_pips=('pips', 'sum'),
    avg_pips=('pips', 'mean')
)
worst_hours["win_rate"] = worst_hours["wins"] / worst_hours["trades"] * 100
worst_hours.sort_values(by="net_pips", inplace=True)
print(worst_hours.head(8))

print("\n--- SECTION E: WHAT CAUSES LOSSES IN NY OVERLAP (HOURS 11-15 UTC)? ---")
ny_trades = df_merged[df_merged["session_block"] == "NY Overlap (11:00-15:45 UTC)"]
print(f"NY Overlap Trades: {len(ny_trades)} | Net Pips: {ny_trades['pips'].sum():.1f}p")
print(f"NY Overlap SL hits: {(ny_trades['reason'] == 'Stop-Loss').sum()} | Conviction: {(ny_trades['reason'] == 'Rolling Conviction Exit').sum()} | TP: {(ny_trades['reason'] == 'Take-Profit').sum()}")
print("NY Overlap by Direction:")
print(ny_trades.groupby("direction").agg(trades=('pips', 'count'), net_pips=('pips', 'sum'), win_rate=('is_win', 'mean')))

print("\n--- SECTION F: WHAT CAUSES LOSSES IN ASIAN OPEN (HOURS 21-23 UTC)? ---")
asian_trades = df_merged[df_merged["session_block"] == "Asian Open (21:00-23:45 UTC)"]
print(f"Asian Open Trades: {len(asian_trades)} | Net Pips: {asian_trades['pips'].sum():.1f}p")
print(f"Asian Open SL hits: {(asian_trades['reason'] == 'Stop-Loss').sum()} | Conviction: {(asian_trades['reason'] == 'Rolling Conviction Exit').sum()} | TP: {(asian_trades['reason'] == 'Take-Profit').sum()}")
print("Asian Open by Direction:")
print(asian_trades.groupby("direction").agg(trades=('pips', 'count'), net_pips=('pips', 'sum'), win_rate=('is_win', 'mean')))

print("\n--- SECTION G: FEATURE CORRELATION SPECIFICALLY TO STOP-LOSS HITS ---")
# Compare Stop-Loss hits vs Take-Profit hits
tp_trades = df_merged[df_merged["reason"] == "Take-Profit"]
sl_trades = df_merged[df_merged["reason"] == "Stop-Loss"]

sl_tp_diff = []
for col in feat_df_renamed.columns:
    if col in ["entry_time", "symbol"]: continue
    if not np.issubdtype(feat_df_renamed[col].dtype, np.number): continue
    tp_m = tp_trades[col].mean()
    sl_m = sl_trades[col].mean()
    tp_s = tp_trades[col].std() + 1e-8
    d = (tp_m - sl_m) / tp_s
    sl_tp_diff.append({
        "feature": col,
        "tp_mean": tp_m,
        "sl_mean": sl_m,
        "d": d,
        "abs_d": abs(d)
    })
df_diff = pd.DataFrame(sl_tp_diff).sort_values(by="abs_d", ascending=False)
print("\nTop 15 Features Differentiating Take-Profit (150 trades) vs Stop-Loss (157 trades):")
print(df_diff.head(15)[["feature", "tp_mean", "sl_mean", "d"]].to_string(index=False))

print("\n--- SECTION H: BUY LOSSES VS BUY WINNERS (Why did BUY lose -73.1 pips?) ---")
buys = df_merged[df_merged["direction"] == "BUY"]
buy_diff = []
for col in feat_df_renamed.columns:
    if col in ["entry_time", "symbol"]: continue
    if not np.issubdtype(feat_df_renamed[col].dtype, np.number): continue
    w_m = buys[buys["is_win"] == 1][col].mean()
    l_m = buys[buys["is_loss"] == 1][col].mean()
    w_s = buys[buys["is_win"] == 1][col].std() + 1e-8
    d = (w_m - l_m) / w_s
    buy_diff.append({"feature": col, "w_mean": w_m, "l_mean": l_m, "d": d, "abs_d": abs(d)})
df_buy_diff = pd.DataFrame(buy_diff).sort_values(by="abs_d", ascending=False)
print("Top 10 Feature Distinctions between BUY Winners and BUY Losers:")
print(df_buy_diff.head(10)[["feature", "w_mean", "l_mean", "d"]].to_string(index=False))

