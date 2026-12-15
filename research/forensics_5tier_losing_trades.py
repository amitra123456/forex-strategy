"""
GBP/USD 5-TIER HYBRID SNIPER: FORENSIC INVESTIGATION OF THE LOSING ~60% TRADES
=============================================================================
Performs comprehensive forensics on the 481 losing trades from the 4-year simulation (2022-2026):
1. Setup-by-Setup Breakdown (Win Rate & Loss Distribution)
2. Temporal & Session Clustering (Hour of day, Day of week)
3. Volatility Regimes (ATR ratio, Bollinger Band width)
4. Higher-Timeframe Exhaustion (W1/D1/H4 RSI, Distance to 50 EMA)
5. Microstructure at Entry (Candle body ratio, wick rejection, volume surge)
6. Trade Lifecycle & MFE (Did losses run into profit before reversing? How fast did they hit SL?)
7. Identifies actionable filter rules to prune loss clusters.
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

# Load data and 5-tier hybrid model
data_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
df = pd.read_parquet(data_path)
df["time"] = pd.to_datetime(df["time"], utc=True)
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

hybrid_path = PROJECT_ROOT / "research" / "models" / "GBPUSD_MTF_5TIER_models.joblib"
b_hyb = joblib.load(hybrid_path)

# Zero-Leakage W1 (Weekly) Features
w1 = df.set_index("time").resample("1W-SUN").agg({
    "open": "first", "high": "max", "low": "min", "close": "last"
}).dropna().reset_index()

w1["w1_ema20"] = w1["close"].ewm(span=20, adjust=False).mean()
w1["w1_ema50"] = w1["close"].ewm(span=50, adjust=False).mean()
w1["w1_ema200"] = w1["close"].ewm(span=200, adjust=False).mean()
w1_tr = np.maximum(w1["high"] - w1["low"], np.maximum(abs(w1["high"] - w1["close"].shift(1)), abs(w1["low"] - w1["close"].shift(1))))
w1["w1_atr14"] = w1_tr.rolling(14).mean()
w1_delta = w1["close"].diff()
w1_gain = (w1_delta.where(w1_delta > 0, 0)).rolling(14).mean()
w1_loss = (-w1_delta.where(w1_delta < 0, 0)).rolling(14).mean()
w1["w1_rsi14"] = 100 - (100 / (1 + (w1_gain / (w1_loss + 1e-9))))
w1_macd = w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()
w1["w1_macd_hist"] = w1_macd - w1_macd.ewm(span=9, adjust=False).mean()
w1["w1_ret_4w"] = (w1["close"] / w1["close"].shift(4)) - 1.0
w1["w1_time_completed"] = w1["time"] + pd.Timedelta(days=7)

df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")
w1["w1_time_completed"] = pd.to_datetime(w1["w1_time_completed"], utc=True).astype("datetime64[us, UTC]")

w1_cols = ["w1_time_completed", "w1_ema20", "w1_ema50", "w1_ema200", "w1_atr14", "w1_rsi14", "w1_macd_hist", "w1_ret_4w"]
df = pd.merge_asof(df.sort_values("time"), w1[w1_cols].sort_values("w1_time_completed"), left_on="time", right_on="w1_time_completed", direction="backward")

c = df["close"].values
df["dist_w1_ema50_atr"] = (c - df["w1_ema50"].values) / (df["w1_atr14"].values + 1e-6)
df["dist_w1_ema200_atr"] = (c - df["w1_ema200"].values) / (df["w1_atr14"].values + 1e-6)
df["w1_ema_spread_20_50"] = (df["w1_ema20"].values - df["w1_ema50"].values) / (df["w1_atr14"].values + 1e-6)

# Clean missing features
for col in b_hyb["d1_features"] + b_hyb["h4_features"] + b_hyb["h1_features"] + b_hyb["m15_features"]:
    if col not in df.columns: df[col] = 0.0
    df[col] = df[col].ffill().bfill()

# Predict probabilities
df["p_d1_hyb"] = b_hyb["clf_d1"].predict_proba(df[b_hyb["d1_features"]].values)[:, 1]
df["p_h4_hyb"] = b_hyb["clf_h4"].predict_proba(df[b_hyb["h4_features"]].values)[:, 1]
df["p_h1_hyb"] = b_hyb["clf_h1"].predict_proba(df[b_hyb["h1_features"]].values)[:, 1]
df["p_m15_hyb"] = b_hyb["clf_m15"].predict_proba(df[b_hyb["m15_features"]].values)[:, 1]

df["d1_hyb"] = np.where(df["p_d1_hyb"] >= 0.50, "BULL", "BEAR")
df["h4_hyb"] = np.where(df["p_h4_hyb"] >= 0.50, "BULL", "BEAR")
df["h1_hyb"] = np.where(df["p_h1_hyb"] >= 0.50, "BULL", "BEAR")
df["m15_hyb"] = np.where(df["p_m15_hyb"] >= 0.50, "BULL", "BEAR")
df["state_hyb"] = df["d1_hyb"] + "_" + df["h4_hyb"] + "_" + df["h1_hyb"] + "_" + df["m15_hyb"]
df["prev_state_hyb"] = df["state_hyb"].shift(1)

# Run simulation collecting granular trade metadata
trades = []
last_exit = -1
N = len(df)

times = df["time"].values
opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = (df["atr_15"].values * 10000.0) if "atr_15" in df.columns else (df["atr14"].values * 10000.0)
hours = df["time"].dt.hour.values
dows = df["time"].dt.dayofweek.values
states = df["state_hyb"].values
prev_states = df["prev_state_hyb"].values

sl_mult = 2.5; tp_mult = 7.5; max_hold = 80

for i in range(100, N - 1):
    if i <= last_exit: continue
    hr = hours[i]; dow = dows[i]
    if not (7 <= hr <= 17) or hr == 8: continue
    if dow == 0 and hr < 7: continue
    if dow == 4 and hr >= 15: continue
    
    t_bull_bear_bear = (prev_states[i] == "BULL_BEAR_BEAR_BEAR" and states[i] == "BULL_BEAR_BEAR_BULL")
    t_bull_bull_bear = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")
    t_bull_bear_bull = (prev_states[i] == "BULL_BEAR_BULL_BEAR" and states[i] == "BULL_BEAR_BULL_BULL")
    t_bear_bear_bear = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR")
    t_bear_bull_bull = (prev_states[i] == "BEAR_BULL_BULL_BULL" and states[i] == "BEAR_BULL_BULL_BEAR")
    
    sig = None; s_name = None
    if t_bull_bear_bear: sig = "BUY"; s_name = "BULL_BEAR_BEAR_TURN"
    elif t_bull_bull_bear: sig = "BUY"; s_name = "BULL_BULL_BEAR_TURN"
    elif t_bull_bear_bull: sig = "BUY"; s_name = "BULL_BEAR_BULL_TURN"
    elif t_bear_bear_bear: sig = "SELL"; s_name = "BEAR_BEAR_BEAR_TURN"
    elif t_bear_bull_bull: sig = "SELL"; s_name = "BEAR_BULL_BULL_TURN"
    
    if sig is None: continue
    
    entry_p = opens[i + 1]
    atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
    sl_pips = sl_mult * atr_p
    tp_pips = tp_mult * atr_p
    
    sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
    tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)
    
    exit_p = None; exit_idx = None; exit_reason = None
    mfe_pips = 0.0
    mae_pips = 0.0
    
    for k in range(i + 1, min(i + 1 + max_hold, N)):
        h_k = highs[k]; l_k = lows[k]
        
        # Track MFE / MAE
        if sig == "BUY":
            fav = (h_k - entry_p) * 10000.0
            adv = (entry_p - l_k) * 10000.0
        else:
            fav = (entry_p - l_k) * 10000.0
            adv = (h_k - entry_p) * 10000.0
        if fav > mfe_pips: mfe_pips = fav
        if adv > mae_pips: mae_pips = adv
        
        if dows[k] == 4 and hours[k] >= 19:
            exit_p = closes[k]; exit_idx = k; exit_reason = "FRIDAY_AUTO_LIQ"; break
        if sig == "BUY":
            if l_k <= sl_p: exit_p = sl_p; exit_idx = k; exit_reason = "SL"; break
            elif h_k >= tp_p: exit_p = tp_p; exit_idx = k; exit_reason = "TP"; break
        else:
            if h_k >= sl_p: exit_p = sl_p; exit_idx = k; exit_reason = "SL"; break
            elif l_k <= tp_p: exit_p = tp_p; exit_idx = k; exit_reason = "TP"; break
            
    if exit_p is None:
        exit_idx = min(i + max_hold, N - 1); exit_p = closes[exit_idx]; exit_reason = "TIMEOUT"
        
    pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
    pnl_r = pnl_pips / sl_pips
    entry_dt = pd.to_datetime(times[i + 1], utc=True)
    
    trades.append({
        "entry_time": entry_dt,
        "setup": s_name,
        "side": sig,
        "pnl_pips": pnl_pips,
        "pnl_r": pnl_r,
        "is_win": 1 if pnl_r > 0 else 0,
        "exit_reason": exit_reason,
        "bars_held": exit_idx - i,
        "mfe_pips": mfe_pips,
        "mae_pips": mae_pips,
        "mfe_r": mfe_pips / sl_pips,
        # Entry context features
        "hour": hr,
        "dow": dow,
        "atr_15": atr_p,
        "atr_ratio": df["atr_ratio"].iloc[i] if "atr_ratio" in df.columns else 1.0,
        "w1_rsi14": df["w1_rsi14"].iloc[i],
        "d1_rsi14": df["d1_rsi14"].iloc[i],
        "h4_rsi14": df["h4_rsi14"].iloc[i],
        "h1_rsi14": df["h1_rsi14"].iloc[i],
        "m15_rsi14": df["rsi_14"].iloc[i] if "rsi_14" in df.columns else 50.0,
        "dist_d1_ema50_atr": df["dist_d1_ema50_atr"].iloc[i],
        "dist_w1_ema50_atr": df["dist_w1_ema50_atr"].iloc[i],
        "candle_body_ratio": df["candle_body_ratio"].iloc[i] if "candle_body_ratio" in df.columns else 0.5,
        "upper_wick_ratio": df["upper_wick_ratio"].iloc[i] if "upper_wick_ratio" in df.columns else 0.2,
        "lower_wick_ratio": df["lower_wick_ratio"].iloc[i] if "lower_wick_ratio" in df.columns else 0.2,
        "p_d1": df["p_d1_hyb"].iloc[i],
        "p_m15": df["p_m15_hyb"].iloc[i],
    })
    last_exit = exit_idx + 1

tdf = pd.DataFrame(trades)
wins_df = tdf[tdf["is_win"] == 1]
loss_df = tdf[tdf["is_win"] == 0]

print("=" * 90)
print(f"FORENSIC AUDIT: 803 TOTAL TRADES (322 WINS vs 481 LOSSES)")
print("=" * 90)
print(f"Overall Win Rate: {len(wins_df)/len(tdf)*100:.1f}% ({len(wins_df)} Wins / {len(loss_df)} Losses)")
print(f"Profit Factor:    {wins_df['pnl_r'].sum() / abs(loss_df['pnl_r'].sum()):.2f}")
print(f"Total Alpha:      +{tdf['pnl_r'].sum():.1f} R (+{tdf['pnl_pips'].sum():,.1f} Pips)")

# ------------------------------------------------------------------------------
# 1. SETUP-BY-SETUP LOSS PROFILE
# ------------------------------------------------------------------------------
print("\n" + "-" * 90)
print("1. SETUP-BY-SETUP BREAKDOWN & LOSS CONCENTRATION:")
print("-" * 90)
print(f"{'Setup Name':<24} | {'Trades':<7} | {'Wins':<6} | {'Losses':<7} | {'Win Rate':<9} | {'PF':<6} | {'Net R':<10} | {'Loss Share':<10}")
print("-" * 90)
for s in tdf["setup"].unique():
    sub = tdf[tdf["setup"] == s]
    w = len(sub[sub["is_win"] == 1])
    l = len(sub[sub["is_win"] == 0])
    wr = w / len(sub) * 100.0
    gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    net_r = sub["pnl_r"].sum()
    loss_share = l / len(loss_df) * 100.0
    print(f"{s:<24} | {len(sub):<7} | {w:<6} | {l:<7} | {wr:.1f}%{'':<4} | {pf:.2f}{'':<2} | {net_r:+.1f} R{'':<3} | {loss_share:.1f}%")

# ------------------------------------------------------------------------------
# 2. TEMPORAL / SESSION PATTERNS
# ------------------------------------------------------------------------------
print("\n" + "-" * 90)
print("2. HOUR-OF-DAY FORENSICS (UTC):")
print("-" * 90)
print(f"{'Hour UTC':<10} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<14} | {'Net R':<10} | {'Losses':<7}")
print("-" * 90)
for hr in sorted(tdf["hour"].unique()):
    sub = tdf[tdf["hour"] == hr]
    w = len(sub[sub["is_win"] == 1])
    l = len(sub[sub["is_win"] == 0])
    wr = w / len(sub) * 100.0
    gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    print(f"{hr:02d}:00 UTC{'':<2} | {len(sub):<7} | {wr:.1f}%{'':<4} | {pf:.2f}{'':<10} | {sub['pnl_r'].sum():+.1f} R{'':<3} | {l:<7}")

# Day of week
dow_map = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday'}
print("\n" + "-" * 90)
print("DAY-OF-WEEK FORENSICS:")
print("-" * 90)
for dow in sorted(tdf["dow"].unique()):
    sub = tdf[tdf["dow"] == dow]
    w = len(sub[sub["is_win"] == 1])
    l = len(sub[sub["is_win"] == 0])
    wr = w / len(sub) * 100.0
    gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    print(f"{dow_map[dow]:<10} | Trades: {len(sub):<4} | WR: {wr:.1f}% | PF: {pf:.2f} | Net: {sub['pnl_r'].sum():+.1f} R | Losses: {l}")

# ------------------------------------------------------------------------------
# 3. TRADE LIFECYCLE & MAXIMUM FAVORABLE EXCURSION (MFE) ON LOSSES
# ------------------------------------------------------------------------------
print("\n" + "-" * 90)
print("3. ANATOMY OF LOSING TRADES (MFE & DURATION):")
print("-" * 90)
print(f"Average Duration of Losing Trades: {loss_df['bars_held'].mean():.1f} bars ({loss_df['bars_held'].mean()*15/60:.1f} hours)")
print(f"Average Duration of Winning Trades: {wins_df['bars_held'].mean():.1f} bars ({wins_df['bars_held'].mean()*15/60:.1f} hours)")

# Did losing trades reach profit before dying?
loss_mfe_r = loss_df["mfe_r"]
reached_05r = (loss_mfe_r >= 0.5).mean() * 100.0
reached_10r = (loss_mfe_r >= 1.0).mean() * 100.0
reached_15r = (loss_mfe_r >= 1.5).mean() * 100.0
reached_20r = (loss_mfe_r >= 2.0).mean() * 100.0

print(f"\nHow much profit did losing trades see BEFORE getting stopped out?")
print(f"  • Direct Instastops (MFE < +0.5R, immediately reversed): {(loss_mfe_r < 0.5).mean()*100:.1f}% ({len(loss_df[loss_mfe_r < 0.5])} trades)")
print(f"  • Saw at least +0.5R profit before reversing:            {reached_05r:.1f}% ({len(loss_df[loss_mfe_r >= 0.5])} trades)")
print(f"  • Saw at least +1.0R profit before reversing:            {reached_10r:.1f}% ({len(loss_df[loss_mfe_r >= 1.0])} trades)")
print(f"  • Saw at least +1.5R profit before reversing:            {reached_15r:.1f}% ({len(loss_df[loss_mfe_r >= 1.5])} trades)")
print(f"  • Saw at least +2.0R profit before reversing:            {reached_20r:.1f}% ({len(loss_df[loss_mfe_r >= 2.0])} trades)")

# ------------------------------------------------------------------------------
# 4. HIGHER-TIMEFRAME EXHAUSTION & VOLATILITY SIGNATURES
# ------------------------------------------------------------------------------
print("\n" + "-" * 90)
print("4. COMPARATIVE FEATURE SIGNATURES (WINS VS LOSSES):")
print("-" * 90)
comp_feats = [
    ("ATR 15 (Pips)", "atr_15"),
    ("ATR Ratio (Compression vs Normal)", "atr_ratio"),
    ("W1 RSI (14)", "w1_rsi14"),
    ("D1 RSI (14)", "d1_rsi14"),
    ("H4 RSI (14)", "h4_rsi14"),
    ("H1 RSI (14)", "h1_rsi14"),
    ("M15 RSI (14)", "m15_rsi14"),
    ("Dist to D1 EMA 50 (ATR)", "dist_d1_ema50_atr"),
    ("Dist to W1 EMA 50 (ATR)", "dist_w1_ema50_atr"),
    ("Candle Body Ratio", "candle_body_ratio"),
    ("Upper Wick Ratio", "upper_wick_ratio"),
    ("Lower Wick Ratio", "lower_wick_ratio"),
    ("D1 ML Conviction (p_d1)", "p_d1"),
    ("M15 ML Conviction (p_m15)", "p_m15")
]

for label, col in comp_feats:
    w_val = wins_df[col].mean()
    l_val = loss_df[col].mean()
    print(f"  • {label:<35} | Wins: {w_val:7.2f} | Losses: {l_val:7.2f} | Delta: {l_val - w_val:+7.2f}")

# Save Forensic Visualizations
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Win Rate & Profit Factor by Hour
hr_stats = tdf.groupby("hour").agg(
    wr=("is_win", "mean"),
    trades=("is_win", "count"),
    net_r=("pnl_r", "sum")
).reset_index()
axs[0, 0].bar(hr_stats["hour"], hr_stats["wr"] * 100, color='#3498db', alpha=0.8, edgecolor='black')
axs[0, 0].axhline(40.1, color='red', linestyle='--', label='Average Win Rate (40.1%)')
axs[0, 0].set_title("Win Rate by Hour of Day (UTC)", fontweight='bold')
axs[0, 0].set_xlabel("Hour (UTC)")
axs[0, 0].set_ylabel("Win Rate (%)")
axs[0, 0].legend()
axs[0, 0].grid(True, alpha=0.3)

# Plot 2: Losses MFE Distribution
axs[0, 1].hist(loss_df["mfe_r"], bins=20, color='#e74c3c', alpha=0.7, edgecolor='black')
axs[0, 1].set_title("Losing Trades: Maximum Favorable Excursion (MFE in R)", fontweight='bold')
axs[0, 1].set_xlabel("MFE (R-Multiple Reached Before Stopping Out)")
axs[0, 1].set_ylabel("Number of Trades")
axs[0, 1].grid(True, alpha=0.3)

# Plot 3: Cumulative R by Setup
setup_r = tdf.groupby("setup")["pnl_r"].sum().sort_values(ascending=False)
axs[1, 0].barh(setup_r.index, setup_r.values, color='#2ecc71', edgecolor='black')
axs[1, 0].set_title("Net R-Multiple Generated by Setup", fontweight='bold')
axs[1, 0].set_xlabel("Net R-Multiple")
axs[1, 0].grid(True, alpha=0.3)

# Plot 4: D1 RSI Distribution (Wins vs Losses)
axs[1, 1].hist(wins_df["d1_rsi14"], bins=25, alpha=0.6, label='Wins', color='#2ecc71', density=True)
axs[1, 1].hist(loss_df["d1_rsi14"], bins=25, alpha=0.6, label='Losses', color='#e74c3c', density=True)
axs[1, 1].set_title("Daily (D1) RSI Distribution: Wins vs Losses", fontweight='bold')
axs[1, 1].set_xlabel("D1 RSI (14)")
axs[1, 1].set_ylabel("Density")
axs[1, 1].legend()
axs[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
chart_path = PROJECT_ROOT / "research" / "gbpusd_5tier_loss_forensics.png"
plt.savefig(chart_path, dpi=150)
print(f"\nSaved Forensic Charts to: {chart_path}")
