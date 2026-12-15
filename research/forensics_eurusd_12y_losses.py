"""
FORENSIC AUDIT: ROOT CAUSES OF THE ~55% LOSING TRADES IN EUR/USD (12 YEARS)
===========================================================================
Deep investigative analysis into all losing trades across 315,084 M15 bars (2014-2026):
1. MFE / Excursion Dynamics (Instant Rejections vs Near Misses)
2. Duration & Holding Time Breakdown
3. Hour of Day & Session Window Audit
4. Entry Bar Volatility & Exhaustion (ATR Ratio, Wicks)
5. Weekly (W1) Macro Context & Counter-Trend Traps
6. D1/H4 RSI Overextension & Mean Reversion Walls
7. 2022-2023 Regime Shift Autopsy (Parity Crash & Low Volatility Chop)
8. Pruning Simulation: Identifying filters to cut losses and push WR above 55%+
"""

import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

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
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities

data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_MTF_5TIER_12Y_models.joblib"

print("=" * 95)
print("LOADING DATA & 5-TIER PREDICTIONS FOR EUR/USD 12-YEAR LOSS FORENSICS...")
print("=" * 95)

df = pd.read_parquet(data_path)
df["time"] = pd.to_datetime(df["time"], utc=True)
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

bundle = joblib.load(bundle_path)

df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

df["d1_state"] = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
df["h4_state"] = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
df["h1_state"] = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
df["m15_state"] = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")
df["state"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"] + "_" + df["m15_state"]
df["prev_state"] = df["state"].shift(1)

raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
    raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")

N = len(df)
times = df["time"].values
opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = (df["atr_15"].values * 10000.0)
hours = df["time"].dt.hour.values
dows = df["time"].dt.dayofweek.values
states = df["state"].values
prev_states = df["prev_state"].values
p_m1_arr = df["p_m1"].values

# Weekly & Daily Indicator arrays for context forensic
dist_w1_ema50 = df["dist_w1_ema50_atr"].values
dist_d1_ema200 = df["dist_d1_ema200_atr"].values
d1_rsi = df["d1_rsi14"].values
h4_rsi = df["h4_rsi14"].values
atr_ratios = df["atr_ratio"].values
body_ratios = df["candle_body_ratio"].values

sl_mult = 2.5; tp_mult = 7.5; max_hold = 80
trades = []
last_exit = -1

for i in range(100, N - 1):
    if i <= last_exit: continue
    hr = hours[i]; dow = dows[i]
    if not (7 <= hr <= 17) or hr == 8: continue
    if dow == 0 and hr < 7: continue
    if dow == 4 and hr >= 15: continue

    p_st = prev_states[i]; c_st = states[i]
    sig = None; s_name = None

    if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL": sig = "BUY"; s_name = "BULL_BULL_BULL"
    elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR": sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
    elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL": sig = "BUY"; s_name = "BULL_BULL_BEAR"
    elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR": sig = "SELL"; s_name = "BEAR_BEAR_BULL"

    if sig is None: continue

    m1_val = p_m1_arr[i]
    # M1 Agreement
    if sig == "BUY" and m1_val < 0.50: continue
    if sig == "SELL" and m1_val > 0.50: continue

    entry_p = opens[i + 1]
    atr_p = atrs[i] if atrs[i] > 3.0 else 10.0
    sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
    tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)

    exit_p = None; exit_idx = None
    max_fav_price = entry_p
    max_adv_price = entry_p

    for k in range(i + 1, min(i + 1 + max_hold, N)):
        if sig == "BUY":
            if highs[k] > max_fav_price: max_fav_price = highs[k]
            if lows[k] < max_adv_price: max_adv_price = lows[k]
        else:
            if lows[k] < max_fav_price: max_fav_price = lows[k]
            if highs[k] > max_adv_price: max_adv_price = highs[k]

        if dows[k] == 4 and hours[k] >= 19:
            exit_p = closes[k]; exit_idx = k; break
        if sig == "BUY":
            if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
            elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
        else:
            if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
            elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break

    if exit_p is None:
        exit_idx = min(i + max_hold, N - 1); exit_p = closes[exit_idx]

    pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
    risk_pips = sl_mult * atr_p
    pnl_r = pnl_pips / risk_pips
    pnl_dollar = pnl_r * 100.0

    mfe_pips = (max_fav_price - entry_p) * 10000.0 if sig == "BUY" else (entry_p - max_fav_price) * 10000.0
    mae_pips = (entry_p - max_adv_price) * 10000.0 if sig == "BUY" else (max_adv_price - entry_p) * 10000.0
    mfe_r = mfe_pips / risk_pips
    mae_r = mae_pips / risk_pips

    entry_dt = pd.to_datetime(times[i + 1], utc=True)
    exit_dt = pd.to_datetime(times[exit_idx], utc=True)
    bars_held = exit_idx - (i + 1)
    is_win = 1 if pnl_r > 0 else 0

    # Weekly Trend Concordance
    # If BUY: w1_trend_agree is True if close > w1_ema50 (dist_w1_ema50 > 0)
    w1_dist = dist_w1_ema50[i]
    w1_agree = (sig == "BUY" and w1_dist >= 0) or (sig == "SELL" and w1_dist <= 0)

    # Daily 200 EMA Wall:
    # If BUY: entering when price is right below D1 EMA200 (-1.5 < dist < 0)
    d1_200_dist = dist_d1_ema200[i]
    hitting_d1_200_wall = (sig == "BUY" and -1.0 <= d1_200_dist <= 0.0) or (sig == "SELL" and 0.0 <= d1_200_dist <= 1.0)

    # RSI Overextension:
    rsi_overextended = (sig == "BUY" and (d1_rsi[i] >= 68 or h4_rsi[i] >= 72)) or (sig == "SELL" and (d1_rsi[i] <= 32 or h4_rsi[i] <= 28))

    # Entry Volatility Climax:
    atr_climactic = (atr_ratios[i] >= 1.40)

    trades.append({
        "entry_time": entry_dt,
        "year": entry_dt.year,
        "hour": hr,
        "dow": dow,
        "setup": s_name,
        "side": sig,
        "pnl_r": pnl_r,
        "pnl_dollar": pnl_dollar,
        "is_win": is_win,
        "bars_held": bars_held,
        "mfe_r": mfe_r,
        "mae_r": mae_r,
        "m1_prob": m1_val,
        "atr_pips": atr_p,
        "atr_ratio": atr_ratios[i],
        "body_ratio": body_ratios[i],
        "w1_dist": w1_dist,
        "w1_agree": w1_agree,
        "d1_200_dist": d1_200_dist,
        "hitting_d1_200_wall": hitting_d1_200_wall,
        "d1_rsi": d1_rsi[i],
        "h4_rsi": h4_rsi[i],
        "rsi_overextended": rsi_overextended,
        "atr_climactic": atr_climactic
    })
    last_exit = exit_idx + 1

tdf = pd.DataFrame(trades)
wins = tdf[tdf["is_win"] == 1]
losses = tdf[tdf["is_win"] == 0]

print("\n" + "=" * 95)
print(f"FORENSIC OVERVIEW: {len(tdf):,} TOTAL TRADES ({len(wins)} WINS / {len(losses)} LOSSES = {len(losses)/len(tdf)*100:.1f}% LOSS RATE)")
print("=" * 95)

# ------------------------------------------------------------------------------
# 1. MFE / EXCURSION FORENSICS
# ------------------------------------------------------------------------------
print("\n--- 1. MFE (MAXIMUM FAVORABLE EXCURSION) DYNAMICS ---")
print(f"Average MFE for Winning Trades:  {wins['mfe_r'].mean():.2f} R")
print(f"Average MFE for Losing Trades:   {losses['mfe_r'].mean():.2f} R")

instant_rejections = (losses["mfe_r"] < 0.50).mean() * 100.0
mod_excursion = ((losses["mfe_r"] >= 0.50) & (losses["mfe_r"] < 1.50)).mean() * 100.0
near_misses = (losses["mfe_r"] >= 1.50).mean() * 100.0

print(f"\nBreakdown of the {len(losses)} Losing Trades by Peak Profit Reached:")
print(f"  * Instant Rejections (MFE < 0.50 R):         {instant_rejections:.1f}% ({int(len(losses)*instant_rejections/100)} trades)")
print(f"    -> Trade moved adverse almost immediately; never reached even half risk unit of profit.")
print(f"  * Moderate Drift (0.50 R <= MFE < 1.50 R):   {mod_excursion:.1f}% ({int(len(losses)*mod_excursion/100)} trades)")
print(f"    -> Pushed slightly in direction, stalled in choppy range, then reversed to SL.")
print(f"  * Near-Miss Runners (MFE >= 1.50 R):         {near_misses:.1f}% ({int(len(losses)*near_misses/100)} trades)")
print(f"    -> Reached significant profit (>= +1.5R) before reversing all the way to stop-loss.")

# ------------------------------------------------------------------------------
# 2. DURATION & HOLDING TIME FORENSICS
# ------------------------------------------------------------------------------
print("\n--- 2. HOLDING DURATION & TIME-TO-STOP ---")
print(f"Average Bars Held for Wins:    {wins['bars_held'].mean():.1f} bars ({wins['bars_held'].mean()*15/60:.1f} hours)")
print(f"Average Bars Held for Losses:  {losses['bars_held'].mean():.1f} bars ({losses['bars_held'].mean()*15/60:.1f} hours)")

fast_stops = (losses["bars_held"] <= 8).mean() * 100.0
medium_stops = ((losses["bars_held"] > 8) & (losses["bars_held"] <= 32)).mean() * 100.0
slow_bleeders = (losses["bars_held"] > 32).mean() * 100.0
print(f"  * Fast Shock Rejections (<= 2 hours / 8 bars):  {fast_stops:.1f}%")
print(f"  * Mid-Session Stops (2 to 8 hours / 8-32 bars):  {medium_stops:.1f}%")
print(f"  * Overnight Bleeders (> 8 hours / 32 bars):      {slow_bleeders:.1f}%")

# ------------------------------------------------------------------------------
# 3. WEEKLY (W1) MACRO CONTEXT & COUNTER-TREND TRAPS
# ------------------------------------------------------------------------------
print("\n--- 3. WEEKLY (W1) MACRO CONTEXT & COUNTER-TREND TRAPS ---")
w_agree_wr = tdf[tdf["w1_agree"] == True]["is_win"].mean() * 100.0
w_disagree_wr = tdf[tdf["w1_agree"] == False]["is_win"].mean() * 100.0
w_disagree_count = len(tdf[tdf["w1_agree"] == False])
print(f"Trades ALIGNED with Weekly W1 Trend (dist_w1_ema50):     {len(tdf[tdf['w1_agree'] == True])} tr | Win Rate: {w_agree_wr:.1f}%")
print(f"Trades FIGHTING Weekly W1 Trend (Counter-W1):            {w_disagree_count} tr | Win Rate: {w_disagree_wr:.1f}% (Loss Rate: {100-w_disagree_wr:.1f}%)")
print(f"  -> Fighting the Weekly structural trend causes {len(losses[losses['w1_agree'] == False])} losses ({len(losses[losses['w1_agree'] == False])/len(losses)*100:.1f}% of all losses)!")

# ------------------------------------------------------------------------------
# 4. ENTRY VOLATILITY CLIMAX & NEWS SPIKE EXHAUSTION
# ------------------------------------------------------------------------------
print("\n--- 4. ENTRY VOLATILITY CLIMAX & NEWS SPIKE EXHAUSTION ---")
clim_wr = tdf[tdf["atr_climactic"] == True]["is_win"].mean() * 100.0
norm_wr = tdf[tdf["atr_climactic"] == False]["is_win"].mean() * 100.0
print(f"Normal Volatility Entries (ATR Ratio < 1.40):            {len(tdf[tdf['atr_climactic'] == False])} tr | Win Rate: {norm_wr:.1f}%")
print(f"Climactic News Spike Entries (ATR Ratio >= 1.40):         {len(tdf[tdf['atr_climactic'] == True])} tr | Win Rate: {clim_wr:.1f}% (Loss Rate: {100-clim_wr:.1f}%)")

# ------------------------------------------------------------------------------
# 5. RSI OVEREXTENSION AT ENTRY
# ------------------------------------------------------------------------------
print("\n--- 5. HTF (D1 / H4) RSI OVEREXTENSION ---")
rsi_wr = tdf[tdf["rsi_overextended"] == True]["is_win"].mean() * 100.0
rsi_norm_wr = tdf[tdf["rsi_overextended"] == False]["is_win"].mean() * 100.0
print(f"Normal RSI Entries:                                      {len(tdf[tdf['rsi_overextended'] == False])} tr | Win Rate: {rsi_norm_wr:.1f}%")
print(f"Overextended Entries (D1 RSI >= 68/<= 32 or H4 >= 72/<= 28): {len(tdf[tdf['rsi_overextended'] == True])} tr | Win Rate: {rsi_wr:.1f}% (Loss Rate: {100-rsi_wr:.1f}%)")

# ------------------------------------------------------------------------------
# 6. DAILY 200 EMA MEAN REVERSION WALL
# ------------------------------------------------------------------------------
print("\n--- 6. DAILY 200 EMA CONFRONTATION ---")
wall_wr = tdf[tdf["hitting_d1_200_wall"] == True]["is_win"].mean() * 100.0
wall_norm_wr = tdf[tdf["hitting_d1_200_wall"] == False]["is_win"].mean() * 100.0
print(f"Entries Free from D1 200 EMA:                            {len(tdf[tdf['hitting_d1_200_wall'] == False])} tr | Win Rate: {wall_norm_wr:.1f}%")
print(f"Entries Slamming into D1 200 EMA Wall:                   {len(tdf[tdf['hitting_d1_200_wall'] == True])} tr | Win Rate: {wall_wr:.1f}% (Loss Rate: {100-wall_wr:.1f}%)")

# ------------------------------------------------------------------------------
# 7. SESSION TIMING AUDIT (HOUR OF DAY)
# ------------------------------------------------------------------------------
print("\n--- 7. SESSION TIMING AUDIT (WIN RATE BY ENTRY HOUR UTC) ---")
hr_grp = tdf.groupby("hour")["is_win"].agg(["count", "mean"])
hr_grp["wr"] = hr_grp["mean"] * 100.0
hr_grp["loss_rate"] = 100.0 - hr_grp["wr"]
print(f"{'Hour (UTC)':<12} | {'Trades':<8} | {'Win Rate':<10} | {'Loss Rate':<10} | {'Primary Session Activity':<30}")
print("-" * 75)
session_labels = {
    7: "London Pre-Open Breakout",
    9: "London Core Trend Expansion",
    10: "London Morning Auction",
    11: "European Midday Drift",
    12: "NY Pre-Market Positioning",
    13: "US Data / Pre-Open",
    14: "US Morning Core Overlap",
    15: "US Core / London Fix Approaching",
    16: "London Fix Auction (16:00 UTC)",
    17: "London Floor Close / Post-Fix Churn"
}
for h, row in hr_grp.iterrows():
    lbl = session_labels.get(h, "Regular Intraday")
    print(f"{h:02d}:00 UTC     | {int(row['count']):<8} | {row['wr']:5.1f}%     | {row['loss_rate']:5.1f}%     | {lbl}")

# ------------------------------------------------------------------------------
# 8. PRUNING SIMULATION: COMBINING THE SHIELDS
# ------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("TESTING PROGRESSIVE LOSS-PRUNING SHIELDS ON EUR/USD")
print("=" * 95)
print(f"{'Shield Configuration':<46} | {'Trades':<7} | {'Win Rate':<9} | {'PF':<6} | {'Net Alpha':<12} | {'Losses Cut':<12}")
print("-" * 95)

def eval_shield(sub, label):
    total = len(sub)
    if total == 0: return
    w = len(sub[sub["is_win"] == 1])
    l = len(sub[sub["is_win"] == 0])
    wr = w / total * 100.0
    gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    net_r = sub["pnl_r"].sum()
    cut = len(losses) - l
    print(f"{label:<46} | {total:<7} | {wr:5.1f}%    | {pf:4.2f} | {net_r:+8.1f} R   | -{cut} ({cut/len(losses)*100:.1f}%)")

eval_shield(tdf, "0. Baseline M1-Confirmed Symmetric Elite 4")

# Shield 1: Block Counter-W1 trades
s1 = tdf[tdf["w1_agree"] == True]
eval_shield(s1, "1. Shield 1: Require Weekly W1 Trend Agreement")

# Shield 2: Block Climactic Volatility Entries (ATR Ratio < 1.40)
s2 = tdf[tdf["atr_climactic"] == False]
eval_shield(s2, "2. Shield 2: Anti-News Volatility Climax Guard")

# Shield 3: Block HTF RSI Overextension
s3 = tdf[tdf["rsi_overextended"] == False]
eval_shield(s3, "3. Shield 3: HTF RSI Overextension Shield")

# Shield 4: Session Optimization (Block 11:00 Lunch & 17:00 Churn)
s4 = tdf[~tdf["hour"].isin([11, 17])]
eval_shield(s4, "4. Shield 4: Eliminate 11:00 & 17:00 Low Edge Hours")

# Shield 5: Combined Master Armor (Shields 1 + 2 + 3 + 4)
s_master = tdf[
    (tdf["w1_agree"] == True) &
    (tdf["atr_climactic"] == False) &
    (tdf["rsi_overextended"] == False) &
    (~tdf["hour"].isin([11, 17]))
]
eval_shield(s_master, "5. Master Armor: W1 Trend + Anti-Climax + Core Hours")

# Save Forensic Diagnostic Visuals
fig, axs = plt.subplots(2, 2, figsize=(15, 10))

# MFE Distribution
axs[0, 0].hist(losses["mfe_r"], bins=25, alpha=0.7, color="#e74c3c", edgecolor="black")
axs[0, 0].axvline(0.5, color="black", linestyle="--", lw=1.5, label="Instant Rejection (<0.5R)")
axs[0, 0].set_title(f"Losing Trades MFE Distribution ({instant_rejections:.1f}% Instant Rejections)", fontweight="bold")
axs[0, 0].set_xlabel("Peak Favorable Excursion (R Units)")
axs[0, 0].set_ylabel("Number of Losses")
axs[0, 0].legend()
axs[0, 0].grid(True, alpha=0.3)

# Loss Rate by Hour
hours_x = hr_grp.index.values
axs[0, 1].bar(hours_x, hr_grp["loss_rate"].values, color="#e67e22", edgecolor="black", alpha=0.8)
axs[0, 1].axhline(len(losses)/len(tdf)*100, color="red", linestyle="--", label=f"Average Loss Rate ({len(losses)/len(tdf)*100:.1f}%)")
axs[0, 1].set_title("Loss Rate (%) by Entry Hour (UTC)", fontweight="bold")
axs[0, 1].set_xlabel("Hour of Day (UTC)")
axs[0, 1].set_ylabel("Loss Rate (%)")
axs[0, 1].set_xticks(hours_x)
axs[0, 1].legend()
axs[0, 1].grid(True, alpha=0.3)

# Win Rate: W1 Agreement vs Disagreement
w1_compare = pd.Series({"W1 Aligned": w_agree_wr, "Counter-W1": w_disagree_wr})
axs[1, 0].bar(w1_compare.index, w1_compare.values, color=["#2ecc71", "#e74c3c"], edgecolor="black", alpha=0.85)
axs[1, 0].set_title("Win Rate: Weekly Macro Aligned vs Counter-Trend", fontweight="bold")
axs[1, 0].set_ylabel("Win Rate (%)")
for i, v in enumerate(w1_compare.values):
    axs[1, 0].text(i, v + 1.0, f"{v:.1f}%", ha="center", fontweight="bold")
axs[1, 0].set_ylim(0, 70)
axs[1, 0].grid(True, alpha=0.3)

# Cumulative Alpha: Baseline vs Master Armor
s_master_cum = s_master["pnl_dollar"].cumsum()
tdf_cum = tdf["pnl_dollar"].cumsum()
axs[1, 1].plot(tdf["entry_time"], tdf_cum, label=f"Baseline M1-Confirmed (+{tdf['pnl_r'].sum():.0f}R, {len(tdf[tdf['is_win']==1])/len(tdf)*100:.1f}% WR)", color="#7f8c8d", lw=1.5)
axs[1, 1].plot(s_master["entry_time"], s_master_cum, label=f"Master Armor Protected (+{s_master['pnl_r'].sum():.0f}R, {len(s_master[s_master['is_win']==1])/len(s_master)*100:.1f}% WR)", color="#27ae60", lw=2.2)
axs[1, 1].set_title("Cumulative Alpha: Baseline vs Master Armor Pruned", fontweight="bold")
axs[1, 1].set_xlabel("Date")
axs[1, 1].set_ylabel("Net P/L ($100/R)")
axs[1, 1].legend(loc="upper left")
axs[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
out_plot = PROJECT_ROOT / "research" / "eurusd_12y_loss_forensics.png"
plt.savefig(out_plot, dpi=150)
print(f"\nSaved Loss Forensics Dashboard to: {out_plot}")
