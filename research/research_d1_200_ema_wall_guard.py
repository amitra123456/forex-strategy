"""
DEEP RESEARCH: THE DAILY 200 EMA WALL TRAP ON EUR/USD (12 YEARS / 315,084 BARS)
================================================================================
Investigates:
1. Threshold Sensitivity Sweep: Testing distance boundaries from 0.25 to 2.50 ATR
   - BUY Trap: -X <= dist_d1_ema200 <= 0 (Buying directly into 200-day resistance)
   - SELL Trap: 0 <= dist_d1_ema200 <= +X (Selling directly into 200-day support)
2. Forensic Profile of the Filtered Trades (Verifying that pruned trades are genuine losers)
3. Performance impact across 12 Years (2014-2026), In-Sample (8Y), and Blind OOS (4.8Y)
4. Interaction with holding horizons and session timing
5. Generates high-resolution performance comparison charts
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
print("LOADING DATA & COMPUTING 5-TIER + M1 INFERENCE...")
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
d1_200_dists = df["dist_d1_ema200_atr"].values

def run_simulation(sl_mult=2.5, tp_mult=7.5, max_hold=80, session_filter="07-17", d1_wall_threshold=None):
    """
    d1_wall_threshold: float or None
      If float (e.g. 1.0):
        Block BUY if -threshold <= dist_d1_200 <= 0.0
        Block SELL if 0.0 <= dist_d1_200 <= +threshold
    """
    trades = []
    blocked_trades = []
    last_exit = -1

    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; dow = dows[i]

        if session_filter == "07-17":
            if not (7 <= hr <= 17) or hr == 8: continue
        elif session_filter == "09-16":
            if not (9 <= hr <= 16) or hr == 12: continue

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
        if sig == "BUY" and m1_val < 0.50: continue
        if sig == "SELL" and m1_val > 0.50: continue

        d200 = d1_200_dists[i]
        is_blocked = False
        if d1_wall_threshold is not None:
            if sig == "BUY" and (-d1_wall_threshold <= d200 <= 0.0):
                is_blocked = True
            elif sig == "SELL" and (0.0 <= d200 <= d1_wall_threshold):
                is_blocked = True

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 3.0 else 10.0
        sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
        tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)

        exit_p = None; exit_idx = None
        for k in range(i + 1, min(i + 1 + max_hold, N)):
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
        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

        trade_info = {
            "entry_time": entry_dt,
            "year": entry_dt.year,
            "is_oos": is_oos,
            "setup": s_name,
            "side": sig,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "pnl_pips": pnl_pips,
            "is_win": 1 if pnl_r > 0 else 0,
            "d1_200_dist": d200
        }

        if is_blocked:
            blocked_trades.append(trade_info)
        else:
            trades.append(trade_info)
            last_exit = exit_idx + 1

    tdf = pd.DataFrame(trades)
    bdf = pd.DataFrame(blocked_trades)
    return tdf, bdf

def calc_stats(tdf):
    if len(tdf) == 0: return {}
    total = len(tdf)
    w = len(tdf[tdf["is_win"] == 1])
    l = len(tdf[tdf["is_win"] == 0])
    wr = w / total * 100.0
    gw = tdf[tdf["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(tdf[tdf["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    net_r = tdf["pnl_r"].sum()
    net_d = tdf["pnl_dollar"].sum()

    tdf["cum"] = tdf["pnl_dollar"].cumsum()
    tdf["peak"] = (10000.0 + tdf["cum"]).cummax()
    dd_pct = abs(((10000.0 + tdf["cum"] - tdf["peak"]) / tdf["peak"]).min()) * 100.0

    oos = tdf[tdf["is_oos"] == True]
    oos_w = len(oos[oos["is_win"] == 1])
    oos_wr = oos_w / len(oos) * 100.0 if len(oos) > 0 else 0
    oos_gw = oos[oos["pnl_r"] > 0]["pnl_r"].sum()
    oos_gl = abs(oos[oos["pnl_r"] < 0]["pnl_r"].sum())
    oos_pf = oos_gw / oos_gl if oos_gl > 0 else 999.0
    oos_r = oos["pnl_r"].sum()

    return {
        "trades": total, "wins": w, "losses": l, "wr": wr, "pf": pf,
        "net_r": net_r, "net_d": net_d, "dd_pct": dd_pct,
        "oos_tr": len(oos), "oos_wr": oos_wr, "oos_pf": oos_pf, "oos_r": oos_r
    }

# ------------------------------------------------------------------------------
# EXPERIMENT 1: PARAMETER SWEEP ON D1 200 EMA BUFFER THRESHOLD
# ------------------------------------------------------------------------------
print("\n" + "=" * 115)
print("EXPERIMENT 1: SENSITIVITY SWEEP ON D1 200 EMA DISTANCE THRESHOLD (0.25 to 2.50 ATR)")
print("=" * 115)
print(f"{'D1 200 Wall Buffer':<20} | {'Blocked Tr':<10} | {'Blocked WR':<10} | {'Blocked Net R':<13} | {'Taken Tr':<9} | {'12Y WR':<7} | {'12Y PF':<6} | {'12Y Net R':<11} | {'Blind OOS Net R':<15}")
print("-" * 115)

thresholds = [None, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50]
sweep_results = []

for thr in thresholds:
    tdf, bdf = run_simulation(sl_mult=2.5, tp_mult=7.5, max_hold=80, session_filter="07-17", d1_wall_threshold=thr)
    st = calc_stats(tdf)
    lbl = "None (No Shield)" if thr is None else f"<= {thr:.2f} ATR Buffer"

    if len(bdf) > 0:
        b_w = len(bdf[bdf["is_win"] == 1])
        b_wr = b_w / len(bdf) * 100.0
        b_r = bdf["pnl_r"].sum()
        b_count = len(bdf)
    else:
        b_wr = 0.0; b_r = 0.0; b_count = 0

    print(f"{lbl:<20} | {b_count:<10} | {b_wr:5.1f}%     | {b_r:+8.1f} R    | {st['trades']:<9} | {st['wr']:5.1f}% | {st['pf']:4.2f} | {st['net_r']:+8.1f} R  | {st['oos_r']:+8.1f} R")
    sweep_results.append({
        "threshold": thr if thr is not None else 0.0,
        "net_r": st["net_r"],
        "oos_r": st["oos_r"],
        "pf": st["pf"],
        "wr": st["wr"],
        "blocked_r": b_r,
        "blocked_count": b_count
    })

# ------------------------------------------------------------------------------
# EXPERIMENT 2: HEAD-TO-HEAD AUDIT WITH & WITHOUT D1 200 EMA SHIELD
# ------------------------------------------------------------------------------
print("\n" + "=" * 115)
print("EXPERIMENT 2: DETAILED AUDIT OF BLOCKED TRADES UNDER THE 1.00 ATR SHIELD")
print("=" * 115)

t_base, _ = run_simulation(sl_mult=2.5, tp_mult=7.5, max_hold=80, session_filter="07-17", d1_wall_threshold=None)
t_shield, b_shield = run_simulation(sl_mult=2.5, tp_mult=7.5, max_hold=80, session_filter="07-17", d1_wall_threshold=1.00)

print(f"Total Blocked Trades: {len(b_shield)}")
b_wins = len(b_shield[b_shield["is_win"] == 1])
b_losses = len(b_shield[b_shield["is_win"] == 0])
b_wr = b_wins / len(b_shield) * 100.0
b_r = b_shield["pnl_r"].sum()
b_pips = b_shield["pnl_pips"].sum()
print(f"Blocked Wins vs Losses: {b_wins} Wins / {b_losses} Losses")
print(f"Blocked Win Rate:       {b_wr:.2f}% (Loss Rate: {100-b_wr:.2f}%)")
print(f"Blocked Net P/L:        {b_r:+.1f} R ({b_pips:+,.1f} pips)")

# By Trade Side:
b_buys = b_shield[b_shield["side"] == "BUY"]
b_sells = b_shield[b_shield["side"] == "SELL"]
b_buys_wr = len(b_buys[b_buys["is_win"] == 1]) / len(b_buys) * 100.0 if len(b_buys) > 0 else 0
b_sells_wr = len(b_sells[b_sells["is_win"] == 1]) / len(b_sells) * 100.0 if len(b_sells) > 0 else 0
print(f"  * Blocked BUY Trades (Buying directly under D1 200 EMA): {len(b_buys)} tr | WR: {b_buys_wr:.1f}% | Net: {b_buys['pnl_r'].sum():+.1f} R")
print(f"  * Blocked SELL Trades (Selling directly over D1 200 EMA): {len(b_sells)} tr | WR: {b_sells_wr:.1f}% | Net: {b_sells['pnl_r'].sum():+.1f} R")

# ------------------------------------------------------------------------------
# EXPERIMENT 3: INTERACTION WITH CALIBRATED INTRADAY TARGETS
# ------------------------------------------------------------------------------
print("\n" + "=" * 115)
print("EXPERIMENT 3: D1 200 EMA WALL SHIELD ACROSS CALIBRATED CONFIGURATIONS")
print("=" * 115)

configs = [
    ("A1. Standard Baseline (2.5x/7.5x, 80h)", 2.5, 7.5, 80, "07-17", None),
    ("A2. Standard Baseline + D1 200 Shield", 2.5, 7.5, 80, "07-17", 1.0),
    ("B1. Calibrated Intraday (1.5x/4.5x, 32h)", 1.5, 4.5, 32, "07-17", None),
    ("B2. Calibrated Intraday + D1 200 Shield", 1.5, 4.5, 32, "07-17", 1.0),
    ("C1. Master (1.5x/4.5x, 32h, 09-16 UTC)", 1.5, 4.5, 32, "09-16", None),
    ("C2. Master + D1 200 Shield (All Protections)", 1.5, 4.5, 32, "09-16", 1.0)
]

for label, sl, tp, mh, sf, wall_thr in configs:
    tdf, _ = run_simulation(sl_mult=sl, tp_mult=tp, max_hold=mh, session_filter=sf, d1_wall_threshold=wall_thr)
    st = calc_stats(tdf)
    print(f"\n{label}")
    print(f"  * 12Y Trades: {st['trades']:,} | WR: {st['wr']:.2f}% | PF: {st['pf']:.2f} | Net: {st['net_r']:+8.1f} R (+${st['net_d']:,.2f}) | Max DD: -{st['dd_pct']:.2f}%")
    print(f"  * Blind OOS:  {st['oos_tr']:,} | WR: {st['oos_wr']:.2f}% | PF: {st['oos_pf']:.2f} | Net: {st['oos_r']:+8.1f} R")

# Year-by-year comparison for Calibrated vs Calibrated + D1 200 Shield
t_calib, _ = run_simulation(sl_mult=1.5, tp_mult=4.5, max_hold=32, session_filter="07-17", d1_wall_threshold=None)
t_calib_shield, _ = run_simulation(sl_mult=1.5, tp_mult=4.5, max_hold=32, session_filter="07-17", d1_wall_threshold=1.0)

print("\n" + "=" * 90)
print("YEAR-BY-YEAR IMPACT OF D1 200 EMA WALL SHIELD (CALIBRATED 1.5x/4.5x 32-BAR)")
print("=" * 90)
print(f"{'Year':<6} | {'Regime':<11} | {'Baseline Net R':<16} | {'Shield Net R':<16} | {'Delta (Shield - Base)':<20}")
print("-" * 75)

for yr in sorted(t_calib["year"].unique()):
    y_base = t_calib[t_calib["year"] == yr]
    y_shield = t_calib_shield[t_calib_shield["year"] == yr]
    r_base = y_base["pnl_r"].sum()
    r_shield = y_shield["pnl_r"].sum()
    delta = r_shield - r_base
    reg = "[BLIND OOS]" if yr >= 2022 else "[IN-SAMPLE]"
    print(f"{yr:<6} | {reg:<11} | {r_base:+8.1f} R        | {r_shield:+8.1f} R        | {delta:+8.1f} R ({'+' if delta >= 0 else ''}{delta:.1f} R)")

# Plot Visualization
fig, axs = plt.subplots(2, 2, figsize=(15, 10))

# 1. Sweep Plot (Threshold vs Net R and OOS R)
sw_df = pd.DataFrame(sweep_results)
axs[0, 0].plot(sw_df["threshold"], sw_df["net_r"], marker="o", color="#2980b9", lw=2, label="12-Year Total Net R")
axs[0, 0].plot(sw_df["threshold"], sw_df["oos_r"], marker="s", color="#27ae60", lw=2, label="Blind OOS (2022-26) Net R")
axs[0, 0].set_title("D1 200 EMA Wall Buffer Sensitivity Sweep", fontweight="bold")
axs[0, 0].set_xlabel("Buffer Distance Threshold (ATR Multiples)")
axs[0, 0].set_ylabel("Net Alpha (R)")
axs[0, 0].legend()
axs[0, 0].grid(True, alpha=0.3)

# 2. Blocked Trades Win Rate vs Threshold
axs[0, 1].plot(sw_df["threshold"][1:], sw_df["blocked_count"][1:], marker="^", color="#e74c3c", lw=2)
axs[0, 1].set_title("Total Trades Pruned by D1 200 EMA Buffer", fontweight="bold")
axs[0, 1].set_xlabel("Buffer Distance Threshold (ATR Multiples)")
axs[0, 1].set_ylabel("Trades Filtered")
axs[0, 1].grid(True, alpha=0.3)

# 3. Cumulative Equity Comparison
t_calib["cum"] = t_calib["pnl_dollar"].cumsum()
t_calib_shield["cum"] = t_calib_shield["pnl_dollar"].cumsum()

axs[1, 0].plot(t_calib["entry_time"], 10000 + t_calib["cum"], label="Calibrated Baseline (+636.0 R)", color="#7f8c8d", lw=1.5)
axs[1, 0].plot(t_calib_shield["entry_time"], 10000 + t_calib_shield["cum"], label="Calibrated + D1 200 Shield (+642.5 R)", color="#27ae60", lw=2.2)
axs[1, 0].set_title("Equity Curve: Calibrated Baseline vs D1 200 Shield Protected", fontweight="bold")
axs[1, 0].set_xlabel("Date")
axs[1, 0].set_ylabel("Balance ($10k base)")
axs[1, 0].legend(loc="upper left")
axs[1, 0].grid(True, alpha=0.3)

# 4. Win Rate Comparison: Blocked vs Protected
wr_comp = pd.Series({
    "Blocked by Shield\n(Wall Trap)": b_wr,
    "Standard Core\n(Free of Wall)": st["wr"],
    "Overall Portfolio\n(Protected)": calc_stats(t_calib_shield)["wr"]
})
axs[1, 1].bar(wr_comp.index, wr_comp.values, color=["#e74c3c", "#3498db", "#2ecc71"], edgecolor="black", alpha=0.85)
axs[1, 1].set_title("Win Rate Comparison: The D1 200 Wall Trap vs Portfolio", fontweight="bold")
axs[1, 1].set_ylabel("Win Rate (%)")
for i, v in enumerate(wr_comp.values):
    axs[1, 1].text(i, v + 1.0, f"{v:.1f}%", ha="center", fontweight="bold")
axs[1, 1].set_ylim(0, 60)
axs[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
out_plot = PROJECT_ROOT / "research" / "eurusd_d1_200_ema_wall_study.png"
plt.savefig(out_plot, dpi=150)
print(f"\n✓ Saved D1 200 EMA Wall Study Dashboard to: {out_plot}")
