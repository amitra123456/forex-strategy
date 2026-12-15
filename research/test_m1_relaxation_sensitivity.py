"""
RESEARCH SENSITIVITY: RELAXING OR REMOVING THE M1 FILTER ON EUR/USD 5-TIER HYBRID
================================================================================
Investigates:
1. What happens if NO M1 filter is used?
2. What happens if M1 threshold is relaxed to 0.45 or 0.40?
3. Compares with M1 >= 0.50, >= 0.52, and >= 0.55
All tests run with:
- 5-Tier Hybrid Engine (W1 -> D1 -> H4 -> H1 -> M15)
- Calibrated Intraday: 1.5x SL / 4.5x TP / 32-bar max hold
- Daily 200 EMA Wall Shield (1.0x ATR buffer)
- Core Session: 09:00 - 16:30 UTC
"""

import sys
import os
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from analysis.simulation_engine import compute_ml_probabilities

data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_MTF_5TIER_12Y_models.joblib"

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

raw_m15 = df[["time", "open", "high", "low", "close", "volume"]].copy()
df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")

N = len(df)
times = df["time"].values
opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = (df["atr_15"].values * 10000.0)
hours = df["time"].dt.hour.values
minutes = df["time"].dt.minute.values
dows = df["time"].dt.dayofweek.values
states = df["state"].values
prev_states = df["prev_state"].values
p_m1_arr = df["p_m1"].values
d1_200_dists = df["dist_d1_ema200_atr"].values

def simulate(m1_filter_type):
    trades = []
    last_exit = -1
    sl_mult = 1.5; tp_mult = 4.5; max_hold = 32

    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; mn = minutes[i]; dow = dows[i]
        time_decimal = hr + mn / 60.0
        if not (9.0 <= time_decimal <= 16.5): continue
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
        if m1_filter_type == "none":
            pass
        elif m1_filter_type == "m1_040":
            if sig == "BUY" and m1_val < 0.40: continue
            if sig == "SELL" and m1_val > 0.60: continue
        elif m1_filter_type == "m1_045":
            if sig == "BUY" and m1_val < 0.45: continue
            if sig == "SELL" and m1_val > 0.55: continue
        elif m1_filter_type == "m1_050":
            if sig == "BUY" and m1_val < 0.50: continue
            if sig == "SELL" and m1_val > 0.50: continue
        elif m1_filter_type == "m1_052":
            if sig == "BUY" and m1_val < 0.52: continue
            if sig == "SELL" and m1_val > 0.48: continue
        elif m1_filter_type == "m1_055":
            if sig == "BUY" and m1_val < 0.55: continue
            if sig == "SELL" and m1_val > 0.45: continue

        # 200 EMA Wall Shield
        d200 = d1_200_dists[i]
        if sig == "BUY" and (-1.0 <= d200 <= 0.0): continue
        if sig == "SELL" and (0.0 <= d200 <= 1.0): continue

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
        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

        trades.append({
            "entry_time": entry_dt,
            "year": entry_dt.year,
            "is_oos": is_oos,
            "pnl_r": pnl_r,
            "is_win": 1 if pnl_r > 0 else 0
        })
        last_exit = exit_idx + 1

    tdf = pd.DataFrame(trades)
    n = len(tdf)
    wr = (tdf["is_win"].sum() / n * 100.0) if n > 0 else 0
    gw = tdf[tdf["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(tdf[tdf["pnl_r"] <= 0]["pnl_r"].sum())
    pf = (gw / gl) if gl > 0 else 99.0
    net_r = tdf["pnl_r"].sum()

    equity = 10000.0 + tdf["pnl_r"].cumsum() * 100.0
    peak = equity.cummax()
    max_dd = ((equity - peak) / peak * 100.0).min()

    oos = tdf[tdf["is_oos"]]
    oos_n = len(oos)
    oos_wr = (oos["is_win"].sum() / oos_n * 100.0) if oos_n > 0 else 0
    oos_gw = oos[oos["pnl_r"] > 0]["pnl_r"].sum()
    oos_gl = abs(oos[oos["pnl_r"] <= 0]["pnl_r"].sum())
    oos_pf = (oos_gw / oos_gl) if oos_gl > 0 else 99.0
    oos_r = oos["pnl_r"].sum()

    is_df = tdf[~tdf["is_oos"]]
    is_n = len(is_df)
    is_wr = (is_df["is_win"].sum() / is_n * 100.0) if is_n > 0 else 0
    is_gw = is_df[is_df["pnl_r"] > 0]["pnl_r"].sum()
    is_gl = abs(is_df[is_df["pnl_r"] <= 0]["pnl_r"].sum())
    is_pf = (is_gw / is_gl) if is_gl > 0 else 99.0
    is_r = is_df["pnl_r"].sum()

    return {
        "type": m1_filter_type,
        "trades": n,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "max_dd": max_dd,
        "is_trades": is_n,
        "is_wr": is_wr,
        "is_pf": is_pf,
        "is_r": is_r,
        "oos_trades": oos_n,
        "oos_wr": oos_wr,
        "oos_pf": oos_pf,
        "oos_r": oos_r
    }

filters = [
    ("No M1 Filter (Raw 5-Tier + 200D)", "none"),
    ("Relaxed M1 >= 0.40 (Allow Mild Counter)", "m1_040"),
    ("Relaxed M1 >= 0.45 (Allow Neutral)", "m1_045"),
    ("Directional M1 >= 0.50 (Current Core)", "m1_050"),
    ("M1-Sniper Elite >= 0.52 (GBPUSD Standard)", "m1_052"),
    ("M1-Sniper High >= 0.55 (High Conviction)", "m1_055")
]

results = []
for label, f_type in filters:
    res = simulate(f_type)
    res["label"] = label
    results.append(res)

print("=" * 115)
print("M1 FILTER RELAXATION & SENSITIVITY BENCHMARK (12.8 YEARS / 315,084 BARS)")
print("=" * 115)
header = f"{'Configuration':<38} | {'Trades':<6} | {'Win %':<6} | {'12Y PF':<6} | {'12Y Net R':<10} | {'Max DD':<7} | {'OOS Tr':<6} | {'OOS WR':<6} | {'OOS PF':<6} | {'OOS Net R':<9}"
print(header)
print("-" * 115)
for r in results:
    print(f"{r['label']:<38} | {r['trades']:<6} | {r['wr']:>5.1f}% | {r['pf']:>5.2f} | {r['net_r']:>+8.1f} R | {r['max_dd']:>6.1f}% | {r['oos_trades']:<6} | {r['oos_wr']:>5.1f}% | {r['oos_pf']:>5.2f} | {r['oos_r']:>+7.1f} R")

# Let's also isolate the "marginal trades" between None and 0.50
print("\n" + "=" * 115)
print("AUDITING THE TRADES PRUNED BY M1 >= 0.50 (THE COUNTER-MOMENTUM TRADES)")
print("=" * 115)

# Run simulation isolating trades where M1 was opposing the 5-Tier signal (< 0.50 for BUY, > 0.50 for SELL)
blocked_trades = []
last_exit = -1
sl_mult = 1.5; tp_mult = 4.5; max_hold = 32

for i in range(100, N - 1):
    if i <= last_exit: continue
    hr = hours[i]; mn = minutes[i]; dow = dows[i]
    time_decimal = hr + mn / 60.0
    if not (9.0 <= time_decimal <= 16.5): continue
    if dow == 0 and hr < 7: continue
    if dow == 4 and hr >= 15: continue

    p_st = prev_states[i]; c_st = states[i]
    sig = None
    if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL": sig = "BUY"
    elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR": sig = "SELL"
    elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL": sig = "BUY"
    elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR": sig = "SELL"
    if sig is None: continue

    # 200 EMA Wall Shield
    d200 = d1_200_dists[i]
    if sig == "BUY" and (-1.0 <= d200 <= 0.0): continue
    if sig == "SELL" and (0.0 <= d200 <= 1.0): continue

    m1_val = p_m1_arr[i]
    # Check if this trade is opposing M1
    is_opposing = False
    if sig == "BUY" and m1_val < 0.50: is_opposing = True
    if sig == "SELL" and m1_val > 0.50: is_opposing = True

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
    entry_dt = pd.to_datetime(times[i + 1], utc=True)
    is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

    if is_opposing:
        blocked_trades.append({
            "entry_time": entry_dt,
            "is_oos": is_oos,
            "pnl_r": pnl_r,
            "is_win": 1 if pnl_r > 0 else 0,
            "p_m1": m1_val,
            "side": sig
        })
    last_exit = exit_idx + 1

bdf = pd.DataFrame(blocked_trades)
b_n = len(bdf)
b_wins = bdf[bdf["pnl_r"] > 0]
b_losses = bdf[bdf["pnl_r"] <= 0]
b_wr = len(b_wins) / b_n * 100.0 if b_n > 0 else 0.0
b_gw = b_wins["pnl_r"].sum()
b_gl = abs(b_losses["pnl_r"].sum())
b_pf = b_gw / b_gl if b_gl > 0 else 0.0

oos_b = bdf[bdf["is_oos"]]
oos_b_n = len(oos_b)
oos_b_w = oos_b[oos_b["pnl_r"] > 0]
oos_b_l = oos_b[oos_b["pnl_r"] <= 0]
oos_b_wr = len(oos_b_w) / oos_b_n * 100.0 if oos_b_n > 0 else 0.0
oos_b_gw = oos_b_w["pnl_r"].sum()
oos_b_gl = abs(oos_b_l["pnl_r"].sum())
oos_b_pf = oos_b_gw / oos_b_gl if oos_b_gl > 0 else 0.0

print(f"Total Opposing Trades Pruned by M1 >= 0.50: {b_n}")
print(f"12Y Blocked WR: {b_wr:.1f}% | 12Y Blocked PF: {b_pf:.2f} | 12Y Blocked Net R: {bdf['pnl_r'].sum():+.1f} R")
print(f"Blind OOS (2022-2026) Blocked Trades: {oos_b_n}")
print(f"Blind OOS Blocked WR: {oos_b_wr:.1f}% | Blind OOS Blocked PF: {oos_b_pf:.2f} | Blind OOS Net R: {oos_b['pnl_r'].sum():+.1f} R")

# Save summary plot
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

labels = [r["label"].split(" (")[0] for r in results]
net_r_12y = [r["net_r"] for r in results]
net_r_oos = [r["oos_r"] for r in results]
pf_oos = [r["oos_pf"] for r in results]

x = np.arange(len(labels))
width = 0.35

ax1.bar(x - width/2, net_r_12y, width, label='12Y Net Alpha (R)', color='#1f77b4')
ax1.bar(x + width/2, net_r_oos, width, label='Blind OOS Net Alpha (R)', color='#2ca02c')
ax1.axhline(0, color='black', linestyle='--', alpha=0.5)
ax1.set_title("12Y Net Alpha vs Blind OOS (2022-2026) by M1 Filter", fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
ax1.set_ylabel("Net Return (R)")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(labels, pf_oos, marker='s', color='#d62728', linewidth=2.5, label='Blind OOS Profit Factor')
ax2.axhline(1.0, color='gray', linestyle=':', label='Breakeven (PF = 1.0)')
ax2.set_title("Blind OOS Profit Factor Progression", fontsize=12, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(labels, rotation=30, ha='right', fontsize=9)
ax2.set_ylabel("Profit Factor")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
chart_path = PROJECT_ROOT / "research" / "eurusd_m1_relaxation_study.png"
plt.savefig(chart_path, dpi=300)
print(f"Plot saved to {chart_path}")
