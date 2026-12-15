"""
TARGETED LOSS REMEDIES ON EUR/USD 12-YEAR 5-TIER ENGINE
=======================================================
Tests targeted remedies for the identified root causes of losses:
1. Remedy 1: Eliminate 07:00 UTC Pre-Open Trap & 12:00 Lunch Lull (Session: 09:00 - 16:30 UTC)
2. Remedy 2: Anti-D1 200 EMA Wall Guard (Don't buy into D1 200 EMA resistance)
3. Remedy 3: Calibrated 32-Bar (8h) Horizon + 1.5x SL / 4.5x TP (Eliminate overnight bleeders)
4. Remedy 4: Combined Composite Shield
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
import warnings
warnings.filterwarnings("ignore")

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

def run_sim(sl_mult=1.5, tp_mult=4.5, max_hold=32, block_07=True, block_d1_200_wall=True):
    trades = []
    last_exit = -1
    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; dow = dows[i]

        # Session filtering
        if block_07:
            # Active Window: 09:00 - 16:30 UTC (skip 07:00 trap, 08:00 fix, and 17:00 floor close)
            if not (9 <= hr <= 16) or hr == 12: continue
        else:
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

        # M1 agreement
        m1_val = p_m1_arr[i]
        if sig == "BUY" and m1_val < 0.50: continue
        if sig == "SELL" and m1_val > 0.50: continue

        # Anti-D1 200 EMA Wall Shield
        if block_d1_200_wall:
            d200 = d1_200_dists[i]
            # Don't buy if price is right below D1 200 EMA (-1.0 to 0.0 ATR)
            if sig == "BUY" and (-1.0 <= d200 <= 0.0): continue
            # Don't sell if price is right above D1 200 EMA (0.0 to 1.0 ATR)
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
        pnl_dollar = pnl_r * 100.0
        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

        trades.append({
            "entry_time": entry_dt,
            "year": entry_dt.year,
            "is_oos": is_oos,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "is_win": 1 if pnl_r > 0 else 0
        })
        last_exit = exit_idx + 1

    tdf = pd.DataFrame(trades)
    return tdf

print("=" * 115)
print("COMPARING TARGETED REMEDIES ACROSS 12 YEARS (2014-2026)")
print("=" * 115)

def report_sim(tdf, label):
    total = len(tdf)
    w = len(tdf[tdf["is_win"] == 1])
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
    oos_wr = oos_w / len(oos) * 100.0
    oos_gw = oos[oos["pnl_r"] > 0]["pnl_r"].sum()
    oos_gl = abs(oos[oos["pnl_r"] < 0]["pnl_r"].sum())
    oos_pf = oos_gw / oos_gl if oos_gl > 0 else 999.0
    oos_r = oos["pnl_r"].sum()

    print(f"\n{label}")
    print(f"  * 12-Year Performance: {total:,} trades | WR: {wr:.2f}% | PF: {pf:.2f} | Net: +{net_r:.1f} R (+${net_d:,.2f}) | Max DD: -{dd_pct:.2f}%")
    print(f"  * Blind OOS (2022-26): {len(oos):,} trades | WR: {oos_wr:.2f}% | PF: {oos_pf:.2f} | Net: +{oos_r:.1f} R")

# 1. Uncalibrated Baseline
t0 = run_sim(sl_mult=2.5, tp_mult=7.5, max_hold=80, block_07=False, block_d1_200_wall=False)
report_sim(t0, "1. Uncalibrated Baseline (2.5x SL / 7.5x TP / 80-bar Hold / All Hours)")

# 2. Calibrated Target (1.5x SL / 4.5x TP / 32-bar Hold)
t1 = run_sim(sl_mult=1.5, tp_mult=4.5, max_hold=32, block_07=False, block_d1_200_wall=False)
report_sim(t1, "2. Calibrated Intraday Target (1.5x SL / 4.5x TP / 32-bar Hold / 1:3.0 RR)")

# 3. Add Session Guard (Block 07:00 Trap & 12:00 Lunch)
t2 = run_sim(sl_mult=1.5, tp_mult=4.5, max_hold=32, block_07=True, block_d1_200_wall=False)
report_sim(t2, "3. Add Session Guard (Block 07:00 Trap & 12:00 Lull -> Window: 09:00 - 16:30 UTC)")

# 4. Add D1 200 EMA Wall Shield
t3 = run_sim(sl_mult=1.5, tp_mult=4.5, max_hold=32, block_07=True, block_d1_200_wall=True)
report_sim(t3, "4. Master Calibrated System (Session Guard + D1 200 EMA Wall Shield + 1.5x/4.5x 32-bar)")
