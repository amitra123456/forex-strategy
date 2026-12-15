"""
EUR/USD 1-Year Comprehensive Performance & Losing Trade Forensics
================================================================
Evaluation Window: October 01, 2025 00:00:00 UTC - October 01, 2026 23:59:59 UTC
Models: Strict Zero-Leakage Production Models (models/live/EURUSD_MTF_models.joblib, models/lgbm_eurusd.joblib)
Strategies Evaluated:
1. M1_M3_MOMENTUM
2. M15_SNIPER_PULLBACK (Market 0.5% + Limit 0.5%)

Performs forensic deep dive into losing trades:
- Exit reasons (SL, Alpha decay, Expiry, Sniper legs)
- Holding duration (instant stop-outs vs slow bleeders)
- MFE/MAE (floating profit foregone before reversal)
- Directional bias (BUY vs SELL)
- Hour of day (UTC) and Day of Week
- ATR and Volatility regimes
- Entry ML confidence & MTF alignment
"""

import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

MODELS_DIR = PROJECT_ROOT / "models" / "live"
CAPITAL_BASE = 10000.0
RISK_PCT = 0.01

START_EVAL = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
END_EVAL = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")
SPLIT_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

print("=" * 85)
print("🔍 RUNNING EUR/USD 1-YEAR COMPREHENSIVE SIMULATION & LOSING TRADE FORENSICS")
print(f"   Window: {START_EVAL} to {END_EVAL}")
print(f"   In-Sample Segment:  {START_EVAL} to {SPLIT_CUTOFF}")
print(f"   Pure OOS Segment:   {OOS_START} to {END_EVAL}")
print("=" * 85)

# 1. Load base features
base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet")
base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
base_df.sort_values("time", inplace=True)
base_df.reset_index(drop=True, inplace=True)

df = base_df.copy()

# 2. Resample HTF Indicators with full historical depth
print("   Resampling HTF indicators (H1, H4, D1)...")
h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
h1["h1_atr14"] = h1_tr.rolling(14).mean()
h1_delta = h1["close"].diff()
h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
h1["h1_macd_hist"] = h1_macd - h1_macd.ewm(span=9, adjust=False).mean()
h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
h4["h4_atr14"] = h4_tr.rolling(14).mean()
h4_delta = h4["close"].diff()
h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
h4["h4_macd_hist"] = h4_macd - h4_macd.ewm(span=9, adjust=False).mean()
h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
d1["d1_atr14"] = d1_tr.rolling(14).mean()
d1_delta = d1["close"].diff()
d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
d1["d1_macd_hist"] = d1_macd - d1_macd.ewm(span=9, adjust=False).mean()
d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

cols_to_drop = [c for c in (h1_cols + h4_cols + d1_cols) if c in df.columns and c != "time"]
df = df.drop(columns=cols_to_drop, errors="ignore")

df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")
h1["h1_time_completed"] = pd.to_datetime(h1["h1_time_completed"], utc=True).astype("datetime64[us, UTC]")
h4["h4_time_completed"] = pd.to_datetime(h4["h4_time_completed"], utc=True).astype("datetime64[us, UTC]")
d1["d1_time_completed"] = pd.to_datetime(d1["d1_time_completed"], utc=True).astype("datetime64[us, UTC]")

merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

h = merged['high'].values; l = merged['low'].values; c = merged['close'].values
tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
merged['atr_15'] = pd.Series(tr, index=merged.index[1:]).rolling(14).mean().bfill()
merged['atr_ratio'] = merged['atr_15'] / merged['atr_15'].rolling(96).mean().bfill()

# 3. Filter 1-Year Window
eval_mask = (merged["time"] >= START_EVAL) & (merged["time"] <= END_EVAL)
test_df = merged[eval_mask].copy().reset_index(drop=True)
N = len(test_df)
print(f"   Evaluation slice extracted: {N} M15 bars ({test_df['time'].iloc[0]} to {test_df['time'].iloc[-1]})")

# 4. Compute ML Probabilities
print("   Computing M1 & M3 probabilities...")
raw_m15 = test_df[["time", "open", "high", "low", "close", "volume"]].copy()
test_df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")
test_df["p_m3_long"] = compute_model3_probabilities(raw_m15, "EURUSD", direction=1, timeframe="M15")
test_df["p_m3_short"] = compute_model3_probabilities(raw_m15, "EURUSD", direction=-1, timeframe="M15")

# 5. Predict MTF Trend Classifiers
print("   Predicting MTF trend states (D1, H4, H1, M15)...")
mtf_bundle = joblib.load(MODELS_DIR / "EURUSD_MTF_models.joblib")
b = mtf_bundle
for col in b["d1_features"] + b["h4_features"] + b["h1_features"] + b["m15_features"]:
    if col not in test_df.columns: test_df[col] = 0.0

test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
test_df["prev_state"] = test_df["state_4way"].shift(1)

# Arrays for fast looping
times = test_df["time"].values
opens = test_df["open"].values
highs = test_df["high"].values
lows = test_df["low"].values
closes = test_df["close"].values
atrs = (test_df["atr_15"].values * 10000.0)
atr_ratios = test_df["atr_ratio"].values

p_m1 = test_df["p_m1"].values
p_m3_l = test_df["p_m3_long"].values
p_m3_s = test_df["p_m3_short"].values
p_h1 = test_df["p_h1"].values
p_h4 = test_df["p_h4"].values
p_d1 = test_df["p_d1"].values

prev_states = test_df["prev_state"].values
states = test_df["state_4way"].values
hours_utc = test_df["time"].dt.hour.values
days_of_week = test_df["time"].dt.day_name().values

trades = []

# =============================================================================
# Strategy 1: M1_M3_MOMENTUM
# =============================================================================
print("   Simulating M1_M3_MOMENTUM engine with MFE/MAE forensics...")
last_exit_m1m3 = -1
sl_mult_m1 = 1.5; tp_mult_m1 = 2.5; max_hold_m1 = 16

for i in range(N - 1):
    if i <= last_exit_m1m3: continue
    h_utc = hours_utc[i]
    if not (8 <= h_utc <= 16): continue

    sig = None
    if p_m1[i] >= 0.55 and p_m3_l[i] >= 0.40 and p_h1[i] >= 0.52:
        sig = "BUY"
    elif p_m1[i] <= 0.45 and p_m3_s[i] >= 0.40 and p_h1[i] <= 0.48:
        sig = "SELL"

    if sig is None: continue

    entry_idx = i + 1
    entry_p = opens[entry_idx]
    atr_pips = atrs[i] if atrs[i] > 0 else 12.0
    sl_pips = max(4.0, sl_mult_m1 * atr_pips)
    tp_pips = max(6.0, tp_mult_m1 * atr_pips)

    sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
    tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)

    exit_p = None; exit_reason = None; exit_idx = None
    
    # Track MFE and MAE
    peak_fav_pips = 0.0
    peak_adv_pips = 0.0
    bar_of_max_adv = entry_idx

    for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
        h_k = highs[k]; l_k = lows[k]; c_k = closes[k]
        
        # In-trade excursions
        if sig == "BUY":
            fav = (h_k - entry_p) * 10000.0
            adv = (entry_p - l_k) * 10000.0
        else:
            fav = (entry_p - l_k) * 10000.0
            adv = (h_k - entry_p) * 10000.0
            
        if fav > peak_fav_pips: peak_fav_pips = fav
        if adv > peak_adv_pips:
            peak_adv_pips = adv
            bar_of_max_adv = k

        # Check exits
        if sig == "BUY":
            if l_k <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
            elif h_k >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            float_r = (c_k - entry_p) / (sl_pips / 10000.0)
            if float_r >= 0.8 and p_m1[k] < 0.50:
                exit_p = c_k; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
        else:
            if h_k >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
            elif l_k <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            float_r = (entry_p - c_k) / (sl_pips / 10000.0)
            if float_r >= 0.8 and p_m1[k] > 0.50:
                exit_p = c_k; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

    if exit_p is None:
        exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
        exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

    pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
    pnl_r = pnl_pips / sl_pips
    pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

    bars_held = exit_idx - entry_idx + 1
    bars_to_max_adv = bar_of_max_adv - entry_idx + 1

    trades.append({
        "pair": "EURUSD",
        "strategy": "M1_M3_MOMENTUM",
        "entry_time": pd.to_datetime(times[entry_idx]),
        "exit_time": pd.to_datetime(times[exit_idx]),
        "direction": sig,
        "entry_price": entry_p,
        "exit_price": exit_p,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "pnl_pips": pnl_pips,
        "pnl_dollar": pnl_dollar,
        "pnl_r": pnl_r,
        "exit_reason": exit_reason,
        "bars_held": bars_held,
        "mfe_pips": peak_fav_pips,
        "mfe_r": peak_fav_pips / sl_pips,
        "mae_pips": peak_adv_pips,
        "mae_r": peak_adv_pips / sl_pips,
        "bars_to_max_adv": bars_to_max_adv,
        "entry_hour": hours_utc[i],
        "entry_dow": days_of_week[i],
        "entry_atr": atr_pips,
        "entry_atr_ratio": atr_ratios[i],
        "p_m1": p_m1[i],
        "p_m3": p_m3_l[i] if sig == "BUY" else p_m3_s[i],
        "p_h1": p_h1[i],
        "p_h4": p_h4[i],
        "p_d1": p_d1[i],
        "d1_trend": test_df["d1_dir"].iloc[i],
        "h4_trend": test_df["h4_dir"].iloc[i],
        "h1_trend": test_df["h1_dir"].iloc[i],
        "state_4way": states[i],
        "is_oos": pd.to_datetime(times[entry_idx], utc=True) >= OOS_START
    })
    last_exit_m1m3 = exit_idx + 1

# =============================================================================
# Strategy 2: M15_SNIPER_PULLBACK (Split Entry)
# =============================================================================
print("   Simulating M15_SNIPER_PULLBACK engine with MFE/MAE forensics...")
last_exit_sn = -1
sl_pips_mkt = 25.0; tp_pips_mkt = 75.0
sl_pips_lmt = 22.0; tp_pips_lmt = 78.0
lmt_offset = 3.0; max_hold_sn = 80

for i in range(1, N - 1):
    if i <= last_exit_sn: continue
    h_utc = hours_utc[i]
    if not (6 <= h_utc <= 18): continue

    c1_l = (prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL")
    c2_l = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")
    c1_s = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR")
    c2_s = (prev_states[i] == "BEAR_BEAR_BULL_BULL" and states[i] == "BEAR_BEAR_BULL_BEAR")

    sig = None
    if c1_l or c2_l:
        if p_m1[i] >= 0.50 and p_m3_l[i] >= 0.40: sig = "BUY"
    elif c1_s or c2_s:
        if p_m1[i] <= 0.50 and p_m3_s[i] >= 0.40: sig = "SELL"

    if sig is None: continue

    entry_idx = i + 1
    p0 = opens[entry_idx]
    is_buy = (sig == "BUY")

    sl_p_mkt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
    tp_p_mkt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

    exit_p1 = None; exit_r1 = None; exit_idx1 = None
    peak_fav_mkt = 0.0; peak_adv_mkt = 0.0; bar_adv_mkt = entry_idx

    for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
        h_k = highs[k]; l_k = lows[k]
        fav = (h_k - p0) * 10000.0 if is_buy else (p0 - l_k) * 10000.0
        adv = (p0 - l_k) * 10000.0 if is_buy else (h_k - p0) * 10000.0
        if fav > peak_fav_mkt: peak_fav_mkt = fav
        if adv > peak_adv_mkt:
            peak_adv_mkt = adv
            bar_adv_mkt = k

        if is_buy:
            if l_k <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
            elif h_k >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
        else:
            if h_k >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
            elif l_k <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

    if exit_p1 is None:
        exit_idx1 = min(entry_idx + max_hold_sn - 1, N - 1)
        exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

    pnl_p1 = (exit_p1 - p0) * 10000.0 if is_buy else (p0 - exit_p1) * 10000.0
    pnl_r1 = pnl_p1 / sl_pips_mkt
    pnl_d1 = pnl_r1 * (CAPITAL_BASE * 0.005)

    trades.append({
        "pair": "EURUSD",
        "strategy": "M15_SNIPER_PULLBACK",
        "entry_time": pd.to_datetime(times[entry_idx]),
        "exit_time": pd.to_datetime(times[exit_idx1]),
        "direction": sig,
        "entry_price": p0,
        "exit_price": exit_p1,
        "sl_pips": sl_pips_mkt,
        "tp_pips": tp_pips_mkt,
        "pnl_pips": pnl_p1,
        "pnl_dollar": pnl_d1,
        "pnl_r": pnl_r1,
        "exit_reason": f"MKT_{exit_r1}",
        "bars_held": exit_idx1 - entry_idx + 1,
        "mfe_pips": peak_fav_mkt,
        "mfe_r": peak_fav_mkt / sl_pips_mkt,
        "mae_pips": peak_adv_mkt,
        "mae_r": peak_adv_mkt / sl_pips_mkt,
        "bars_to_max_adv": bar_adv_mkt - entry_idx + 1,
        "entry_hour": hours_utc[i],
        "entry_dow": days_of_week[i],
        "entry_atr": atrs[i],
        "entry_atr_ratio": atr_ratios[i],
        "p_m1": p_m1[i],
        "p_m3": p_m3_l[i] if is_buy else p_m3_s[i],
        "p_h1": p_h1[i],
        "p_h4": p_h4[i],
        "p_d1": p_d1[i],
        "d1_trend": test_df["d1_dir"].iloc[i],
        "h4_trend": test_df["h4_dir"].iloc[i],
        "h1_trend": test_df["h1_dir"].iloc[i],
        "state_4way": states[i],
        "is_oos": pd.to_datetime(times[entry_idx], utc=True) >= OOS_START
    })

    # Limit leg
    lmt_p = p0 - (lmt_offset / 10000.0) if is_buy else p0 + (lmt_offset / 10000.0)
    sl_p_lmt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
    tp_p_lmt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

    filled = False; fill_idx = None
    for k in range(entry_idx, min(entry_idx + 16, N)):
        if is_buy and lows[k] <= lmt_p:
            filled = True; fill_idx = k; break
        elif (not is_buy) and highs[k] >= lmt_p:
            filled = True; fill_idx = k; break

    if filled:
        exit_p2 = None; exit_r2 = None; exit_idx2 = None
        peak_fav_lmt = 0.0; peak_adv_lmt = 0.0; bar_adv_lmt = fill_idx

        for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
            h_k = highs[k]; l_k = lows[k]
            fav = (h_k - lmt_p) * 10000.0 if is_buy else (lmt_p - l_k) * 10000.0
            adv = (lmt_p - l_k) * 10000.0 if is_buy else (h_k - lmt_p) * 10000.0
            if fav > peak_fav_lmt: peak_fav_lmt = fav
            if adv > peak_adv_lmt:
                peak_adv_lmt = adv
                bar_adv_lmt = k

            if is_buy:
                if l_k <= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                elif h_k >= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break
            else:
                if h_k >= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                elif l_k <= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break

        if exit_p2 is None:
            exit_idx2 = min(fill_idx + max_hold_sn - 1, N - 1)
            exit_p2 = closes[exit_idx2]; exit_r2 = "EXPIRY"

        pnl_p2 = (exit_p2 - lmt_p) * 10000.0 if is_buy else (lmt_p - exit_p2) * 10000.0
        pnl_r2 = pnl_p2 / sl_pips_lmt
        pnl_d2 = pnl_r2 * (CAPITAL_BASE * 0.005)

        trades.append({
            "pair": "EURUSD",
            "strategy": "M15_SNIPER_PULLBACK",
            "entry_time": pd.to_datetime(times[fill_idx]),
            "exit_time": pd.to_datetime(times[exit_idx2]),
            "direction": sig,
            "entry_price": lmt_p,
            "exit_price": exit_p2,
            "sl_pips": sl_pips_lmt,
            "tp_pips": tp_pips_lmt,
            "pnl_pips": pnl_p2,
            "pnl_dollar": pnl_d2,
            "pnl_r": pnl_r2,
            "exit_reason": f"LMT_{exit_r2}",
            "bars_held": exit_idx2 - fill_idx + 1,
            "mfe_pips": peak_fav_lmt,
            "mfe_r": peak_fav_lmt / sl_pips_lmt,
            "mae_pips": peak_adv_lmt,
            "mae_r": peak_adv_lmt / sl_pips_lmt,
            "bars_to_max_adv": bar_adv_lmt - fill_idx + 1,
            "entry_hour": hours_utc[i],
            "entry_dow": days_of_week[i],
            "entry_atr": atrs[i],
            "entry_atr_ratio": atr_ratios[i],
            "p_m1": p_m1[i],
            "p_m3": p_m3_l[i] if is_buy else p_m3_s[i],
            "p_h1": p_h1[i],
            "p_h4": p_h4[i],
            "p_d1": p_d1[i],
            "d1_trend": test_df["d1_dir"].iloc[i],
            "h4_trend": test_df["h4_dir"].iloc[i],
            "h1_trend": test_df["h1_dir"].iloc[i],
            "state_4way": states[i],
            "is_oos": pd.to_datetime(times[fill_idx], utc=True) >= OOS_START
        })
        last_exit_sn = max(exit_idx1, exit_idx2) + 1
    else:
        last_exit_sn = exit_idx1 + 1

# Convert to DataFrame
trades_df = pd.DataFrame(trades)
trades_df.sort_values("exit_time", inplace=True)
trades_df.reset_index(drop=True, inplace=True)

# Save trades CSV
csv_path = PROJECT_ROOT / "research" / "eurusd_1year_forensic_trades.csv"
trades_df.to_csv(csv_path, index=False)
print(f"✅ Successfully completed simulation. Total trades: {len(trades_df)}. Saved to {csv_path}")
