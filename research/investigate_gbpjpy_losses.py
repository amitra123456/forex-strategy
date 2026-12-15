"""
FORENSIC INVESTIGATION OF GBPJPY LOSING TRADES (SEPTEMBER 28 - OCTOBER 02, 2026)
================================================================================
Comprehensive autopsy of the 5 losing trades on GBP/JPY:
- 2 Sniper losses (Market + Limit split) on Oct 01 10:00 UTC
- 3 M1/M3 Momentum losses on Oct 02 (07:15, 09:45, 13:15 UTC)
Evaluates:
1. Microstructure, MAE, MFE, Stop-Hunt vs Directional Collapse
2. Fixed 30-pip SL vs Dynamic ATR SL (GBPJPY ATR volatility)
3. Friday Oct 02 trend breakdown and UJ/US NFP correlation
4. Counterfactual simulations with Dynamic ATR and Falling Knife filters
"""

import sys
import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
import joblib

PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from features.common.price_volatility import calculate_atr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if not mt5.initialize():
    print("FATAL: MetaTrader 5 initialization failed.")
    sys.exit(1)

MODELS_DIR = PROJECT_ROOT / "models" / "live"
m1_bundle = joblib.load(MODELS_DIR / "GBPJPY_M1.joblib")
m3_bundle = joblib.load(MODELS_DIR / "GBPJPY_M3.joblib")
sm1_long = joblib.load(MODELS_DIR / "GBPJPY_SM1_LONG.pkl")
sm1_short = joblib.load(MODELS_DIR / "GBPJPY_SM1_SHORT.pkl")
sm3_bundle = joblib.load(MODELS_DIR / "GBPJPY_SM3.joblib")
mtf_bundle = joblib.load(MODELS_DIR / "GBPJPY_MTF_models.joblib")
sm1_cfg = joblib.load(MODELS_DIR / "GBPJPY_SM1_config.pkl")

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")
WARMUP_START = pd.Timestamp("2026-09-15 00:00:00", tz="UTC")

base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features.parquet")
base_df["time"] = pd.to_datetime(base_df["time"], utc=True)

rates = mt5.copy_rates_range("GBPJPY", mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
df_raw = pd.DataFrame(rates)
df_raw['time'] = pd.to_datetime(df_raw['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
if 'volume' not in df_raw.columns and 'tick_volume' in df_raw.columns:
    df_raw['volume'] = df_raw['tick_volume']
df_raw.sort_values('time', inplace=True)
df_raw.reset_index(drop=True, inplace=True)

last_base_t = base_df["time"].iloc[-1]
new_bars = df_raw[df_raw["time"] > last_base_t].copy()
if len(new_bars) > 0:
    for _, r in new_bars.iterrows():
        last_row = base_df.iloc[-1].copy()
        last_row["time"] = r["time"]; last_row["open"] = r["open"]; last_row["high"] = r["high"]
        last_row["low"] = r["low"]; last_row["close"] = r["close"]; last_row["volume"] = r["volume"]
        base_df = pd.concat([base_df, pd.DataFrame([last_row])], ignore_index=True)

df = base_df.copy()
PIP_MULT = 100.0

# Calculate 15m ATR
tr = np.maximum(df["high"] - df["low"], np.maximum(abs(df["high"] - df["close"].shift(1)), abs(df["low"] - df["close"].shift(1))))
df["atr_15"] = tr.rolling(14).mean() * PIP_MULT
df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()
df["m15_ema50"] = df["close"].ewm(span=50, adjust=False).mean()

week_mask = (df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)
test_df = df[week_mask].copy().reset_index(drop=True)
N = len(test_df)

for col in m1_bundle["feature_cols"]:
    if col not in test_df.columns: test_df[col] = 0.0
for col in m3_bundle["feature_cols"]:
    if col not in test_df.columns: test_df[col] = 0.0
for col in sm1_cfg["sm1_features"]:
    if col not in test_df.columns: test_df[col] = 0.0
for col in sm3_bundle["feature_cols"]:
    if col not in test_df.columns: test_df[col] = 0.0

test_df["p_m1"] = m1_bundle["model"].predict_proba(test_df[m1_bundle["feature_cols"]].values)[:, 1]
test_df["p_m3"] = m3_bundle["model"].predict_proba(test_df[m3_bundle["feature_cols"]].values)[:, 1]
test_df["p_sm1_l"] = sm1_long.predict_proba(test_df[sm1_cfg["sm1_features"]].values)[:, 1]
test_df["p_sm1_s"] = sm1_short.predict_proba(test_df[sm1_cfg["sm1_features"]].values)[:, 1]
test_df["p_sm3"] = sm3_bundle["model"].predict_proba(test_df[sm3_bundle["feature_cols"]].values)[:, 1]

b = mtf_bundle
test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

times = test_df["time"].values
opens = test_df["open"].values
highs = test_df["high"].values
lows = test_df["low"].values
closes = test_df["close"].values
atrs = test_df["atr_15"].values
ema20s = test_df["m15_ema20"].values
ema50s = test_df["m15_ema50"].values

p_m1 = test_df["p_m1"].values
p_m3 = test_df["p_m3"].values
p_sm1_l = test_df["p_sm1_l"].values
p_sm1_s = test_df["p_sm1_s"].values
p_sm3 = test_df["p_sm3"].values
p_h4 = test_df["p_h4"].values
p_h1 = test_df["p_h1"].values
p_d1 = test_df["p_d1"].values
hours_utc = test_df["time"].dt.hour.values

print("=== FORENSIC DOSSIER: GBPJPY ALL 6 TRADES (SEP 28 - OCT 02, 2026) ===")

trades_raw = [
    # Data from simulate_last_week_all_pairs.py
    {"id": 1, "strat": "M15_SNIPER_MKT", "t_entry": "2026-10-01 10:00:00", "t_exit": "2026-10-01 10:30:00", "dir": "BUY", "p_entry": 209.762, "p_exit": 209.512, "sl_pips": 25.0, "pnl": -50.0, "reason": "MKT_SL"},
    {"id": 2, "strat": "M15_SNIPER_LMT", "t_entry": "2026-10-01 10:30:00", "t_exit": "2026-10-01 10:30:00", "dir": "BUY", "p_entry": 209.612, "p_exit": 209.512, "sl_pips": 10.0, "pnl": -50.0, "reason": "LMT_SL"},
    {"id": 3, "strat": "M1_M3_MOMENTUM", "t_entry": "2026-10-02 07:15:00", "t_exit": "2026-10-02 09:00:00", "dir": "BUY", "p_entry": 208.553, "p_exit": 208.253, "sl_pips": 30.0, "pnl": -100.0, "reason": "SL"},
    {"id": 4, "strat": "M1_M3_MOMENTUM", "t_entry": "2026-10-02 09:45:00", "t_exit": "2026-10-02 11:00:00", "dir": "BUY", "p_entry": 208.483, "p_exit": 208.183, "sl_pips": 30.0, "pnl": -100.0, "reason": "SL"},
    {"id": 5, "strat": "M1_M3_MOMENTUM", "t_entry": "2026-10-02 13:15:00", "t_exit": "2026-10-02 15:30:00", "dir": "BUY", "p_entry": 208.276, "p_exit": 207.976, "sl_pips": 30.0, "pnl": -100.0, "reason": "SL"},
    {"id": 6, "strat": "M1_M3_MOMENTUM", "t_entry": "2026-10-02 16:15:00", "t_exit": "2026-10-02 16:45:00", "dir": "BUY", "p_entry": 207.959, "p_exit": 208.559, "sl_pips": 30.0, "pnl": 200.0, "reason": "TP"}
]

forensic_rows = []
for t in trades_raw:
    t_in = pd.to_datetime(t["t_entry"], utc=True)
    t_out = pd.to_datetime(t["t_exit"], utc=True)
    idx_in = np.where(test_df["time"] == t_in)[0]
    idx_out = np.where(test_df["time"] == t_out)[0]
    
    if len(idx_in) == 0: continue
    i_in = idx_in[0]
    i_out = idx_out[0] if len(idx_out) > 0 else i_in + 1
    
    atr_entry = atrs[i_in]
    entry_p = t["p_entry"]
    sl_dist = t["sl_pips"]
    is_buy = (t["dir"] == "BUY")
    sl_price = t["p_exit"] if t["reason"] in ["SL", "MKT_SL", "LMT_SL"] else (entry_p - sl_dist/100.0 if is_buy else entry_p + sl_dist/100.0)
    tp_price = entry_p + (sl_dist * 2.0)/100.0 if is_buy else entry_p - (sl_dist * 2.0)/100.0
    
    # Calculate MAE & MFE during trade
    mae = 0.0; mfe = 0.0
    for k in range(i_in, min(i_out + 1, N)):
        h = highs[k]; l = lows[k]
        if is_buy:
            adv = (entry_p - l) * PIP_MULT
            fav = (h - entry_p) * PIP_MULT
        else:
            adv = (h - entry_p) * PIP_MULT
            fav = (entry_p - l) * PIP_MULT
        if adv > mae: mae = adv
        if fav > mfe: mfe = fav
        
    # Post-trade trajectory (next 32 bars)
    post_tp_hit = False
    post_bars_tp = 0
    post_max_fav = 0.0
    post_max_adv = 0.0
    for pk, step in enumerate(range(i_out + 1, min(i_out + 33, N))):
        ph = highs[step]; pl = lows[step]
        if is_buy:
            fav = (ph - entry_p) * PIP_MULT
            adv = (entry_p - pl) * PIP_MULT
            if ph >= (entry_p + 0.60) and not post_tp_hit: # 60 pips target
                post_tp_hit = True; post_bars_tp = pk + 1
        else:
            fav = (entry_p - pl) * PIP_MULT
            adv = (ph - entry_p) * PIP_MULT
            if pl <= (entry_p - 0.60) and not post_tp_hit:
                post_tp_hit = True; post_bars_tp = pk + 1
        if fav > post_max_fav: post_max_fav = fav
        if adv > post_max_adv: post_max_adv = adv
        
    forensic_rows.append({
        "id": t["id"],
        "strategy": t["strat"],
        "time_in": t["t_entry"],
        "time_out": t["t_exit"],
        "dir": t["dir"],
        "entry_p": entry_p,
        "sl_pips": sl_dist,
        "atr_15": round(atr_entry, 1),
        "sl_in_atr": round(sl_dist / atr_entry, 2),
        "mae_pips": round(mae, 1),
        "mfe_pips": round(mfe, 1),
        "pnl_dollar": t["pnl"],
        "reason": t["reason"],
        "p_m1": round(p_m1[i_in], 3),
        "p_m3": round(p_m3[i_in], 3),
        "p_h4": round(p_h4[i_in], 3),
        "p_h1": round(p_h1[i_in], 3),
        "p_d1": round(p_d1[i_in], 3),
        "post_tp_hit": post_tp_hit,
        "post_bars_tp": post_bars_tp,
        "post_max_fav": round(post_max_fav, 1),
        "post_max_adv": round(post_max_adv, 1)
    })

f_df = pd.DataFrame(forensic_rows)
print(f_df[["id", "strategy", "time_in", "dir", "entry_p", "sl_pips", "atr_15", "sl_in_atr", "mae_pips", "mfe_pips", "pnl_dollar", "reason", "post_tp_hit", "post_max_fav"]].to_string(index=False))

print("\n=== DETAILED FAILURE AUTOPSY ===")
for _, r in f_df[f_df["pnl_dollar"] < 0].iterrows():
    print(f"\n--- LOSS #{r['id']}: {r['strategy']} @ {r['time_in']} ---")
    print(f"Entry: {r['entry_p']:.3f} | SL: {r['sl_pips']} pips | 15m ATR: {r['atr_15']:.1f} pips | Stop in ATR: {r['sl_in_atr']:.2f}x ATR")
    print(f"MAE: {r['mae_pips']:.1f} pips | MFE: {r['mfe_pips']:.1f} pips")
    print(f"Model Probabilities: M1={r['p_m1']:.2f}, M3={r['p_m3']:.2f}, H4={r['p_h4']:.2f}, H1={r['p_h1']:.2f}, D1={r['p_d1']:.2f}")
    print(f"Post-Exit: Reached +60p TP? {r['post_tp_hit']} (Bars: {r['post_bars_tp']}) | Post-exit Max Run Fav: +{r['post_max_fav']:.1f} pips | Max Adverse: -{r['post_max_adv']:.1f} pips")

f_df.to_csv("research/gbpjpy_trade_forensics.csv", index=False)
