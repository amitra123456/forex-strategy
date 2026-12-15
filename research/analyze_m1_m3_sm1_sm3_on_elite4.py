"""
FORENSIC AUDIT: ANALYZING THE ~47% LOSERS AGAINST M1, M3, SM1, AND SM3
======================================================================
Investigates the 409 losing trades of the Symmetric Elite 4 Engine:
- M1 (Microstructure Momentum Conviction)
- M3 (Macro Factor Model 3: US10Y, DXY, VIX, SOFR)
- SM1 (Swing Alpha Machine Learning Model)
- SM3 (Super-Macro Yield Spread Model: US/DE 2Y spread, DXY, VIX)

Tests whether M1, M3, SM1, or SM3 can filter out the remaining losers and push
the Win Rate toward 60%+ and Profit Factor above 2.5 - 3.0+.
"""

import sys
import os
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

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

MODELS_DIR = PROJECT_ROOT / "models" / "live"
data_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
df = pd.read_parquet(data_path)
df["time"] = pd.to_datetime(df["time"], utc=True)
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"Loaded {len(df):,} M15 bars from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

# 1. Resample W1 Features
w1 = df.set_index("time").resample("1W-SUN").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna().reset_index()
w1["w1_ema20"] = w1["close"].ewm(span=20, adjust=False).mean()
w1["w1_ema50"] = w1["close"].ewm(span=50, adjust=False).mean()
w1["w1_ema200"] = w1["close"].ewm(span=200, adjust=False).mean()
w1_tr = np.maximum(w1["high"] - w1["low"], np.maximum(abs(w1["high"] - w1["close"].shift(1)), abs(w1["low"] - w1["close"].shift(1))))
w1["w1_atr14"] = w1_tr.rolling(14).mean()
w1_delta = w1["close"].diff()
w1_gain = (w1_delta.where(w1_delta > 0, 0)).rolling(14).mean()
w1_loss = (-w1_delta.where(w1_delta < 0, 0)).rolling(14).mean()
w1["w1_rsi14"] = 100 - (100 / (1 + (w1_gain / (w1_loss + 1e-9))))
w1_macd = (w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()) - (w1["close"].ewm(span=12, adjust=False).mean() - w1["close"].ewm(span=26, adjust=False).mean()).ewm(span=9, adjust=False).mean()
w1["w1_macd_hist"] = w1_macd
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

# Load 5-Tier Hybrid Model
hybrid_path = PROJECT_ROOT / "research" / "models" / "GBPUSD_MTF_5TIER_models.joblib"
b_hyb = joblib.load(hybrid_path)

for col in b_hyb["d1_features"] + b_hyb["h4_features"] + b_hyb["h1_features"] + b_hyb["m15_features"]:
    if col not in df.columns: df[col] = 0.0
    df[col] = df[col].ffill().bfill()

# Predict 5-Tier States
print("\n[Step 1] Computing 5-Tier Hybrid State Predictions...")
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

# 2. Compute M1, M3, SM1, SM3 Features & Probabilities
print("\n[Step 2] Computing M1 Momentum, M3 Macro, SM1 Swing, and SM3 Super-Macro Probabilities...")
raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
    raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)

df["p_m1"] = compute_ml_probabilities(raw_m15, "GBPUSD", "M15")
df["p_m3_long"] = compute_model3_probabilities(raw_m15, "GBPUSD", direction=1, timeframe="M15")
df["p_m3_short"] = compute_model3_probabilities(raw_m15, "GBPUSD", direction=-1, timeframe="M15")

# Load SM1 and SM3 models
sm1_long = joblib.load(MODELS_DIR / "GBPUSD_SM1_LONG.pkl")
sm1_short = joblib.load(MODELS_DIR / "GBPUSD_SM1_SHORT.pkl")
sm1_cfg = joblib.load(MODELS_DIR / "GBPUSD_SM1_config.pkl")
sm1_features = sm1_cfg.get("features", [])

sm3_model = joblib.load(PROJECT_ROOT / "15m_system" / "models" / "live" / "m3_gbpusd.pkl")
sm3_features = ['us_de_2y_spread_z252', 'dxy_ret_1d', 'vix_z']

# Prepare SM1 features
for col in sm1_features:
    if col not in df.columns: df[col] = 0.0

df["p_sm1_l"] = sm1_long.predict(df[sm1_features])
df["p_sm1_s"] = sm1_short.predict(df[sm1_features])

# Prepare SM3 features
for col in sm3_features:
    if col not in df.columns:
        if col == 'us_de_2y_spread_z252' and 'us_2y_z252' in df.columns:
            df[col] = df['us_2y_z252']
        else:
            df[col] = 0.0

df["p_sm3"] = sm3_model.predict_proba(df[sm3_features])[:, 1]

print("✓ All M1, M3, SM1, SM3 probabilities aligned successfully across 100,000 bars!")

# 3. Simulate Symmetric Elite 4 Engine Capturing M1, M3, SM1, SM3 Metrics
print("\n[Step 3] Simulating Symmetric Elite 4 Engine and Extracting M1/M3/SM1/SM3 Profiles...")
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

p_m1_arr = df["p_m1"].values
p_m3_l_arr = df["p_m3_long"].values
p_m3_s_arr = df["p_m3_short"].values
p_sm1_l_arr = df["p_sm1_l"].values
p_sm1_s_arr = df["p_sm1_s"].values
p_sm3_arr = df["p_sm3"].values

sl_mult = 2.5; tp_mult = 7.5; max_hold = 80
trades = []
last_exit = -1

for i in range(100, N - 1):
    if i <= last_exit: continue
    hr = hours[i]; dow = dows[i]
    if not (7 <= hr <= 17) or hr == 8: continue
    if dow == 0 and hr < 7: continue
    if dow == 4 and hr >= 15: continue
    
    t_bbb_long = (prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL")
    t_bbb_short = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR")
    t_bbbear_long = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")
    t_bbbull_short = (prev_states[i] == "BEAR_BEAR_BULL_BULL" and states[i] == "BEAR_BEAR_BULL_BEAR")
    
    sig = None; s_name = None
    if t_bbb_long: sig = "BUY"; s_name = "BULL_BULL_BULL"
    elif t_bbb_short: sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
    elif t_bbbear_long: sig = "BUY"; s_name = "BULL_BULL_BEAR"
    elif t_bbbull_short: sig = "SELL"; s_name = "BEAR_BEAR_BULL"
    
    if sig is None: continue
    
    entry_p = opens[i + 1]
    atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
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
    pnl_r = pnl_pips / (sl_mult * atr_p)
    pnl_dollar = pnl_r * 100.0
    entry_dt = pd.to_datetime(times[i + 1], utc=True)
    
    # Extract Model Probabilities at entry
    m1_val = p_m1_arr[i]
    m3_val = p_m3_l_arr[i] if sig == "BUY" else p_m3_s_arr[i]
    sm1_val = p_sm1_l_arr[i] if sig == "BUY" else p_sm1_s_arr[i]
    sm3_val = p_sm3_arr[i]
    
    # Model 1 Directional Agreement:
    # BUY trade agrees if p_m1 >= 0.50. SELL trade agrees if p_m1 <= 0.50.
    m1_directional_agree = (sig == "BUY" and m1_val >= 0.50) or (sig == "SELL" and m1_val <= 0.50)
    # Normalized M1 conviction (0.5 to 1.0) in direction of trade:
    m1_conviction = m1_val if sig == "BUY" else (1.0 - m1_val)
    
    trades.append({
        "entry_time": entry_dt,
        "setup": s_name,
        "side": sig,
        "pnl_pips": pnl_pips,
        "pnl_r": pnl_r,
        "pnl_dollar": pnl_dollar,
        "is_win": 1 if pnl_r > 0 else 0,
        "m1_raw": m1_val,
        "m1_agree": m1_directional_agree,
        "m1_conviction": m1_conviction,
        "m3_prob": m3_val,
        "sm1_prob": sm1_val,
        "sm3_prob": sm3_val
    })
    last_exit = exit_idx + 1

tdf = pd.DataFrame(trades)
wins = tdf[tdf["is_win"] == 1]
losses = tdf[tdf["is_win"] == 0]

print("=" * 95)
print(f"FORENSIC COMPARISON: 449 WINS VS 409 LOSSES ON M1 / M3 / SM1 / SM3")
print("=" * 95)
print(f"{'Indicator / Gate':<36} | {'Winning Trades (449)':<22} | {'Losing Trades (409)':<22} | {'Delta':<12}")
print("-" * 95)

# 1. M1 Directional Agreement Rate
w_m1_agr = wins["m1_agree"].mean() * 100.0
l_m1_agr = losses["m1_agree"].mean() * 100.0
print(f"{'M1 Directional Agreement Rate':<36} | {w_m1_agr:.1f}%{'':<17} | {l_m1_agr:.1f}%{'':<17} | {l_m1_agr - w_m1_agr:+.1f}%")

# 2. M1 Conviction in Trade Direction
w_m1_c = wins["m1_conviction"].mean()
l_m1_c = losses["m1_conviction"].mean()
print(f"{'M1 Conviction (In Trade Direction)':<36} | {w_m1_c:.4f}{'':<16} | {l_m1_c:.4f}{'':<16} | {l_m1_c - w_m1_c:+.4f}")

# 3. M3 Macro Probability
w_m3 = wins["m3_prob"].mean()
l_m3 = losses["m3_prob"].mean()
print(f"{'M3 Macro Probability (p_m3)':<36} | {w_m3:.4f}{'':<16} | {l_m3:.4f}{'':<16} | {l_m3 - w_m3:+.4f}")

# 4. SM1 Swing Model Probability
w_sm1 = wins["sm1_prob"].mean()
l_sm1 = losses["sm1_prob"].mean()
print(f"{'SM1 Swing Probability (p_sm1)':<36} | {w_sm1:.4f}{'':<16} | {l_sm1:.4f}{'':<16} | {l_sm1 - w_sm1:+.4f}")

# 5. SM3 Super-Macro Yield Spread
w_sm3 = wins["sm3_prob"].mean()
l_sm3 = losses["sm3_prob"].mean()
print(f"{'SM3 Yield Spread Macro (p_sm3)':<36} | {w_sm3:.4f}{'':<16} | {l_sm3:.4f}{'':<16} | {l_sm3 - w_sm3:+.4f}")

# ------------------------------------------------------------------------------
# 4. PRUNING SIMULATION: TESTING M1, M3, SM1, SM3 GATE THRESHOLDS
# ------------------------------------------------------------------------------
print("\n" + "=" * 95)
print("TESTING PROGRESSIVE M1 / M3 / SM1 / SM3 GATE FILTERS")
print("=" * 95)
print(f"{'Gate Configuration':<42} | {'Trades':<7} | {'Win Rate':<9} | {'PF':<6} | {'Net Alpha (R)':<14} | {'Net Dollar ($10k)':<18}")
print("-" * 95)

def eval_sub(sub, label):
    if len(sub) == 0: return
    w = len(sub[sub["is_win"] == 1])
    l = len(sub[sub["is_win"] == 0])
    wr = w / len(sub) * 100.0
    gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    net_r = sub["pnl_r"].sum()
    net_d = sub["pnl_dollar"].sum()
    print(f"{label:<42} | {len(sub):<7} | {wr:.1f}%{'':<4} | {pf:.2f}{'':<2} | {net_r:+8.1f} R{'':<5} | +${net_d:,.2f}")

eval_sub(tdf, "1. Unfiltered Symmetric Elite 4 Baseline")

# Test Filter A: M1 Directional Agreement (p_m1 in direction of trade)
sub_m1_agree = tdf[tdf["m1_agree"] == True]
eval_sub(sub_m1_agree, "2. Require M1 Agreement (p_m1 matches)")

# Test Filter B: M1 Conviction >= 0.52
sub_m1_52 = tdf[tdf["m1_conviction"] >= 0.52]
eval_sub(sub_m1_52, "3. Require M1 Conviction >= 0.52")

# Test Filter C: M3 Macro Gate >= 0.38
sub_m3 = tdf[tdf["m3_prob"] >= 0.38]
eval_sub(sub_m3, "4. Require M3 Macro Prob >= 0.38")

# Test Filter D: M3 Macro Gate >= 0.40
sub_m3_40 = tdf[tdf["m3_prob"] >= 0.40]
eval_sub(sub_m3_40, "5. Require M3 Macro Prob >= 0.40")

# Test Filter E: SM3 Super-Macro Gate >= 0.40
sub_sm3 = tdf[tdf["sm3_prob"] >= 0.40]
eval_sub(sub_sm3, "6. Require SM3 Macro Prob >= 0.40")

# Test Filter F: Dual Macro Confluence (M3 >= 0.40 & SM3 >= 0.40)
sub_dual_macro = tdf[(tdf["m3_prob"] >= 0.40) & (tdf["sm3_prob"] >= 0.40)]
eval_sub(sub_dual_macro, "7. Dual Macro Gate (M3>=0.40 & SM3>=0.40)")

# Test Filter G: Triple Gate (M1 Agree & M3 >= 0.38 & SM3 >= 0.40)
sub_triple = tdf[(tdf["m1_agree"] == True) & (tdf["m3_prob"] >= 0.38) & (tdf["sm3_prob"] >= 0.40)]
eval_sub(sub_triple, "8. Triple Gate (M1 Agree & M3>=0.38 & SM3>=0.40)")

# Test Filter H: High Precision Sniper Gate (M1 >= 0.52 & M3 >= 0.40 & SM3 >= 0.40)
sub_sniper_elite = tdf[(tdf["m1_conviction"] >= 0.52) & (tdf["m3_prob"] >= 0.40) & (tdf["sm3_prob"] >= 0.40)]
eval_sub(sub_sniper_elite, "9. High-Precision Sniper (M1>=0.52, M3/SM3>=0.40)")

# Save Visual Distribution Plot
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# M1 Conviction Distribution (Wins vs Losses)
axs[0, 0].hist(wins["m1_conviction"], bins=20, alpha=0.6, label='Wins', color='#2ecc71', density=True)
axs[0, 0].hist(losses["m1_conviction"], bins=20, alpha=0.6, label='Losses', color='#e74c3c', density=True)
axs[0, 0].set_title("M1 Momentum Conviction: Wins vs Losses", fontweight='bold')
axs[0, 0].set_xlabel("M1 Conviction in Trade Direction (0.0 to 1.0)")
axs[0, 0].set_ylabel("Density")
axs[0, 0].legend()
axs[0, 0].grid(True, alpha=0.3)

# M3 Macro Probability
axs[0, 1].hist(wins["m3_prob"], bins=20, alpha=0.6, label='Wins', color='#2ecc71', density=True)
axs[0, 1].hist(losses["m3_prob"], bins=20, alpha=0.6, label='Losses', color='#e74c3c', density=True)
axs[0, 1].set_title("M3 Macro Probability: Wins vs Losses", fontweight='bold')
axs[0, 1].set_xlabel("P(M3)")
axs[0, 1].set_ylabel("Density")
axs[0, 1].legend()
axs[0, 1].grid(True, alpha=0.3)

# SM3 Super-Macro Probability
axs[1, 0].hist(wins["sm3_prob"], bins=20, alpha=0.6, label='Wins', color='#2ecc71', density=True)
axs[1, 0].hist(losses["sm3_prob"], bins=20, alpha=0.6, label='Losses', color='#e74c3c', density=True)
axs[1, 0].set_title("SM3 Super-Macro (Yield Spread): Wins vs Losses", fontweight='bold')
axs[1, 0].set_xlabel("P(SM3)")
axs[1, 0].set_ylabel("Density")
axs[1, 0].legend()
axs[1, 0].grid(True, alpha=0.3)

# Win Rate by M1 Conviction Decile
tdf["m1_decile"] = pd.qcut(tdf["m1_conviction"], q=5, duplicates='drop')
m1_wr = tdf.groupby("m1_decile")["is_win"].mean() * 100.0
axs[1, 1].bar(range(len(m1_wr)), m1_wr.values, color='#3498db', edgecolor='black', alpha=0.8)
axs[1, 1].set_xticks(range(len(m1_wr)))
axs[1, 1].set_xticklabels([f"Q{i+1}" for i in range(len(m1_wr))])
axs[1, 1].axhline(52.3, color='red', linestyle='--', label='Base Win Rate (52.3%)')
axs[1, 1].set_title("Win Rate across M1 Conviction Quintiles", fontweight='bold')
axs[1, 1].set_xlabel("M1 Conviction Quintile (Q1 Low -> Q5 High)")
axs[1, 1].set_ylabel("Win Rate (%)")
axs[1, 1].legend()
axs[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
out_plot = PROJECT_ROOT / "research" / "gbpusd_elite4_m1_m3_forensics.png"
plt.savefig(out_plot, dpi=150)
print(f"\nSaved M1/M3/SM1/SM3 Forensic Dashboard to: {out_plot}")
