"""
INVESTIGATION: BULLISH VS BEARISH PERFORMANCE ON 5-TIER HYBRID SNIPER
======================================================================
Examines all 8 MTF State Transitions (4 Bullish vs 4 Bearish pairs):
1. Full Trend Alignment:       BULL_BULL_BULL vs BEAR_BEAR_BEAR
2. Shallow H1 Pullback Dip:    BULL_BULL_BEAR vs BEAR_BEAR_BULL
3. Deep H4/H1 Correction Dip:  BULL_BEAR_BEAR vs BEAR_BULL_BULL
4. Complex Counter Resumption: BULL_BEAR_BULL vs BEAR_BULL_BEAR

Tests on the full 100,000 M15 dataset (2022 - 2026) using the 5-Tier Hybrid Engine.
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
import warnings
warnings.filterwarnings("ignore")

# Load data and hybrid models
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

# All 8 Possible MTF State Transitions (4 Bullish vs 4 Bearish pairs):
transitions = {
    # 1. Full Trend Alignment
    "BULL_BULL_BULL": ("BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL", "BUY"),
    "BEAR_BEAR_BEAR": ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR", "SELL"),
    
    # 2. Shallow H1 Momentum Dip
    "BULL_BULL_BEAR": ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL", "BUY"),
    "BEAR_BEAR_BULL": ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR", "SELL"),
    
    # 3. Deep Daily Dip / Rally Fade
    "BULL_BEAR_BEAR": ("BULL_BEAR_BEAR_BEAR", "BULL_BEAR_BEAR_BULL", "BUY"),
    "BEAR_BULL_BULL": ("BEAR_BULL_BULL_BULL", "BEAR_BULL_BULL_BEAR", "SELL"),
    
    # 4. H4 Correction Resumption
    "BULL_BEAR_BULL": ("BULL_BEAR_BULL_BEAR", "BULL_BEAR_BULL_BULL", "BUY"),
    "BEAR_BULL_BEAR": ("BEAR_BULL_BEAR_BULL", "BEAR_BULL_BEAR_BEAR", "SELL"),
}

# Simulate each transition independently to measure its raw mathematical expectancy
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

print("=" * 95)
print("AUDITING ALL 8 MTF STATE TRANSITIONS (BULLISH VS BEARISH PAIRS)")
print("=" * 95)

results = []

for s_name, (prev_pat, curr_pat, side) in transitions.items():
    trades = []
    last_exit = -1
    
    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; dow = dows[i]
        if not (7 <= hr <= 17) or hr == 8: continue
        if dow == 0 and hr < 7: continue
        if dow == 4 and hr >= 15: continue
        
        if not (prev_states[i] == prev_pat and states[i] == curr_pat):
            continue
            
        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
        sl_pips = sl_mult * atr_p
        tp_pips = tp_mult * atr_p
        
        sl_p = entry_p - (sl_pips / 10000.0) if side == "BUY" else entry_p + (sl_pips / 10000.0)
        tp_p = entry_p + (tp_pips / 10000.0) if side == "BUY" else entry_p - (tp_pips / 10000.0)
        
        exit_p = None; exit_idx = None
        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if dows[k] == 4 and hours[k] >= 19:
                exit_p = closes[k]; exit_idx = k; break
            if side == "BUY":
                if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
            else:
                if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break
                
        if exit_p is None:
            exit_idx = min(i + max_hold, N - 1); exit_p = closes[exit_idx]
            
        pnl_pips = (exit_p - entry_p) * 10000.0 if side == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        
        trades.append({
            "entry_time": pd.to_datetime(times[i + 1], utc=True),
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "is_win": 1 if pnl_r > 0 else 0
        })
        last_exit = exit_idx + 1

    tdf = pd.DataFrame(trades)
    if len(tdf) > 0:
        w = len(tdf[tdf["is_win"] == 1])
        l = len(tdf[tdf["is_win"] == 0])
        wr = w / len(tdf) * 100.0
        gw = tdf[tdf["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(tdf[tdf["pnl_r"] < 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        net_r = tdf["pnl_r"].sum()
        net_pips = tdf["pnl_pips"].sum()
    else:
        w = l = 0; wr = pf = net_r = net_pips = 0.0

    category = "Full Trend" if "BULL_BULL_BULL" in s_name or "BEAR_BEAR_BEAR" in s_name else (
        "Shallow Dip" if "BULL_BULL_BEAR" in s_name or "BEAR_BEAR_BULL" in s_name else (
            "Deep Dip/Fade" if "BULL_BEAR_BEAR" in s_name or "BEAR_BULL_BULL" in s_name else "Complex Resumption"
        )
    )

    results.append({
        "Category": category,
        "Setup": s_name,
        "Direction": side,
        "Trades": len(tdf),
        "Wins": w,
        "Losses": l,
        "Win Rate": wr,
        "Profit Factor": pf,
        "Net Alpha (R)": net_r,
        "Net Pips": net_pips
    })

res_df = pd.DataFrame(results)

print(f"{'Category':<20} | {'Setup Name':<16} | {'Side':<5} | {'Trades':<7} | {'Win Rate':<9} | {'PF':<6} | {'Net Alpha (R)':<14} | {'Net Pips':<12}")
print("-" * 100)
for idx, r in res_df.iterrows():
    print(f"{r['Category']:<20} | {r['Setup']:<16} | {r['Direction']:<5} | {r['Trades']:<7} | {r['Win Rate']:.1f}%{'':<4} | {r['Profit Factor']:.2f}{'':<2} | {r['Net Alpha (R)']:+8.1f} R{'':<5} | {r['Net Pips']:+9.1f} p")

# Macro Regimes Breakdown
print("\n" + "=" * 95)
print("MACRO REGIME ANALYSIS: WHY DID BEARISH OUTPERFORM BULLISH IN 2022-2026?")
print("=" * 95)
# Check percentage of time GBPUSD was in D1 Bull vs D1 Bear
d1_bull_pct = (df["d1_hyb"] == "BULL").mean() * 100.0
d1_bear_pct = (df["d1_hyb"] == "BEAR").mean() * 100.0
w1_bull_pct = (df["w1_ema20"] > df["w1_ema50"]).mean() * 100.0
w1_bear_pct = (df["w1_ema20"] <= df["w1_ema50"]).mean() * 100.0

print(f"Daily D1 Regime Share:   {d1_bull_pct:.1f}% BULL vs {d1_bear_pct:.1f}% BEAR")
print(f"Weekly W1 Regime Share:  {w1_bull_pct:.1f}% BULL vs {w1_bear_pct:.1f}% BEAR")

# Compare Total Bullish vs Total Bearish Alpha
all_bull = res_df[res_df["Direction"] == "BUY"]
all_bear = res_df[res_df["Direction"] == "SELL"]

print(f"\nAGGREGATE DIRECTIONAL TOTALS:")
print(f"  • ALL BULLISH TRADES (BUY):  {all_bull['Trades'].sum():<4} trades | Net Alpha: {all_bull['Net Alpha (R)'].sum():+8.1f} R | Net Pips: {all_bull['Net Pips'].sum():+9.1f} p")
print(f"  • ALL BEARISH TRADES (SELL): {all_bear['Trades'].sum():<4} trades | Net Alpha: {all_bear['Net Alpha (R)'].sum():+8.1f} R | Net Pips: {all_bear['Net Pips'].sum():+9.1f} p")
