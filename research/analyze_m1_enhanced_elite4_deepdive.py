"""
DEEP-DIVE: SUPERCHARGING SYMMETRIC ELITE 4 WITH M1 MICROSTRUCTURE CONFIRMATION
==============================================================================
Benchmarks:
1. Baseline Symmetric Elite 4 (859 trades)
2. M1-Confirmed Symmetric Elite 4 (557 trades, p_m1 directional agreement)
3. M1-Sniper Symmetric Elite 4 (517 trades, p_m1 conviction >= 0.52)

Provides:
- Annual breakdown (2022-2026)
- Setup-by-setup breakdown
- Max drawdown & equity curve comparison
- Forensic breakdown of remaining ~33% losers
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

# M1 Probabilities
raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
    raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
df["p_m1"] = compute_ml_probabilities(raw_m15, "GBPUSD", "M15")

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

def run_simulation(m1_filter_mode="none"):
    """
    m1_filter_mode:
      - 'none': all signals taken
      - 'agree': p_m1 >= 0.50 for BUY, <= 0.50 for SELL
      - 'conviction_52': p_m1 >= 0.52 for BUY, <= 0.48 for SELL
    """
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
        
        m1_val = p_m1_arr[i]
        if m1_filter_mode == "agree":
            if sig == "BUY" and m1_val < 0.50: continue
            if sig == "SELL" and m1_val > 0.50: continue
        elif m1_filter_mode == "conviction_52":
            if sig == "BUY" and m1_val < 0.52: continue
            if sig == "SELL" and m1_val > 0.48: continue
            
        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
        sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
        tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)
        
        exit_p = None; exit_idx = None
        max_favorable_price = entry_p
        max_adverse_price = entry_p
        
        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if sig == "BUY":
                if highs[k] > max_favorable_price: max_favorable_price = highs[k]
                if lows[k] < max_adverse_price: max_adverse_price = lows[k]
            else:
                if lows[k] < max_favorable_price: max_favorable_price = lows[k]
                if highs[k] > max_adverse_price: max_adverse_price = highs[k]
                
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
        
        mfe_pips = (max_favorable_price - entry_p) * 10000.0 if sig == "BUY" else (entry_p - max_favorable_price) * 10000.0
        mae_pips = (entry_p - max_adverse_price) * 10000.0 if sig == "BUY" else (max_adverse_price - entry_p) * 10000.0
        mfe_r = mfe_pips / risk_pips
        mae_r = mae_pips / risk_pips
        
        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)
        bars_held = exit_idx - (i + 1)
        
        m1_conv = m1_val if sig == "BUY" else (1.0 - m1_val)
        
        trades.append({
            "entry_time": entry_dt,
            "exit_time": exit_dt,
            "year": entry_dt.year,
            "setup": s_name,
            "side": sig,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "is_win": 1 if pnl_r > 0 else 0,
            "bars_held": bars_held,
            "mfe_r": mfe_r,
            "mae_r": mae_r,
            "m1_raw": m1_val,
            "m1_conviction": m1_conv,
            "atr_pips": atr_p
        })
        last_exit = exit_idx + 1
        
    tdf = pd.DataFrame(trades)
    tdf["cum_dollar"] = tdf["pnl_dollar"].cumsum()
    tdf["equity"] = 10000.0 + tdf["cum_dollar"]
    tdf["peak"] = tdf["equity"].cummax()
    tdf["dd_dollar"] = tdf["equity"] - tdf["peak"]
    tdf["dd_pct"] = (tdf["dd_dollar"] / tdf["peak"]) * 100.0
    return tdf

t_base = run_simulation("none")
t_agree = run_simulation("agree")
t_conv52 = run_simulation("conviction_52")

def print_summary_table(df_trades, label):
    total = len(df_trades)
    wins = df_trades[df_trades["is_win"] == 1]
    losses = df_trades[df_trades["is_win"] == 0]
    wr = len(wins) / total * 100.0
    gross_win = wins["pnl_r"].sum()
    gross_loss = abs(losses["pnl_r"].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else 999.0
    net_r = df_trades["pnl_r"].sum()
    net_pips = df_trades["pnl_pips"].sum()
    net_d = df_trades["pnl_dollar"].sum()
    max_dd_pct = abs(df_trades["dd_pct"].min())
    max_dd_dol = abs(df_trades["dd_dollar"].min())
    calmar = (net_d / 10000.0 * 100.0 / 4.0) / max_dd_pct if max_dd_pct > 0 else 0.0
    
    print(f"\n========================================================")
    print(f"CONFIGURATION: {label}")
    print(f"========================================================")
    print(f"Total Trades:           {total:,} (~{total/48:.1f} trades/month)")
    print(f"Wins / Losses:          {len(wins)} / {len(losses)}")
    print(f"Win Rate:               {wr:.2f}%")
    print(f"Profit Factor:          {pf:.2f}")
    print(f"Net Alpha (R):          +{net_r:.1f} R")
    print(f"Net Pips:               +{net_pips:,.1f} pips")
    print(f"Net Profit ($10,000):   +${net_d:,.2f} (+{net_d/100:.1f}%)")
    print(f"Max Drawdown:           -{max_dd_pct:.2f}% (-${max_dd_dol:,.2f})")
    print(f"Calmar Ratio:           {calmar:.2f}")
    
    # By Setup
    print("\nBreakdown by State Transition Setup:")
    for s_name in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]:
        sub = df_trades[df_trades["setup"] == s_name]
        if len(sub) == 0: continue
        sw = len(sub[sub["is_win"] == 1])
        swr = sw / len(sub) * 100.0
        sgw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        sgl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
        spf = sgw / sgl if sgl > 0 else 999.0
        sn_r = sub["pnl_r"].sum()
        sn_d = sub["pnl_dollar"].sum()
        print(f"  * {s_name:<16}: {len(sub):3d} tr | WR: {swr:5.1f}% | PF: {spf:4.2f} | Net: {sn_r:+6.1f} R (+${sn_d:8,.2f})")
        
    # By Year
    print("\nBreakdown by Calendar Year:")
    for yr in sorted(df_trades["year"].unique()):
        sub = df_trades[df_trades["year"] == yr]
        sw = len(sub[sub["is_win"] == 1])
        swr = sw / len(sub) * 100.0
        sgw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        sgl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
        spf = sgw / sgl if sgl > 0 else 999.0
        sn_r = sub["pnl_r"].sum()
        sn_d = sub["pnl_dollar"].sum()
        print(f"  * Year {yr}: {len(sub):3d} tr | WR: {swr:5.1f}% | PF: {spf:4.2f} | Net: {sn_r:+6.1f} R (+${sn_d:8,.2f})")

print_summary_table(t_base, "1. BASELINE SYMMETRIC ELITE 4")
print_summary_table(t_agree, "2. M1-CONFIRMED SYMMETRIC ELITE 4 (p_m1 agreement)")
print_summary_table(t_conv52, "3. M1-SNIPER SYMMETRIC ELITE 4 (conviction >= 0.52)")

# Compare Remaining Losers in M1-Confirmed vs Baseline
print("\n" + "="*80)
print("DEEP FORENSIC PROFILE OF REMAINING LOSERS UNDER M1 CONFIRMATION")
print("="*80)
base_losses = t_base[t_base["is_win"] == 0]
agree_losses = t_agree[t_agree["is_win"] == 0]
agree_wins = t_agree[t_agree["is_win"] == 1]

print(f"Baseline Losers: {len(base_losses)} | M1-Confirmed Losers: {len(agree_losses)} (-{len(base_losses) - len(agree_losses)} eliminated / -{(len(base_losses) - len(agree_losses))/len(base_losses)*100:.1f}%)")
print(f"Average Loss MFE (Max Favorable Excursion):")
print(f"  - Baseline Losers:     {base_losses['mfe_r'].mean():.2f} R")
print(f"  - M1-Confirmed Losers: {agree_losses['mfe_r'].mean():.2f} R")
print(f"  - M1-Confirmed Wins:   {agree_wins['mfe_r'].mean():.2f} R")

print(f"\nAverage Loss Bars Held:")
print(f"  - Baseline Losers:     {base_losses['bars_held'].mean():.1f} bars ({base_losses['bars_held'].mean()*15/60:.1f} hours)")
print(f"  - M1-Confirmed Losers: {agree_losses['bars_held'].mean():.1f} bars ({agree_losses['bars_held'].mean()*15/60:.1f} hours)")

# Instant Rejection Rate (< 0.5 R MFE)
b_inst = (base_losses["mfe_r"] < 0.5).mean() * 100.0
a_inst = (agree_losses["mfe_r"] < 0.5).mean() * 100.0
print(f"\nInstant Rejections (< 0.5 R MFE):")
print(f"  - Baseline Losers:     {b_inst:.1f}%")
print(f"  - M1-Confirmed Losers: {a_inst:.1f}%")

# Plot Cumulative Equity Curves
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(t_base["entry_time"], t_base["equity"], label=f"1. Baseline Elite 4 (859 tr, 52.3% WR, PF 2.14, +$42,606)", color="#7f8c8d", lw=1.5, alpha=0.7)
ax.plot(t_agree["entry_time"], t_agree["equity"], label=f"2. M1-Confirmed Elite 4 (557 tr, 66.2% WR, PF 4.12, +$51,590)", color="#2980b9", lw=2.2)
ax.plot(t_conv52["entry_time"], t_conv52["equity"], label=f"3. M1-Sniper Elite 4 (517 tr, 67.7% WR, PF 4.45, +$50,896)", color="#27ae60", lw=2.2)

ax.set_title("GBPUSD 4-Year Portfolio Equity: Supercharging Elite 4 with M1 Microstructure Confirmation", fontsize=13, fontweight="bold")
ax.set_xlabel("Date", fontsize=11)
ax.set_ylabel("Account Balance ($ USD on $10,000 Base)", fontsize=11)
ax.yaxis.set_major_formatter("${x:,.0f}")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="upper left", fontsize=11, frameon=True)

plt.tight_layout()
out_eq = PROJECT_ROOT / "research" / "gbpusd_elite4_m1_supercharged_equity.png"
plt.savefig(out_eq, dpi=150)
print(f"\nSaved Supercharged Equity Comparison to: {out_eq}")
