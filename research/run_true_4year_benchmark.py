"""
TRUE HEAD-TO-HEAD BENCHMARK: 4-YEAR PORTFOLIO SIMULATION (2022 - 2026)
======================================================================
Head-to-head comparison on the exact same 100,000 M15 bars:
- Engine 1 (Production Baseline): models/live/GBPUSD_MTF_models.joblib
  All LightGBM classifiers (D1, H4, H1, M15)
- Engine 2 (New 5-Tier Hybrid): research/models/GBPUSD_MTF_5TIER_models.joblib
  XGBoost D1 (with Weekly W1 macro features) + CatBoost H4/H1/M15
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

CAPITAL_BASE = 10000.0
RISK_PCT = 0.01

def main():
    print("=" * 95)
    print("4-YEAR HEAD-TO-HEAD PORTFOLIO SIMULATION: 5-TIER HYBRID VS 4-TIER LIGHTGBM BASELINE")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Dataset: {len(df):,} M15 bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")

    # Load Baseline Bundle
    baseline_path = PROJECT_ROOT / "models" / "live" / "GBPUSD_MTF_models.joblib"
    b_live = joblib.load(baseline_path)
    print(f"Loaded Baseline Bundle from: {baseline_path.name}")

    # Load 5-Tier Hybrid Bundle
    hybrid_path = PROJECT_ROOT / "research" / "models" / "GBPUSD_MTF_5TIER_models.joblib"
    b_hyb = joblib.load(hybrid_path)
    print(f"Loaded 5-Tier Hybrid Bundle from: {hybrid_path.name}")

    # Add Zero-Leakage W1 (Weekly) Features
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

    # Clean missing values
    all_needed = list(set(b_live["d1_features"] + b_live["h4_features"] + b_live["h1_features"] + b_live["m15_features"] +
                          b_hyb["d1_features"] + b_hyb["h4_features"] + b_hyb["h1_features"] + b_hyb["m15_features"]))
    for col in all_needed:
        if col not in df.columns: df[col] = 0.0
        df[col] = df[col].ffill().bfill()

    print("\nRunning Inference for Baseline (LightGBM) & 5-Tier Hybrid (XGBoost/CatBoost)...")
    # Baseline predictions
    df["p_d1_base"] = b_live["clf_d1"].predict_proba(df[b_live["d1_features"]].values)[:, 1]
    df["p_h4_base"] = b_live["clf_h4"].predict_proba(df[b_live["h4_features"]].values)[:, 1]
    df["p_h1_base"] = b_live["clf_h1"].predict_proba(df[b_live["h1_features"]].values)[:, 1]
    df["p_m15_base"] = b_live["clf_m15"].predict_proba(df[b_live["m15_features"]].values)[:, 1]

    # Hybrid predictions
    df["p_d1_hyb"] = b_hyb["clf_d1"].predict_proba(df[b_hyb["d1_features"]].values)[:, 1]
    df["p_h4_hyb"] = b_hyb["clf_h4"].predict_proba(df[b_hyb["h4_features"]].values)[:, 1]
    df["p_h1_hyb"] = b_hyb["clf_h1"].predict_proba(df[b_hyb["h1_features"]].values)[:, 1]
    df["p_m15_hyb"] = b_hyb["clf_m15"].predict_proba(df[b_hyb["m15_features"]].values)[:, 1]

    # Directions & States
    for tag in ["base", "hyb"]:
        df[f"d1_{tag}"] = np.where(df[f"p_d1_{tag}"] >= 0.50, "BULL", "BEAR")
        df[f"h4_{tag}"] = np.where(df[f"p_h4_{tag}"] >= 0.50, "BULL", "BEAR")
        df[f"h1_{tag}"] = np.where(df[f"p_h1_{tag}"] >= 0.50, "BULL", "BEAR")
        df[f"m15_{tag}"] = np.where(df[f"p_m15_{tag}"] >= 0.50, "BULL", "BEAR")
        df[f"state_{tag}"] = df[f"d1_{tag}"] + "_" + df[f"h4_{tag}"] + "_" + df[f"h1_{tag}"] + "_" + df[f"m15_{tag}"]
        df[f"prev_state_{tag}"] = df[f"state_{tag}"].shift(1)

    def simulate(engine_tag):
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
        
        states = df[f"state_{engine_tag}"].values
        prev_states = df[f"prev_state_{engine_tag}"].values
        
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
            
            sig = None
            if t_bull_bear_bear or t_bull_bull_bear or t_bull_bear_bull:
                sig = "BUY"
            elif t_bear_bear_bear or t_bear_bull_bull:
                sig = "SELL"
                
            if sig is None: continue
            
            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_pips = sl_mult * atr_p
            tp_pips = tp_mult * atr_p
            
            sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
            tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)
            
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
            pnl_r = pnl_pips / sl_pips
            pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)
            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            
            trades.append({
                "entry_time": entry_dt,
                "exit_time": pd.to_datetime(times[exit_idx], utc=True),
                "pnl_pips": pnl_pips,
                "pnl_r": pnl_r,
                "pnl_dollar": pnl_dollar,
                "year": entry_dt.year
            })
            last_exit = exit_idx + 1

        return pd.DataFrame(trades)

    print("\n[Sim 1] Simulating 4-Tier LightGBM Production Baseline...")
    res_base = simulate("base")
    print("[Sim 2] Simulating 5-Tier Hybrid (XGBoost D1 + CatBoost H4/H1/M15)...")
    res_hyb = simulate("hyb")

    def calc(tdf):
        w = len(tdf[tdf['pnl_r'] > 0])
        l = len(tdf[tdf['pnl_r'] < 0])
        wr = w / len(tdf) * 100.0
        gw = tdf[tdf['pnl_r'] > 0]['pnl_dollar'].sum()
        gl = abs(tdf[tdf['pnl_r'] < 0]['pnl_dollar'].sum())
        pf = gw / gl if gl > 0 else 999.0
        net_d = tdf['pnl_dollar'].sum()
        net_r = tdf['pnl_r'].sum()
        net_p = tdf['pnl_pips'].sum()
        tdf['cum'] = tdf['pnl_dollar'].cumsum()
        max_dd = (tdf['cum'].cummax() - tdf['cum']).max()
        return len(tdf), wr, pf, net_d, net_r, net_p, max_dd

    n_b, wr_b, pf_b, d_b, r_b, p_b, dd_b = calc(res_base)
    n_h, wr_h, pf_h, d_h, r_h, p_h, dd_h = calc(res_hyb)

    print("\n" + "=" * 95)
    print("4-YEAR AUDITED RESULTS: 5-TIER HYBRID VS 4-TIER LIGHTGBM (SEPT 2022 - OCT 2026)")
    print("=" * 95)
    print(f"{'Metric':<26} | {'4-Tier LightGBM Baseline':<24} | {'5-Tier Hybrid (XGB+Cat)':<24} | {'Delta':<15}")
    print("-" * 95)
    print(f"{'Total Trades':<26} | {n_b:<24} | {n_h:<24} | {n_h - n_b:+d} trades")
    print(f"{'Win Rate':<26} | {wr_b:.1f}%{'':<19} | {wr_h:.1f}%{'':<19} | {wr_h - wr_b:+.1f}%")
    print(f"{'Profit Factor':<26} | {pf_b:.2f}{'':<20} | {pf_h:.2f}{'':<20} | {pf_h - pf_b:+.2f}")
    print(f"{'Net Profit ($10k)':<26} | +${d_b:,.2f}{'':<14} | +${d_h:,.2f}{'':<14} | +${d_h - d_b:,.2f}")
    print(f"{'Net Return (R)':<26} | +{r_b:.1f} R{'':<18} | +{r_h:.1f} R{'':<18} | {r_h - r_b:+.1f} R")
    print(f"{'Net Pips':<26} | +{p_b:,.1f} pips{'':<13} | +{p_h:,.1f} pips{'':<13} | {p_h - p_b:+,.1f} pips")
    print(f"{'Max Drawdown ($)':<26} | -${dd_b:,.2f}{'':<14} | -${dd_h:,.2f}{'':<14} | ${dd_h - dd_b:+,.2f}")

    print("\n" + "-" * 95)
    print("YEAR-BY-YEAR HEAD-TO-HEAD COMPARISON:")
    print("-" * 95)
    for yr in sorted(res_base['year'].unique()):
        sb = res_base[res_base['year'] == yr]
        sh = res_hyb[res_hyb['year'] == yr]
        db_yr = sb['pnl_dollar'].sum() if len(sb)>0 else 0.0
        dh_yr = sh['pnl_dollar'].sum() if len(sh)>0 else 0.0
        wr_b_yr = sb['pnl_r'].gt(0).mean()*100.0 if len(sb)>0 else 0.0
        wr_h_yr = sh['pnl_r'].gt(0).mean()*100.0 if len(sh)>0 else 0.0
        print(f"Year {yr} | Baseline: {len(sb):<3} trades, WR {wr_b_yr:.1f}%, +${db_yr:,.2f} | Hybrid: {len(sh):<3} trades, WR {wr_h_yr:.1f}%, +${dh_yr:,.2f}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(res_base['entry_time'], res_base['cum'], label=f"4-Tier LightGBM Baseline (PF {pf_b:.2f}, +${d_b:,.0f})", color='#7f8c8d', lw=1.8, ls='--')
    ax.plot(res_hyb['entry_time'], res_hyb['cum'], label=f"5-Tier Hybrid XGB+Cat (PF {pf_h:.2f}, +${d_h:,.0f})", color='#2980b9', lw=2.2)
    ax.set_title("GBP/USD 4-Year Head-to-Head Portfolio Simulation (2022 - 2026)\n5-Tier Hybrid (XGBoost D1 + CatBoost H4/H1/M15) vs 4-Tier LightGBM Baseline", fontsize=12, fontweight='bold')
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Cumulative Profit ($)", fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    plot_file = PROJECT_ROOT / "research" / "gbpusd_true_head_to_head_4yr.png"
    plt.savefig(plot_file, dpi=150)
    print(f"\nSaved comparison plot to: {plot_file}")

if __name__ == "__main__":
    main()
