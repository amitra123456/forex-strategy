"""
AUD/USD 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION & HORIZON AUDIT (2014-2026)
=============================================================================
Simulates 318,001 M15 bars across 12.8 years:
1. Evaluates 5-Tier MTF transitions across the full 12.8-year history.
2. Compares Legacy Wide Targets (2.5x SL / 7.5x TP / 80-bar max hold) vs
   Calibrated Intraday Targets (1.5x SL / 4.5x TP / 32-bar max hold).
3. Tests Session Windows:
   - Full Day / Global (00:00-21:00 UTC)
   - European/US Trimmed (07:00-16:30 UTC)
   - Asian + London (00:00-16:30 UTC)
   - Asian/London Overlap (06:00-12:00 UTC)
4. MANDATORY M1 CONVICTION SENSITIVITY GRID:
   - Unfiltered (P >= 0.0)
   - P >= 0.50
   - P >= 0.55
   - P >= 0.60
   - P >= 0.65
   - P >= 0.70
5. Tests the Daily 200 EMA Wall Shield (1.0x ATR buffer).
6. Separates In-Sample (2014-2021) from Blind Out-of-Sample (2022-2026).
7. Outputs full comparative equity curves and audit metrics.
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

def main():
    print("=" * 95)
    print("AUD/USD 12-YEAR 5-TIER HYBRID SIMULATION & CALIBRATION AUDIT (2014-2026)")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "AUDUSD_MTF_5TIER_12Y_models.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Missing data: {data_path}")
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing model bundle: {bundle_path}")

    print(f"Loading 12-year features from {data_path.name}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Loaded {len(df):,} M15 bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    print(f"\nLoading trained 5-Tier Hybrid Bundle from {bundle_path.name}...")
    bundle = joblib.load(bundle_path)

    # 1. Predict 5-Tier States
    print("\n[Step 1] Computing 5-Tier State Predictions across 318,001 bars...")
    t0 = time.time()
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
    print(f"   ✓ State predictions generated in {time.time() - t0:.1f}s.")

    # 2. Compute M1 Microstructure Momentum Probabilities
    print("\n[Step 2] Computing Model 1 (M1) Microstructure Momentum Probabilities...")
    raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
    if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
        raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
    df["p_m1"] = compute_ml_probabilities(raw_m15, "AUDUSD", "M15")
    print("   ✓ M1 probabilities computed.")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    # AUDUSD pip multiplier: 10000.0 (0.0001 = 1 pip)
    atrs = (df["atr_15"].values * 10000.0)
    hours = df["time"].dt.hour.values
    minutes = df["time"].dt.minute.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values
    dist_d1_200_arr = df["dist_d1_ema200_atr"].values

    def run_backtest(sl_mult=1.5, tp_mult=4.5, max_hold=32,
                     m1_min=0.50, wall_shield=False, session_start=7.0, session_end=16.5,
                     setups=["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]):
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit:
                continue

            hr = hours[i]
            mn = minutes[i]
            t_dec = hr + mn / 60.0
            dow = dows[i]

            # Session Filter
            if not (session_start <= t_dec <= session_end):
                continue
            # Global Sunday Reopen Blackout: Skip Sunday before Monday 00:00:00 UTC
            if dow == 6 or (dow == 0 and hr < 0):
                continue
            # Mandatory Friday Auto-Liquidation: no entries after Friday 15:00 UTC
            if dow == 4 and hr >= 15:
                continue

            p_st = prev_states[i]
            c_st = states[i]

            sig = None
            s_name = None

            # Transitions
            # 1. Full Alignment
            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            # 2. Shallow Dips
            elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"
            # 3. Knife Catching Dips
            elif p_st == "BULL_BEAR_BEAR_BEAR" and c_st == "BULL_BEAR_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BEAR"
            elif p_st == "BEAR_BULL_BULL_BULL" and c_st == "BEAR_BULL_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"
            # 4. H4 Correction Resumption
            elif p_st == "BULL_BEAR_BULL_BEAR" and c_st == "BULL_BEAR_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BULL"
            elif p_st == "BEAR_BULL_BEAR_BULL" and c_st == "BEAR_BULL_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"

            if sig is None or s_name not in setups:
                continue

            # M1 Filter
            m1_val = p_m1_arr[i]
            if m1_min > 0.0:
                if sig == "BUY" and m1_val < m1_min:
                    continue
                if sig == "SELL" and m1_val > (1.0 - m1_min):
                    continue

            # Daily 200 EMA Wall Shield (1.0x ATR buffer)
            d1_dist = dist_d1_200_arr[i]
            if wall_shield:
                if sig == "BUY" and (-1.0 <= d1_dist <= 0.0):
                    continue
                if sig == "SELL" and (0.0 <= d1_dist <= 1.0):
                    continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 3.0 else 6.0
            sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
            tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)

            exit_p = None
            exit_idx = None
            max_fav_p = entry_p

            for k in range(i + 1, min(i + 1 + max_hold, N)):
                if sig == "BUY" and highs[k] > max_fav_p:
                    max_fav_p = highs[k]
                elif sig == "SELL" and lows[k] < max_fav_p:
                    max_fav_p = lows[k]

                # Mandatory Friday Auto-Liquidation: 15:45 NY time (19:45/20:45 UTC)
                if dows[k] == 4 and (hours[k] > 19 or (hours[k] == 19 and minutes[k] >= 45)):
                    exit_p = closes[k]
                    exit_idx = k
                    break

                if sig == "BUY":
                    if lows[k] <= sl_p:
                        exit_p = sl_p; exit_idx = k; break
                    elif highs[k] >= tp_p:
                        exit_p = tp_p; exit_idx = k; break
                else:
                    if highs[k] >= sl_p:
                        exit_p = sl_p; exit_idx = k; break
                    elif lows[k] <= tp_p:
                        exit_p = tp_p; exit_idx = k; break

            if exit_p is None:
                exit_idx = min(i + max_hold, N - 1)
                exit_p = closes[exit_idx]

            pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
            risk_pips = sl_mult * atr_p
            pnl_r = pnl_pips / risk_pips
            mfe_pips = (max_fav_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - max_fav_p) * 10000.0
            mfe_r = mfe_pips / risk_pips

            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            exit_dt = pd.to_datetime(times[exit_idx], utc=True)
            is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))
            aligned_m1 = m1_val if sig == "BUY" else (1.0 - m1_val)

            trades.append({
                "entry_time": entry_dt,
                "exit_time": exit_dt,
                "year": entry_dt.year,
                "hour": entry_dt.hour,
                "dow": entry_dt.dayofweek,
                "is_oos": is_oos,
                "setup": s_name,
                "side": sig,
                "entry_p": entry_p,
                "exit_p": exit_p,
                "sl_p": sl_p,
                "tp_p": tp_p,
                "atr_p": atr_p,
                "pnl_pips": pnl_pips,
                "pnl_r": pnl_r,
                "is_win": 1 if pnl_r > 0 else 0,
                "bars_held": exit_idx - (i + 1),
                "mfe_r": mfe_r,
                "m1_raw": m1_val,
                "m1_conviction": aligned_m1,
                "dist_d1_200": d1_dist
            })

            last_exit = exit_idx

        return pd.DataFrame(trades)

    def calc_metrics(tdf):
        if len(tdf) == 0:
            return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd_r": 0.0}
        n = len(tdf)
        w = tdf[tdf["pnl_r"] > 0]
        l = tdf[tdf["pnl_r"] <= 0]
        wr = len(w) / n * 100.0
        gw = w["pnl_r"].sum()
        gl = abs(l["pnl_r"].sum())
        pf = gw / (gl + 1e-9)
        net_r = tdf["pnl_r"].sum()

        # Max Drawdown
        cum = tdf["pnl_r"].cumsum()
        peak = cum.cummax()
        dd = peak - cum
        max_dd = dd.max()

        return {
            "trades": n,
            "wr": wr,
            "pf": pf,
            "net_r": net_r,
            "max_dd_r": max_dd
        }

    # Configuration Benchmark Suite
    configs = [
        # Targets Comparison
        ("1. Legacy Wide (2.5x/7.5x/80b, 07-16:30 UTC, Unfiltered)",
         dict(sl_mult=2.5, tp_mult=7.5, max_hold=80, m1_min=0.0, wall_shield=False, session_start=7.0, session_end=16.5)),
        ("2. Calibrated Intraday (1.5x/4.5x/32b, 07-16:30 UTC, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_start=7.0, session_end=16.5)),

        # Session Windows (with Calibrated 1.5x/4.5x/32b, Unfiltered)
        ("3. Session: Full Day (00:00-21:00 UTC, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_start=0.0, session_end=21.0)),
        ("4. Session: Asian+London (00:00-16:30 UTC, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_start=0.0, session_end=16.5)),
        ("5. Session: Asian/London Overlap (06:00-12:00 UTC, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_start=6.0, session_end=12.0)),
        ("6. Session: Euro/US Trimmed (07:00-16:30 UTC, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_start=7.0, session_end=16.5)),

        # MANDATORY M1 CONVICTION SENSITIVITY GRID (07:00-16:30 UTC)
        ("7. M1 Sensitivity: Unfiltered (P >= 0.00)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_start=7.0, session_end=16.5)),
        ("8. M1 Sensitivity: P >= 0.50 (Directional Confirmation)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=False, session_start=7.0, session_end=16.5)),
        ("9. M1 Sensitivity: P >= 0.55 (Moderate Conviction)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.55, wall_shield=False, session_start=7.0, session_end=16.5)),
        ("10. M1 Sensitivity: P >= 0.60 (High Conviction)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=False, session_start=7.0, session_end=16.5)),
        ("11. M1 Sensitivity: P >= 0.65 (Strong Conviction)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.65, wall_shield=False, session_start=7.0, session_end=16.5)),
        ("12. M1 Sensitivity: P >= 0.70 (Elite Conviction)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.70, wall_shield=False, session_start=7.0, session_end=16.5)),

        # M1 CONVICTION GRID on Asian+London (00:00-16:30 UTC)
        ("13. Asian+London M1 Grid: P >= 0.50",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=False, session_start=0.0, session_end=16.5)),
        ("14. Asian+London M1 Grid: P >= 0.60",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=False, session_start=0.0, session_end=16.5)),
        ("15. Asian+London M1 Grid: P >= 0.70",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.70, wall_shield=False, session_start=0.0, session_end=16.5)),

        # Daily 200 EMA Wall Shield Evaluation
        ("16. Wall Shield ON (07-16:30, M1 P >= 0.50)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=True, session_start=7.0, session_end=16.5)),
        ("17. Wall Shield ON (07-16:30, M1 P >= 0.60)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=True, session_start=7.0, session_end=16.5)),

        # Setup Variations
        ("18. All 8 Setups (07-16:30, M1 P >= 0.50)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=False, session_start=7.0, session_end=16.5,
              setups=["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL",
                      "BULL_BEAR_BEAR", "BEAR_BULL_BEAR", "BULL_BEAR_BULL", "BEAR_BULL_BEAR"])),
    ]

    print("\n" + "=" * 120)
    print("RUNNING 12-YEAR CONFIGURATION BENCHMARKS")
    print("=" * 120)

    results = {}
    trade_dfs = {}

    for name, params in configs:
        t_start = time.time()
        tdf = run_backtest(**params)
        trade_dfs[name] = tdf
        all_m = calc_metrics(tdf)
        is_m = calc_metrics(tdf[~tdf["is_oos"]])
        oos_m = calc_metrics(tdf[tdf["is_oos"]])
        results[name] = {
            "all": all_m, "is": is_m, "oos": oos_m
        }
        print(f"[{name[:48]:<48}] {time.time()-t_start:4.1f}s | 12Y: {all_m['trades']:<4} tr, {all_m['wr']:4.1f}% WR, {all_m['pf']:4.2f} PF, {all_m['net_r']:+7.1f} R | OOS: {oos_m['trades']:<4} tr, {oos_m['wr']:4.1f}% WR, {oos_m['pf']:4.2f} PF, {oos_m['net_r']:+7.1f} R, {oos_m['max_dd_r']:4.1f} R DD")

    # Save detailed trade logs of key configurations for forensics
    key_shield = "16. Wall Shield ON (07-16:30, M1 P >= 0.50)"
    key_conviction = "10. M1 Sensitivity: P >= 0.60 (High Conviction)"
    trade_dfs[key_shield].to_csv(PROJECT_ROOT / "research" / "audusd_12y_shielded_trades.csv", index=False)
    trade_dfs[key_conviction].to_csv(PROJECT_ROOT / "research" / "audusd_12y_conviction_trades.csv", index=False)

    # Plot Equity Curves
    plt.figure(figsize=(15, 8), dpi=150)
    plot_keys = [
        "1. Legacy Wide (2.5x/7.5x/80b, 07-16:30 UTC, Unfiltered)",
        "2. Calibrated Intraday (1.5x/4.5x/32b, 07-16:30 UTC, Unfiltered)",
        "7. M1 Sensitivity: Unfiltered (P >= 0.00)",
        "8. M1 Sensitivity: P >= 0.50 (Directional Confirmation)",
        "9. M1 Sensitivity: P >= 0.55 (Moderate Conviction)",
        "10. M1 Sensitivity: P >= 0.60 (High Conviction)",
        "11. M1 Sensitivity: P >= 0.65 (Strong Conviction)",
        "12. M1 Sensitivity: P >= 0.70 (Elite Conviction)",
        "16. Wall Shield ON (07-16:30, M1 P >= 0.50)",
    ]

    colors = ["gray", "lightcoral", "black", "blue", "teal", "green", "purple", "orange", "crimson"]

    for idx, key in enumerate(plot_keys):
        tdf = trade_dfs[key]
        if len(tdf) > 0:
            cum_r = tdf.set_index("entry_time")["pnl_r"].cumsum()
            lbl = f"{key[:36]} ({results[key]['all']['net_r']:+.1f}R, PF {results[key]['all']['pf']:.2f}, OOS {results[key]['oos']['net_r']:+.1f}R)"
            plt.plot(cum_r.index, cum_r.values, label=lbl, color=colors[idx % len(colors)], lw=1.6)

    plt.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.7, label="OOS Split (2022-01-01)")
    plt.title("AUD/USD 12-Year 5-Tier Hybrid Sniper: Strategy Refinement & M1 Sensitivity Grid (2014-2026)", fontsize=13, fontweight="bold")
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Cumulative Net Alpha (R)", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "audusd_12y_5tier_equity.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"\n✓ Saved 12-year comparative equity curves to: {chart_path.name}")

    # Print Full Comparative Table
    print("\n" + "=" * 125)
    print(f"{'CONFIGURATION':<55} | {'12Y TR':<6} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<6} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10} {'OOS DD':<7}")
    print("=" * 125)
    for name, r in results.items():
        a = r["all"]
        o = r["oos"]
        print(f"{name:<55} | {a['trades']:<6} {a['wr']:<6.1f}% {a['pf']:<7.2f} {a['net_r']:<+10.1f} | {o['trades']:<6} {o['wr']:<6.1f}% {o['pf']:<7.2f} {o['net_r']:<+10.1f} {o['max_dd_r']:<7.1f}")
    print("=" * 125)

if __name__ == "__main__":
    main()
