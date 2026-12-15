"""
XAU/USD (GOLD) 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION & HORIZON AUDIT (2014-2026)
=====================================================================================
Simulates 299,800 M15 bars across 12.8 years:
1. Evaluates 5-Tier MTF transitions across the full 12.8-year history.
2. Compares Legacy Wide Targets (2.5x SL / 7.5x TP / 80-bar max hold) vs
   Calibrated Intraday Targets (1.5x SL / 4.5x TP / 32-bar max hold).
3. Tests Session Windows:
   - Full Day (00:00 - 20:45 UTC)
   - London/NY (07:00 - 18:00 UTC)
   - NY Peak / Overlap (12:00 - 20:00 UTC)
   - Trimmed London/NY (07:00 - 16:30 UTC)
4. Evaluates Daily 200 EMA Wall Shield (1.0x ATR buffer).
5. MANDATORY M1 CONVICTION SENSITIVITY GRID:
   - Unfiltered (P >= 0.0)
   - P >= 0.50
   - P >= 0.55
   - P >= 0.60
   - P >= 0.65
   - P >= 0.70
6. Separates In-Sample (2014-2021) from Blind Out-of-Sample (2022-2026).
7. Outputs full comparative equity curves and audit metrics.
"""

import sys
import os
import time
import shutil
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
    print("XAU/USD (GOLD) 12-YEAR 5-TIER HYBRID SIMULATION & CALIBRATION AUDIT (2014-2026)")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "XAUUSD_MTF_5TIER_12Y_models.joblib"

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
    print("\n[Step 1] Computing 5-Tier State Predictions across 299,800 bars...")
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
    df["p_m1"] = compute_ml_probabilities(raw_m15, "XAUUSD", "M15")
    print(f"   ✓ M1 probabilities computed. Range: [{df['p_m1'].min():.3f}, {df['p_m1'].max():.3f}] | Mean: {df['p_m1'].mean():.3f}")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values # in Gold price units ($/oz)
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
            # Global Sunday Reopen Blackout: Trades blocked before Monday 00:00:00 UTC
            if dow == 6 or (dow == 0 and hr < 0):
                continue
            # Friday cutoff: no new entries after 15:00 UTC to avoid premature weekend liquidation
            if dow == 4 and hr >= 15:
                continue

            p_st = prev_states[i]
            c_st = states[i]

            sig = None
            s_name = None

            # 4 Symmetric Elite Transitions
            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"

            if sig is None or s_name not in setups:
                continue

            # M1 Conviction Filter (directional alignment)
            m1_val = p_m1_arr[i]
            aligned_m1 = m1_val if sig == "BUY" else (1.0 - m1_val)
            if aligned_m1 < m1_min:
                continue

            # Daily 200 EMA Wall Shield
            d1_dist = dist_d1_200_arr[i]
            if wall_shield:
                if sig == "BUY" and (-1.0 <= d1_dist <= 0.0):
                    continue
                if sig == "SELL" and (0.0 <= d1_dist <= 1.0):
                    continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 0.50 else 1.0 # Minimum ATR floor for Gold

            sl_dist = sl_mult * atr_p
            tp_dist = tp_mult * atr_p

            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

            exit_p = None
            exit_idx = None
            max_fav_p = entry_p

            for k in range(i + 1, min(i + 1 + max_hold, N)):
                if sig == "BUY" and highs[k] > max_fav_p:
                    max_fav_p = highs[k]
                elif sig == "SELL" and lows[k] < max_fav_p:
                    max_fav_p = lows[k]

                # Mandatory Friday Auto-Liquidation: 3:45 PM NY Time (19:45/20:45 UTC)
                # Any trade still open by Friday 19:45 UTC is liquidated at market close
                if dows[k] == 4 and ((hours[k] == 19 and minutes[k] >= 45) or hours[k] >= 20):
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

            # Metric Calculations (R-multiple normalized)
            pnl_price = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p)
            pnl_r = pnl_price / sl_dist
            pnl_pips = pnl_price * 10.0 # Standard 1 pip = 0.10 for XAU/USD

            mfe_price = (max_fav_p - entry_p) if sig == "BUY" else (entry_p - max_fav_p)
            mfe_r = mfe_price / sl_dist

            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            exit_dt = pd.to_datetime(times[exit_idx], utc=True)
            is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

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
                "pnl_price": pnl_price,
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
        gross_w = w["pnl_r"].sum()
        gross_l = abs(l["pnl_r"].sum())
        pf = gross_w / (gross_l + 1e-9)
        net_r = tdf["pnl_r"].sum()

        # Max DD in R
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

    # =========================================================================
    # PART 1: HORIZON, SESSION & WALL SHIELD EXPLORATION
    # =========================================================================
    configs_horizon = {
        "1. Legacy Wide (2.5x/7.5x, 80b, Full Day 00-20:45, M1>=0.50)": {
            "sl_mult": 2.5, "tp_mult": 7.5, "max_hold": 80, "m1_min": 0.50, "wall_shield": False,
            "session_start": 0.0, "session_end": 20.75
        },
        "2. Legacy Wide (2.5x/7.5x, 80b, London/NY 07-18 UTC, M1>=0.50)": {
            "sl_mult": 2.5, "tp_mult": 7.5, "max_hold": 80, "m1_min": 0.50, "wall_shield": False,
            "session_start": 7.0, "session_end": 18.0
        },
        "3. Calibrated Intraday (1.5x/4.5x, 32b, Full Day 00-20:45, M1>=0.50)": {
            "sl_mult": 1.5, "tp_mult": 4.5, "max_hold": 32, "m1_min": 0.50, "wall_shield": False,
            "session_start": 0.0, "session_end": 20.75
        },
        "4. Calibrated Intraday (1.5x/4.5x, 32b, London/NY 07-18 UTC, M1>=0.50)": {
            "sl_mult": 1.5, "tp_mult": 4.5, "max_hold": 32, "m1_min": 0.50, "wall_shield": False,
            "session_start": 7.0, "session_end": 18.0
        },
        "5. Calibrated Intraday (1.5x/4.5x, 32b, NY Peak 12-20 UTC, M1>=0.50)": {
            "sl_mult": 1.5, "tp_mult": 4.5, "max_hold": 32, "m1_min": 0.50, "wall_shield": False,
            "session_start": 12.0, "session_end": 20.0
        },
        "6. Calibrated Intraday (1.5x/4.5x, 32b, Trimmed 07-16:30 UTC, M1>=0.50)": {
            "sl_mult": 1.5, "tp_mult": 4.5, "max_hold": 32, "m1_min": 0.50, "wall_shield": False,
            "session_start": 7.0, "session_end": 16.5
        },
        "7. Calibrated Intraday + D1 200 EMA Wall Shield (Trimmed 07-16:30, M1>=0.50)": {
            "sl_mult": 1.5, "tp_mult": 4.5, "max_hold": 32, "m1_min": 0.50, "wall_shield": True,
            "session_start": 7.0, "session_end": 16.5
        }
    }

    print("\n" + "=" * 95)
    print("BENCHMARK 1: HORIZON, SESSION & WALL SHIELD EXPLORATION")
    print("=" * 95)

    results_horizon = {}
    for name, p in configs_horizon.items():
        t_start = time.time()
        tdf = run_backtest(**p)
        all_m = calc_metrics(tdf)
        is_m = calc_metrics(tdf[~tdf["is_oos"]])
        oos_m = calc_metrics(tdf[tdf["is_oos"]])
        results_horizon[name] = {"all": all_m, "is": is_m, "oos": oos_m, "tdf": tdf}
        print(f"[{name[:50]}] 12Y: {all_m['trades']:<4} tr, {all_m['wr']:.1f}% WR, {all_m['pf']:.2f} PF, {all_m['net_r']:+.1f} R | OOS: {oos_m['trades']:<4} tr, {oos_m['wr']:.1f}% WR, {oos_m['pf']:.2f} PF, {oos_m['net_r']:+.1f} R ({time.time()-t_start:.1f}s)")

    # =========================================================================
    # PART 2: MANDATORY M1 CONVICTION SENSITIVITY GRID (50, 55, 60, 65, 70)
    # =========================================================================
    # Tested on Calibrated Intraday (1.5x / 4.5x / 32 bars) in London/NY active window (07:00-16:30 UTC)
    grid_thresholds = [0.0, 0.50, 0.55, 0.60, 0.65, 0.70]
    grid_names = [
        "M1 Unfiltered (P >= 0.00)",
        "M1 Baseline   (P >= 0.50)",
        "M1 Moderate   (P >= 0.55)",
        "M1 High       (P >= 0.60)",
        "M1 Strict     (P >= 0.65)",
        "M1 Elite      (P >= 0.70)"
    ]

    print("\n" + "=" * 95)
    print("BENCHMARK 2: MANDATORY M1 CONVICTION SENSITIVITY GRID (07:00-16:30 UTC)")
    print("=" * 95)

    grid_results = {}
    grid_tdfs = {}

    for thresh, gname in zip(grid_thresholds, grid_names):
        t_start = time.time()
        tdf = run_backtest(
            sl_mult=1.5, tp_mult=4.5, max_hold=32,
            m1_min=thresh, wall_shield=False, session_start=7.0, session_end=16.5
        )
        all_m = calc_metrics(tdf)
        is_m = calc_metrics(tdf[~tdf["is_oos"]])
        oos_m = calc_metrics(tdf[tdf["is_oos"]])
        grid_results[gname] = {"all": all_m, "is": is_m, "oos": oos_m, "thresh": thresh}
        grid_tdfs[gname] = tdf
        print(f"[{gname}] 12Y: {all_m['trades']:<4} tr, {all_m['wr']:.1f}% WR, {all_m['pf']:.2f} PF, {all_m['net_r']:+.1f} R | OOS: {oos_m['trades']:<4} tr, {oos_m['wr']:.1f}% WR, {oos_m['pf']:.2f} PF, {oos_m['net_r']:+.1f} R, MaxDD: {oos_m['max_dd_r']:.1f} R")

    # Also test M1 grid on Full Session (07:00 - 18:00 UTC) for broader comparison
    print("\n" + "=" * 95)
    print("BENCHMARK 2B: M1 CONVICTION SENSITIVITY GRID ON EXTENDED SESSION (07:00-18:00 UTC)")
    print("=" * 95)
    ext_grid_results = {}
    for thresh, gname in zip(grid_thresholds, grid_names):
        tdf = run_backtest(
            sl_mult=1.5, tp_mult=4.5, max_hold=32,
            m1_min=thresh, wall_shield=False, session_start=7.0, session_end=18.0
        )
        all_m = calc_metrics(tdf)
        oos_m = calc_metrics(tdf[tdf["is_oos"]])
        ext_grid_results[gname] = {"all": all_m, "oos": oos_m}
        print(f"[{gname} 07-18 UTC] 12Y: {all_m['trades']:<4} tr, {all_m['wr']:.1f}% WR, {all_m['pf']:.2f} PF, {all_m['net_r']:+.1f} R | OOS: {oos_m['trades']:<4} tr, {oos_m['wr']:.1f}% WR, {oos_m['pf']:.2f} PF, {oos_m['net_r']:+.1f} R")

    # Save detailed trade logs of baseline, shielded, and high conviction for deep forensics
    tdf_base = grid_tdfs["M1 Baseline   (P >= 0.50)"]
    tdf_shield = run_backtest(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=True, session_start=7.0, session_end=16.5)
    tdf_p60 = grid_tdfs["M1 High       (P >= 0.60)"]
    tdf_unfiltered = grid_tdfs["M1 Unfiltered (P >= 0.00)"]

    tdf_base.to_csv(PROJECT_ROOT / "research" / "xauusd_12y_baseline_trades.csv", index=False)
    tdf_shield.to_csv(PROJECT_ROOT / "research" / "xauusd_12y_shielded_trades.csv", index=False)
    tdf_p60.to_csv(PROJECT_ROOT / "research" / "xauusd_12y_high_conviction_trades.csv", index=False)
    tdf_unfiltered.to_csv(PROJECT_ROOT / "research" / "xauusd_12y_trades_all.csv", index=False)

    # Plot Equity Curves
    plt.figure(figsize=(15, 8), dpi=150)
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    for (gname, tdf), color in zip(grid_tdfs.items(), colors):
        if len(tdf) > 0:
            cum_r = tdf.set_index("entry_time")["pnl_r"].cumsum()
            label_text = f"{gname}: 12Y {grid_results[gname]['all']['net_r']:+.1f}R (PF {grid_results[gname]['all']['pf']:.2f}) | OOS {grid_results[gname]['oos']['net_r']:+.1f}R (PF {grid_results[gname]['oos']['pf']:.2f})"
            plt.plot(cum_r.index, cum_r.values, label=label_text, lw=1.8, color=color)

    # Also plot Legacy Wide for contrast
    cum_legacy = results_horizon["1. Legacy Wide (2.5x/7.5x, 80b, Full Day 00-20:45, M1>=0.50)"]["tdf"].set_index("entry_time")["pnl_r"].cumsum()
    plt.plot(cum_legacy.index, cum_legacy.values, label="Legacy Wide (2.5x/7.5x, 80b, Full Day)", color="black", linestyle=":", lw=1.3, alpha=0.7)

    plt.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.7, label="OOS Split (2022)")
    plt.title("XAU/USD (Gold) 12-Year 5-Tier Hybrid: M1 Conviction Sensitivity Grid (2014-2026)", fontsize=13, fontweight="bold")
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Cumulative Net Alpha (R)", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    chart_path = PROJECT_ROOT / "research" / "xauusd_12y_5tier_equity.png"
    plt.savefig(chart_path)
    plt.close()
    print(f"\n✓ Saved 12-year comparative equity curves to: {chart_path.name}")

    # Copy to brain artifact directory if requested
    dest_brain = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    if dest_brain.exists():
        shutil.copy(chart_path, dest_brain / chart_path.name)
        print(f"✓ Copied chart to brain directory: {dest_brain / chart_path.name}")

    # Print Master Summary Table
    print("\n" + "=" * 125)
    print(f"{'M1 CONVICTION GRID / CONFIGURATION':<45} | {'12Y TR':<6} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<6} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10} {'OOS DD':<7}")
    print("=" * 125)
    for gname, r in grid_results.items():
        a = r["all"]
        o = r["oos"]
        print(f"{gname:<45} | {a['trades']:<6} {a['wr']:<6.1f}% {a['pf']:<7.2f} {a['net_r']:<+10.1f} | {o['trades']:<6} {o['wr']:<6.1f}% {o['pf']:<7.2f} {o['net_r']:<+10.1f} {o['max_dd_r']:<7.1f}")
    print("-" * 125)
    for hname in ["1. Legacy Wide (2.5x/7.5x, 80b, Full Day 00-20:45, M1>=0.50)",
                  "4. Calibrated Intraday (1.5x/4.5x, 32b, London/NY 07-18 UTC, M1>=0.50)",
                  "7. Calibrated Intraday + D1 200 EMA Wall Shield (Trimmed 07-16:30, M1>=0.50)"]:
        r = results_horizon[hname]
        a = r["all"]
        o = r["oos"]
        print(f"{hname[:45]:<45} | {a['trades']:<6} {a['wr']:<6.1f}% {a['pf']:<7.2f} {a['net_r']:<+10.1f} | {o['trades']:<6} {o['wr']:<6.1f}% {o['pf']:<7.2f} {o['net_r']:<+10.1f} {o['max_dd_r']:<7.1f}")
    print("=" * 125)

if __name__ == "__main__":
    main()
