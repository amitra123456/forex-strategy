"""
USD/CAD 12-YEAR FORENSIC LOSS AUDIT: SETUPS, CONVICTION BANDS & WALL SHIELD ANALYSIS
======================================================================================
Performs deep empirical inspection on 12-Year USD/CAD dataset (2014-2026):
1. Setup expectancies across 12-Year Full and Blind OOS (2022-2026).
2. Daily 200 EMA Wall Shield Audit (< 1.0 ATR buffer): does USD/CAD bounce or break out?
3. Conviction Bands Audit (<0.50, 0.50-0.55, 0.55-0.60, 0.60-0.65, 0.65-0.70, >=0.70).
4. Hourly Distribution across the trading day (00:00 - 23:00 UTC).
5. Year-by-Year Performance Breakdown (2014 - 2026).
6. Generates 4-panel visual dashboard to research/usdcad_12y_refinements_study.png.
7. Copies generated PNGs to C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a/
"""

import sys
import os
import shutil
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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from analysis.simulation_engine import compute_ml_probabilities

def main():
    print("=" * 105)
    print("USD/CAD 12-YEAR DEEP FORENSIC LOSS AUDIT: SETUPS, CONVICTION BANDS & WALL SHIELD")
    print("=" * 105)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "USDCAD_MTF_5TIER_12Y_models.joblib"

    print("Loading feature dataset and model bundle...")
    df = pd.read_parquet(data_path)
    bundle = joblib.load(bundle_path)

    # 1. State Predictions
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

    # 2. M1 Probabilities
    raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
    if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
        raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
    df["p_m1"] = compute_ml_probabilities(raw_m15, "USDCAD", "M15")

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
    dist_d1_200_arr = df["dist_d1_ema200_atr"].values

    # Run unconstrained backtest (Full Day 00:00-24:00 UTC, Calibrated Intraday 1.5x SL / 4.5x TP / 32 bars)
    sl_mult = 1.5; tp_mult = 4.5; max_hold = 32
    trades = []
    last_exit = -1

    for i in range(100, N - 1):
        if i <= last_exit:
            continue

        hr = hours[i]
        mn = minutes[i]
        dow = dows[i]

        # Global Sunday Reopen Blackout: trades blocked before Monday 00:00:00 UTC
        if dow == 6 or (dow == 0 and hr < 0):
            continue
        # Friday Auto-Liquidation: no entries after Friday 15:00 UTC
        if dow == 4 and hr >= 15:
            continue

        p_st = prev_states[i]
        c_st = states[i]
        sig = None
        s_name = None

        if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
            sig = "BUY"; s_name = "BULL_BULL_BULL"
        elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
        elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
            sig = "BUY"; s_name = "BULL_BULL_BEAR"
        elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BULL"

        if sig is None:
            continue

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 3.0 else 10.0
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

            # Friday Auto-Liquidation: 3:45 PM NY Time (19:45/20:45 UTC)
            if dows[k] == 4 and hours[k] >= 19:
                exit_p = closes[k]; exit_idx = k; break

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
        d1_dist = dist_d1_200_arr[i]
        m1_val = p_m1_arr[i]
        aligned_m1 = m1_val if sig == "BUY" else (1.0 - m1_val)

        # Daily 200 EMA Wall Proximity (< 1.0 ATR)
        near_wall = (-1.0 <= d1_dist <= 0.0) if sig == "BUY" else (0.0 <= d1_dist <= 1.0)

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
            "dist_d1_200": d1_dist,
            "near_wall": near_wall
        })

        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    print(f"Total simulated unconstrained trades: {len(tdf):,}")

    def calc_stats(sub):
        if len(sub) == 0:
            return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd_r": 0.0}
        n = len(sub)
        w = sub[sub["pnl_r"] > 0]
        l = sub[sub["pnl_r"] <= 0]
        wr = len(w) / n * 100.0
        gw = w["pnl_r"].sum()
        gl = abs(l["pnl_r"].sum())
        pf = gw / (gl + 1e-9)
        net_r = sub["pnl_r"].sum()
        cum = sub["pnl_r"].cumsum()
        peak = cum.cummax()
        dd = peak - cum
        max_dd = dd.max()
        return {"trades": n, "wr": wr, "pf": pf, "net_r": net_r, "max_dd_r": max_dd}

    # =========================================================================
    # 1. SETUP BREAKDOWN (12Y & OOS)
    # =========================================================================
    print("\n" + "=" * 95)
    print("1. SETUP BREAKDOWN (1.5x SL / 4.5x TP / 32 bars)")
    print("=" * 95)
    print(f"{'SETUP':<20} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10}")
    print("-" * 95)

    for s in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]:
        sub_all = tdf[tdf["setup"] == s]
        sub_oos = tdf[(tdf["setup"] == s) & tdf["is_oos"]]
        s_a = calc_stats(sub_all)
        s_o = calc_stats(sub_oos)
        print(f"{s:<20} | {s_a['trades']:<7} {s_a['wr']:<6.1f}% {s_a['pf']:<7.2f} {s_a['net_r']:<+10.1f} | {s_o['trades']:<7} {s_o['wr']:<6.1f}% {s_o['pf']:<7.2f} {s_o['net_r']:<+10.1f}")

    # =========================================================================
    # 2. DAILY 200 EMA WALL SHIELD AUDIT
    # =========================================================================
    print("\n" + "=" * 95)
    print("2. DAILY 200 EMA WALL SHIELD AUDIT (DOES USD/CAD BOUNCE OR BREAK OUT?)")
    print("=" * 95)

    near_trades = tdf[tdf["near_wall"]]
    away_trades = tdf[~tdf["near_wall"]]
    s_near = calc_stats(near_trades)
    s_away = calc_stats(away_trades)

    near_oos = tdf[tdf["near_wall"] & tdf["is_oos"]]
    away_oos = tdf[(~tdf["near_wall"]) & tdf["is_oos"]]
    s_near_oos = calc_stats(near_oos)
    s_away_oos = calc_stats(away_oos)

    print(f"Trades Near D1 200 EMA Wall (< 1.0 ATR):  12Y: {s_near['trades']} tr, {s_near['wr']:.1f}% WR, {s_near['pf']:.2f} PF, {s_near['net_r']:+.1f} R | OOS: {s_near_oos['trades']} tr, {s_near_oos['wr']:.1f}% WR, {s_near_oos['pf']:.2f} PF, {s_near_oos['net_r']:+.1f} R")
    print(f"Trades Away from D1 200 EMA Wall:         12Y: {s_away['trades']} tr, {s_away['wr']:.1f}% WR, {s_away['pf']:.2f} PF, {s_away['net_r']:+.1f} R | OOS: {s_away_oos['trades']} tr, {s_away_oos['wr']:.1f}% WR, {s_away_oos['pf']:.2f} PF, {s_away_oos['net_r']:+.1f} R")

    # =========================================================================
    # 3. CONVICTION BANDS AUDIT
    # =========================================================================
    print("\n" + "=" * 95)
    print("3. CONVICTION BANDS BREAKDOWN (<0.50, 0.50-0.55, 0.55-0.60, 0.60-0.65, 0.65-0.70, >=0.70)")
    print("=" * 95)
    print(f"{'CONVICTION BAND':<24} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10}")
    print("-" * 95)

    bands = [
        ("Adverse (< 0.50)", tdf["m1_conviction"] < 0.50),
        ("Band 0.50 - 0.55", (tdf["m1_conviction"] >= 0.50) & (tdf["m1_conviction"] < 0.55)),
        ("Band 0.55 - 0.60", (tdf["m1_conviction"] >= 0.55) & (tdf["m1_conviction"] < 0.60)),
        ("Band 0.60 - 0.65", (tdf["m1_conviction"] >= 0.60) & (tdf["m1_conviction"] < 0.65)),
        ("Band 0.65 - 0.70", (tdf["m1_conviction"] >= 0.65) & (tdf["m1_conviction"] < 0.70)),
        ("Elite (>= 0.70)", tdf["m1_conviction"] >= 0.70),
    ]

    for b_name, mask in bands:
        sub_all = tdf[mask]
        sub_oos = tdf[mask & tdf["is_oos"]]
        s_a = calc_stats(sub_all)
        s_o = calc_stats(sub_oos)
        print(f"{b_name:<24} | {s_a['trades']:<7} {s_a['wr']:<6.1f}% {s_a['pf']:<7.2f} {s_a['net_r']:<+10.1f} | {s_o['trades']:<7} {s_o['wr']:<6.1f}% {s_o['pf']:<7.2f} {s_o['net_r']:<+10.1f}")

    print("\n" + "-" * 95)
    print("CUMULATIVE CONVICTION THRESHOLDS (P >= Threshold)")
    print("-" * 95)
    print(f"{'THRESHOLD':<24} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} {'12Y DD':<7} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10} {'OOS DD':<7}")
    print("-" * 115)

    cum_threshs = [
        ("Unfiltered (P >= 0.0)", tdf["m1_conviction"] >= 0.0),
        ("P >= 0.50", tdf["m1_conviction"] >= 0.50),
        ("P >= 0.55", tdf["m1_conviction"] >= 0.55),
        ("P >= 0.60", tdf["m1_conviction"] >= 0.60),
        ("P >= 0.65", tdf["m1_conviction"] >= 0.65),
        ("P >= 0.70", tdf["m1_conviction"] >= 0.70),
    ]

    for t_name, mask in cum_threshs:
        sub_all = tdf[mask]
        sub_oos = tdf[mask & tdf["is_oos"]]
        s_a = calc_stats(sub_all)
        s_o = calc_stats(sub_oos)
        print(f"{t_name:<24} | {s_a['trades']:<7} {s_a['wr']:<6.1f}% {s_a['pf']:<7.2f} {s_a['net_r']:<+10.1f} {s_a['max_dd_r']:<7.1f} | {s_o['trades']:<7} {s_o['wr']:<6.1f}% {s_o['pf']:<7.2f} {s_o['net_r']:<+10.1f} {s_o['max_dd_r']:<7.1f}")

    # =========================================================================
    # 4. HOURLY DISTRIBUTION AUDIT
    # =========================================================================
    print("\n" + "=" * 95)
    print("4. HOURLY DISTRIBUTION AUDIT (OOS 2022-2026, P >= 0.50)")
    print("=" * 95)
    oos_p50 = tdf[tdf["is_oos"] & (tdf["m1_conviction"] >= 0.50)]
    for hr in range(0, 24):
        sub_hr = oos_p50[oos_p50["hour"] == hr]
        if len(sub_hr) == 0:
            continue
        s_hr = calc_stats(sub_hr)
        print(f"Hour {hr:02d}:00 UTC: {s_hr['trades']:<4} trades | WR: {s_hr['wr']:<5.1f}% | PF: {s_hr['pf']:<5.2f} | Net R: {s_hr['net_r']:<+8.1f}")

    # =========================================================================
    # 5. YEAR-BY-YEAR PERFORMANCE AUDIT (2014 TO 2026)
    # =========================================================================
    print("\n" + "=" * 95)
    print("5. YEAR-BY-YEAR PERFORMANCE BREAKDOWN (2014 - 2026, P >= 0.50)")
    print("=" * 95)
    print(f"{'YEAR':<6} | {'TRADES':<7} {'WIN RATE':<9} {'PROFIT FACTOR':<14} {'NET R':<10} {'MAX DD (R)':<10}")
    print("-" * 65)
    p50_trades = tdf[tdf["m1_conviction"] >= 0.50]
    for yr in sorted(p50_trades["year"].unique()):
        sub_yr = p50_trades[p50_trades["year"] == yr]
        s_yr = calc_stats(sub_yr)
        print(f"{yr:<6} | {s_yr['trades']:<7} {s_yr['wr']:<8.1f}% {s_yr['pf']:<14.2f} {s_yr['net_r']:<+10.1f} {s_yr['max_dd_r']:<10.1f}")

    # =========================================================================
    # 6. GENERATE VISUAL DASHBOARD
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)

    # Plot 1: Cumulative Equity by Conviction Threshold
    for t_name, mask, clr in [
        ("P >= 0.50", tdf["m1_conviction"] >= 0.50, "green"),
        ("P >= 0.55", tdf["m1_conviction"] >= 0.55, "blue"),
        ("P >= 0.60", tdf["m1_conviction"] >= 0.60, "purple"),
        ("P >= 0.65", tdf["m1_conviction"] >= 0.65, "darkorange"),
        ("P >= 0.70", tdf["m1_conviction"] >= 0.70, "crimson")
    ]:
        sub = tdf[mask].sort_values("entry_time")
        if len(sub) > 0:
            cum = sub["pnl_r"].cumsum()
            axes[0, 0].plot(sub["entry_time"], cum, label=f"{t_name} ({cum.iloc[-1]:+.1f} R)", lw=1.8, color=clr)
    axes[0, 0].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6, label="OOS Split (2022)")
    axes[0, 0].set_title("12-Year Cumulative Net Alpha by M1 Conviction Threshold", fontweight="bold")
    axes[0, 0].set_ylabel("Net Return (R)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8.5)

    # Plot 2: Setup Performance (12Y)
    setup_colors = {"BULL_BULL_BULL": "forestgreen", "BEAR_BEAR_BEAR": "crimson", "BULL_BULL_BEAR": "teal", "BEAR_BEAR_BULL": "coral"}
    for s in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]:
        sub = tdf[(tdf["setup"] == s) & (tdf["m1_conviction"] >= 0.50)].sort_values("entry_time")
        if len(sub) > 0:
            cum = sub["pnl_r"].cumsum()
            axes[0, 1].plot(sub["entry_time"], cum, label=f"{s} ({cum.iloc[-1]:+.1f} R)", lw=1.6, color=setup_colors.get(s, "black"))
    axes[0, 1].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6)
    axes[0, 1].set_title("Symmetric Elite 4 Setups Cumulative Equity (P >= 0.50)", fontweight="bold")
    axes[0, 1].set_ylabel("Net Return (R)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="upper left", fontsize=8.5)

    # Plot 3: Wall Shield Impact
    away_p50 = tdf[(~tdf["near_wall"]) & (tdf["m1_conviction"] >= 0.50)].sort_values("entry_time")
    near_p50 = tdf[tdf["near_wall"] & (tdf["m1_conviction"] >= 0.50)].sort_values("entry_time")
    if len(away_p50) > 0:
        axes[1, 0].plot(away_p50["entry_time"], away_p50["pnl_r"].cumsum(),
                        label=f"Away from Wall ({away_p50['pnl_r'].sum():+.1f} R, PF {calc_stats(away_p50)['pf']:.2f})", color="royalblue", lw=1.8)
    if len(near_p50) > 0:
        axes[1, 0].plot(near_p50["entry_time"], near_p50["pnl_r"].cumsum(),
                        label=f"Near D1 200 EMA Wall ({near_p50['pnl_r'].sum():+.1f} R, PF {calc_stats(near_p50)['pf']:.2f})", color="crimson", lw=1.8)
    axes[1, 0].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6)
    axes[1, 0].set_title("Daily 200 EMA Wall Shield Proximity (P >= 0.50)", fontweight="bold")
    axes[1, 0].set_ylabel("Net Return (R)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="upper left", fontsize=8.5)

    # Plot 4: Hourly Net Alpha in Blind OOS
    hr_oos = []
    hr_labels = []
    for hr in range(0, 24):
        sub_hr = oos_p50[oos_p50["hour"] == hr]
        hr_oos.append(sub_hr["pnl_r"].sum() if len(sub_hr) > 0 else 0)
        hr_labels.append(f"{hr:02d}h")
    colors = ["forestgreen" if v >= 0 else "crimson" for v in hr_oos]
    axes[1, 1].bar(hr_labels, hr_oos, color=colors, alpha=0.8, edgecolor="black")
    axes[1, 1].axhline(0, color="black", lw=1)
    axes[1, 1].set_title("OOS Hourly Net Alpha Distribution (2022-2026, P >= 0.50)", fontweight="bold")
    axes[1, 1].set_ylabel("Net Alpha (R)")
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    chart_file = PROJECT_ROOT / "research" / "usdcad_12y_refinements_study.png"
    plt.savefig(chart_file)
    plt.close()
    print(f"\n✓ Saved 12-Year Forensic Visual Dashboard to: {chart_file.name}")

    # Copy PNGs to parent brain directory
    target_dir = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    if target_dir.exists():
        src1 = PROJECT_ROOT / "research" / "usdcad_12y_5tier_equity.png"
        src2 = PROJECT_ROOT / "research" / "usdcad_12y_refinements_study.png"
        if src1.exists():
            shutil.copy2(src1, target_dir / src1.name)
            print(f"✓ Copied {src1.name} to {target_dir}")
        if src2.exists():
            shutil.copy2(src2, target_dir / src2.name)
            print(f"✓ Copied {src2.name} to {target_dir}")

if __name__ == "__main__":
    main()
