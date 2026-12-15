"""
XAU/USD (GOLD) 12-YEAR FORENSIC AUDIT: SETUPS, CONVICTION TIERS & WALL SHIELD ANALYSIS
======================================================================================
Performs deep empirical inspection on the 12-Year dataset:
1. Breakdown of individual MTF transitions across 12.8 years and Modern OOS (2022-2026).
2. Forensic audit of the Daily 200 EMA Wall Shield on Gold (< 1.0 ATR buffer).
   - Does Gold break out or bounce at the 200 EMA?
3. Conviction Bands breakdown:
   - <0.50, 0.50-0.55, 0.55-0.60, 0.60-0.65, 0.65-0.70, >=0.70
   - Cumulative thresholds: P>=0.50, P>=0.55, P>=0.60, P>=0.65, P>=0.70
4. Hourly session performance distribution across the trading day.
5. Year-by-year performance audit (2014 to 2026).
6. Generates research/xauusd_12y_refinements_study.png and copies to brain artifact directory.
"""

import sys
import os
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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from analysis.simulation_engine import compute_ml_probabilities

def main():
    print("=" * 95)
    print("XAU/USD (GOLD) 12-YEAR FORENSIC AUDIT: SETUPS, CONVICTION TIERS & WALL SHIELD")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "XAUUSD_MTF_5TIER_12Y_models.joblib"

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
    df["p_m1"] = compute_ml_probabilities(raw_m15, "XAUUSD", "M15")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    hours = df["time"].dt.hour.values
    minutes = df["time"].dt.minute.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values
    dist_d1_200_arr = df["dist_d1_ema200_atr"].values

    # Run unconstrained simulation in active window (07:00-16:30 UTC), calibrated targets (1.5x / 4.5x / 32 bars)
    sl_mult = 1.5; tp_mult = 4.5; max_hold = 32
    trades = []
    last_exit = -1

    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; mn = minutes[i]; t_dec = hr + mn / 60.0; dow = dows[i]

        if not (7.0 <= t_dec <= 16.5): continue
        if dow == 6 or (dow == 0 and hr < 0): continue
        if dow == 4 and hr >= 15: continue

        p_st = prev_states[i]; c_st = states[i]
        sig = None; s_name = None

        if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
            sig = "BUY"; s_name = "BULL_BULL_BULL"
        elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
        elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
            sig = "BUY"; s_name = "BULL_BULL_BEAR"
        elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BULL"

        if sig is None: continue

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 0.50 else 1.0
        sl_dist = sl_mult * atr_p
        tp_dist = tp_mult * atr_p
        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_idx = None
        max_fav_p = entry_p

        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if sig == "BUY" and highs[k] > max_fav_p: max_fav_p = highs[k]
            elif sig == "SELL" and lows[k] < max_fav_p: max_fav_p = lows[k]

            if dows[k] == 4 and ((hours[k] == 19 and minutes[k] >= 45) or hours[k] >= 20):
                exit_p = closes[k]; exit_idx = k; break

            if sig == "BUY":
                if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
            else:
                if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(i + max_hold, N - 1); exit_p = closes[exit_idx]

        pnl_price = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p)
        pnl_r = pnl_price / sl_dist
        pnl_pips = pnl_price * 10.0
        mfe_price = (max_fav_p - entry_p) if sig == "BUY" else (entry_p - max_fav_p)
        mfe_r = mfe_price / sl_dist

        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))
        d1_dist = dist_d1_200_arr[i]
        m1_val = p_m1_arr[i]
        aligned_m1 = m1_val if sig == "BUY" else (1.0 - m1_val)

        # Wall proximity (< 1.0 ATR buffer)
        near_wall = (-1.0 <= d1_dist <= 0.0) if sig == "BUY" else (0.0 <= d1_dist <= 1.0)

        trades.append({
            "entry_time": entry_dt, "exit_time": exit_dt, "year": entry_dt.year,
            "hour": entry_dt.hour, "is_oos": is_oos, "setup": s_name, "side": sig,
            "pnl_price": pnl_price, "pnl_pips": pnl_pips, "pnl_r": pnl_r,
            "is_win": 1 if pnl_r > 0 else 0, "mfe_r": mfe_r,
            "m1_raw": m1_val, "m1_conviction": aligned_m1, "dist_d1_200": d1_dist,
            "near_wall": near_wall
        })
        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    print(f"Total unconstrained simulated trades in trimmed session: {len(tdf):,}")

    # =========================================================================
    # 1. SETUP BREAKDOWN (12Y & OOS)
    # =========================================================================
    print("\n" + "=" * 95)
    print("1. SETUP BREAKDOWN (TRIMMED SESSION 07:00-16:30 UTC | 1.5x SL / 4.5x TP)")
    print("=" * 95)
    print(f"{'SETUP':<18} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10}")
    print("-" * 95)

    for s in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]:
        sub_all = tdf[tdf["setup"] == s]
        sub_oos = tdf[(tdf["setup"] == s) & tdf["is_oos"]]

        wr_a = sub_all["is_win"].mean() * 100.0 if len(sub_all) > 0 else 0
        gw_a = sub_all[sub_all["pnl_r"] > 0]["pnl_r"].sum() if len(sub_all) > 0 else 0
        gl_a = abs(sub_all[sub_all["pnl_r"] <= 0]["pnl_r"].sum()) if len(sub_all) > 0 else 0
        pf_a = gw_a / (gl_a + 1e-9)
        nr_a = sub_all["pnl_r"].sum() if len(sub_all) > 0 else 0

        wr_o = sub_oos["is_win"].mean() * 100.0 if len(sub_oos) > 0 else 0
        gw_o = sub_oos[sub_oos["pnl_r"] > 0]["pnl_r"].sum() if len(sub_oos) > 0 else 0
        gl_o = abs(sub_oos[sub_oos["pnl_r"] <= 0]["pnl_r"].sum()) if len(sub_oos) > 0 else 0
        pf_o = gw_o / (gl_o + 1e-9)
        nr_o = sub_oos["pnl_r"].sum() if len(sub_oos) > 0 else 0

        print(f"{s:<18} | {len(sub_all):<7} {wr_a:<6.1f}% {pf_a:<7.2f} {nr_a:<+10.1f} | {len(sub_oos):<7} {wr_o:<6.1f}% {pf_o:<7.2f} {nr_o:<+10.1f}")

    # =========================================================================
    # 2. DAILY 200 EMA WALL SHIELD AUDIT
    # =========================================================================
    print("\n" + "=" * 95)
    print("2. DAILY 200 EMA WALL SHIELD AUDIT (DOES GOLD HIT A WALL OR BREAK OUT?)")
    print("=" * 95)

    near_trades = tdf[tdf["near_wall"]]
    away_trades = tdf[~tdf["near_wall"]]

    def calc_stats_block(sub):
        if len(sub) == 0: return 0, 0.0, 0.0, 0.0
        n = len(sub); wr = sub["is_win"].mean() * 100.0
        gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(sub[sub["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / (gl + 1e-9); nr = sub["pnl_r"].sum()
        return n, wr, pf, nr

    n_near, wr_near, pf_near, nr_near = calc_stats_block(near_trades)
    n_away, wr_away, pf_away, nr_away = calc_stats_block(away_trades)

    print(f"Trades Near D1 200 EMA Wall (< 1.0 ATR):  {n_near:,} trades | {wr_near:.1f}% WR | {pf_near:.2f} PF | Net: {nr_near:+.1f} R")
    print(f"Trades Away from D1 200 EMA Wall:         {n_away:,} trades | {wr_away:.1f}% WR | {pf_away:.2f} PF | Net: {nr_away:+.1f} R")

    near_oos = near_trades[near_trades["is_oos"]]
    away_oos = away_trades[away_trades["is_oos"]]
    n_near_o, wr_near_o, pf_near_o, nr_near_o = calc_stats_block(near_oos)
    n_away_o, wr_away_o, pf_away_o, nr_away_o = calc_stats_block(away_oos)

    print(f"OOS Near D1 200 EMA Wall (< 1.0 ATR):     {n_near_o:,} trades | {wr_near_o:.1f}% WR | {pf_near_o:.2f} PF | Net: {nr_near_o:+.1f} R")
    print(f"OOS Away from D1 200 EMA Wall:            {n_away_o:,} trades | {wr_away_o:.1f}% WR | {pf_away_o:.2f} PF | Net: {nr_away_o:+.1f} R")

    if nr_near > 0:
        print(f"\nVerdict: Gold aggressively breaks through the Daily 200 EMA ({nr_near:+.1f} R profit, {pf_near:.2f} PF).")
        print("         Wall Shield MUST REMAIN DISABLED on XAU/USD (Breakout Asset)!")
    else:
        print(f"\nVerdict: Gold bounces hard off the Daily 200 EMA Wall ({nr_near:+.1f} R loss, {pf_near:.2f} PF).")
        print("         Wall Shield SHOULD BE ENABLED on XAU/USD (Reversal Asset)!")

    # =========================================================================
    # 3. CONVICTION BANDS AUDIT (M1 DIRECTIONAL ALIGNMENT)
    # =========================================================================
    print("\n" + "=" * 95)
    print("3. CONVICTION BANDS BREAKDOWN (IN-SAMPLE vs BLIND OOS)")
    print("=" * 95)
    print(f"{'CONVICTION BAND':<25} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10}")
    print("-" * 95)

    bands = [
        ("Adverse (< 0.50)", tdf["m1_conviction"] < 0.50),
        ("Band 1 (0.50 - 0.55)", (tdf["m1_conviction"] >= 0.50) & (tdf["m1_conviction"] < 0.55)),
        ("Band 2 (0.55 - 0.60)", (tdf["m1_conviction"] >= 0.55) & (tdf["m1_conviction"] < 0.60)),
        ("Band 3 (0.60 - 0.65)", (tdf["m1_conviction"] >= 0.60) & (tdf["m1_conviction"] < 0.65)),
        ("Band 4 (0.65 - 0.70)", (tdf["m1_conviction"] >= 0.65) & (tdf["m1_conviction"] < 0.70)),
        ("Band 5 (>= 0.70 Elite)", tdf["m1_conviction"] >= 0.70),
        ("Cumulative P >= 0.50", tdf["m1_conviction"] >= 0.50),
        ("Cumulative P >= 0.55", tdf["m1_conviction"] >= 0.55),
        ("Cumulative P >= 0.60", tdf["m1_conviction"] >= 0.60),
        ("Cumulative P >= 0.65", tdf["m1_conviction"] >= 0.65),
        ("Cumulative P >= 0.70", tdf["m1_conviction"] >= 0.70),
    ]

    for b_name, mask in bands:
        sub_all = tdf[mask]
        sub_oos = tdf[mask & tdf["is_oos"]]
        n_a, wr_a, pf_a, nr_a = calc_stats_block(sub_all)
        n_o, wr_o, pf_o, nr_o = calc_stats_block(sub_oos)
        print(f"{b_name:<25} | {n_a:<7} {wr_a:<6.1f}% {pf_a:<7.2f} {nr_a:<+10.1f} | {n_o:<7} {wr_o:<6.1f}% {pf_o:<7.2f} {nr_o:<+10.1f}")

    # =========================================================================
    # 4. HOURLY BREAKDOWN AUDIT
    # =========================================================================
    print("\n" + "=" * 95)
    print("4. HOURLY PERFORMANCE AUDIT (OOS 2022-2026 | P >= 0.50)")
    print("=" * 95)
    oos_tdf = tdf[tdf["is_oos"] & (tdf["m1_conviction"] >= 0.50)]
    for hr in range(7, 17):
        sub_hr = oos_tdf[oos_tdf["hour"] == hr]
        n_h, wr_h, pf_h, nr_h = calc_stats_block(sub_hr)
        print(f"Hour {hr:02d}:00 UTC: {n_h:<4} trades | WR: {wr_h:<5.1f}% | PF: {pf_h:<5.2f} | Net R: {nr_h:<+8.1f}")

    # =========================================================================
    # 5. YEAR-BY-YEAR PERFORMANCE AUDIT (2014 TO 2026)
    # =========================================================================
    print("\n" + "=" * 95)
    print("5. YEAR-BY-YEAR PERFORMANCE AUDIT (2014-2026 | P >= 0.50)")
    print("=" * 95)
    tdf_p50 = tdf[tdf["m1_conviction"] >= 0.50]
    years = sorted(tdf_p50["year"].unique())
    print(f"{'YEAR':<6} | {'TRADES':<7} {'WIN RATE':<9} {'PROFIT FACTOR':<14} {'NET ALPHA (R)':<14} {'STATUS':<10}")
    print("-" * 75)
    for yr in years:
        sub_yr = tdf_p50[tdf_p50["year"] == yr]
        n_y, wr_y, pf_y, nr_y = calc_stats_block(sub_yr)
        status = "OOS" if yr >= 2022 else "IN-SAMPLE"
        print(f"{yr:<6} | {n_y:<7} {wr_y:<8.1f}% {pf_y:<14.2f} {nr_y:<+14.1f} {status:<10}")

    # =========================================================================
    # 6. VISUAL DASHBOARD
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)

    # Plot 1: Cumulative Equity by Conviction Thresholds
    for thresh, col in [(0.50, "#1f77b4"), (0.55, "#2ca02c"), (0.60, "#ff7f0e"), (0.65, "#d62728"), (0.70, "#9467bd")]:
        sub = tdf[tdf["m1_conviction"] >= thresh].sort_values("entry_time")
        if len(sub) > 0:
            cum = sub["pnl_r"].cumsum()
            axes[0, 0].plot(sub["entry_time"], cum, label=f"P >= {thresh:.2f} ({cum.iloc[-1]:+.1f} R)", lw=1.8, color=col)
    axes[0, 0].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6, label="OOS Split (2022)")
    axes[0, 0].set_title("12-Year Cumulative Net Alpha by M1 Conviction Threshold", fontweight="bold")
    axes[0, 0].set_ylabel("Net Return (R)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8.5)

    # Plot 2: Setups Performance
    for s, col in zip(["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"],
                      ["forestgreen", "crimson", "dodgerblue", "darkorange"]):
        sub = tdf[(tdf["setup"] == s) & (tdf["m1_conviction"] >= 0.50)].sort_values("entry_time")
        if len(sub) > 0:
            cum = sub["pnl_r"].cumsum()
            axes[0, 1].plot(sub["entry_time"], cum, label=f"{s} ({cum.iloc[-1]:+.1f} R)", lw=1.6, color=col)
    axes[0, 1].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6)
    axes[0, 1].set_title("Symmetric Elite 4 Setups Cumulative Equity (12Y, P >= 0.50)", fontweight="bold")
    axes[0, 1].set_ylabel("Net Return (R)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="upper left", fontsize=8.5)

    # Plot 3: Wall Shield Impact
    away_sub = tdf[~tdf["near_wall"] & (tdf["m1_conviction"] >= 0.50)].sort_values("entry_time")
    near_sub = tdf[tdf["near_wall"] & (tdf["m1_conviction"] >= 0.50)].sort_values("entry_time")
    if len(away_sub) > 0:
        cum_away = away_sub["pnl_r"].cumsum()
        axes[1, 0].plot(away_sub["entry_time"], cum_away, label=f"Away from Wall ({cum_away.iloc[-1]:+.1f} R)", color="royalblue", lw=1.8)
    if len(near_sub) > 0:
        cum_near = near_sub["pnl_r"].cumsum()
        axes[1, 0].plot(near_sub["entry_time"], cum_near, label=f"Near D1 200 EMA Wall ({cum_near.iloc[-1]:+.1f} R)", color="crimson", lw=1.8)
    axes[1, 0].set_title("Wall Shield Impact: Near D1 200 EMA vs Away", fontweight="bold")
    axes[1, 0].set_ylabel("Net Return (R)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="upper left", fontsize=8.5)

    # Plot 4: Hourly Net R in Blind OOS
    hr_oos = []
    hr_labels = []
    for hr in range(7, 17):
        sub_hr = oos_tdf[oos_tdf["hour"] == hr]
        hr_oos.append(sub_hr["pnl_r"].sum() if len(sub_hr) > 0 else 0)
        hr_labels.append(f"{hr:02d}h")
    colors = ["forestgreen" if v >= 0 else "crimson" for v in hr_oos]
    axes[1, 1].bar(hr_labels, hr_oos, color=colors, alpha=0.8, edgecolor="black")
    axes[1, 1].axhline(0, color="black", lw=1)
    axes[1, 1].set_title("OOS Hourly Net Alpha Distribution (07:00-16:00 UTC | P >= 0.50)", fontweight="bold")
    axes[1, 1].set_ylabel("Net Alpha (R)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    chart_file = PROJECT_ROOT / "research" / "xauusd_12y_refinements_study.png"
    plt.savefig(chart_file)
    plt.close()
    print(f"\n✓ Saved 12-Year Forensic Visual Dashboard to: {chart_file.name}")

    # Copy to brain artifact directory
    dest_brain = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    if dest_brain.exists():
        shutil.copy(chart_file, dest_brain / chart_file.name)
        print(f"✓ Copied chart to brain directory: {dest_brain / chart_file.name}")

if __name__ == "__main__":
    main()
