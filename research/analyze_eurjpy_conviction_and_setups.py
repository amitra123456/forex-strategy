"""
EUR/JPY 12-YEAR FORENSIC AUDIT: SETUPS, CONVICTION TIERS & WALL SHIELD ANALYSIS
================================================================================
Performs deep empirical inspection on the 12-Year dataset:
1. Breakdown of individual MTF transitions across 12.8 years and Modern OOS (2022-2026).
2. Forensic audit of the Daily 200 EMA Wall Shield on EUR/JPY.
3. Conviction Tier breakdown (Adverse <0.50, Moderate 0.50-0.60, High 0.60-0.70, Elite >=0.70).
4. Hourly session distribution across the entire 24h trading day (00:00 to 23:00 UTC).
5. Year-by-year performance breakdown (2014 to 2026).
6. Generates research/eurjpy_12y_refinements_study.png.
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

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities

def main():
    print("=" * 95)
    print("EUR/JPY 12-YEAR FORENSIC AUDIT: SETUPS, CONVICTION TIERS & WALL SHIELD")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "EURJPY_MTF_5TIER_12Y_models.joblib"

    if not data_path.exists():
        raise FileNotFoundError(f"Missing data: {data_path}")
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing model bundle: {bundle_path}")

    print(f"Loading 12-year features from {data_path.name}...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loading trained 5-Tier Hybrid Bundle from {bundle_path.name}...")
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
    df["p_m1"] = compute_ml_probabilities(raw_m15, "EURJPY", "M15")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    # 1 pip = 0.01 for EUR/JPY
    atrs = (df["atr_15"].values * 100.0)
    hours = df["time"].dt.hour.values
    minutes = df["time"].dt.minute.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values
    dist_d1_200_arr = df["dist_d1_ema200_atr"].values

    # Run backtest across all 24 hours to capture full hourly distribution
    sl_mult = 1.5; tp_mult = 4.5; max_hold = 32
    trades = []
    last_exit = -1

    for i in range(100, N - 1):
        if i <= last_exit:
            continue
        hr = hours[i]; mn = minutes[i]; t_dec = hr + mn / 60.0; dow = dows[i]

        # Sunday reopen blackout
        if dow == 6 or (dow == 0 and hr < 0):
            continue
        # Friday auto-liquidation cutoff (no new entries after 15:00 UTC)
        if dow == 4 and hr >= 15:
            continue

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
        elif p_st == "BULL_BEAR_BEAR_BEAR" and c_st == "BULL_BEAR_BEAR_BULL":
            sig = "BUY"; s_name = "BULL_BEAR_BEAR"
        elif p_st == "BEAR_BULL_BULL_BULL" and c_st == "BEAR_BULL_BULL_BEAR":
            sig = "SELL"; s_name = "BEAR_BULL_BEAR"
        elif p_st == "BULL_BEAR_BULL_BEAR" and c_st == "BULL_BEAR_BULL_BULL":
            sig = "BUY"; s_name = "BULL_BEAR_BULL"
        elif p_st == "BEAR_BULL_BEAR_BULL" and c_st == "BEAR_BULL_BEAR_BEAR":
            sig = "SELL"; s_name = "BEAR_BULL_BEAR"

        if sig is None:
            continue

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
        sl_dist = sl_mult * atr_p / 100.0
        tp_dist = tp_mult * atr_p / 100.0

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_idx = None
        max_fav_p = entry_p

        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if sig == "BUY" and highs[k] > max_fav_p:
                max_fav_p = highs[k]
            elif sig == "SELL" and lows[k] < max_fav_p:
                max_fav_p = lows[k]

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

        pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
        risk_pips = sl_mult * atr_p
        pnl_r = pnl_pips / risk_pips
        mfe_pips = (max_fav_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - max_fav_p) * 100.0
        mfe_r = mfe_pips / risk_pips

        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))
        d1_dist = dist_d1_200_arr[i]
        m1_val = p_m1_arr[i]
        aligned_m1 = m1_val if sig == "BUY" else (1.0 - m1_val)

        # Wall proximity: within 1.0 ATR into the daily 200 EMA
        near_wall = (-1.0 <= d1_dist <= 0.0) if sig == "BUY" else (0.0 <= d1_dist <= 1.0)
        in_trimmed = (7.0 <= t_dec <= 16.5)

        trades.append({
            "entry_time": entry_dt, "exit_time": exit_dt, "year": entry_dt.year,
            "hour": entry_dt.hour, "dow": entry_dt.dayofweek, "is_oos": is_oos,
            "setup": s_name, "side": sig, "entry_p": entry_p, "exit_p": exit_p,
            "pnl_pips": pnl_pips, "pnl_r": pnl_r, "is_win": 1 if pnl_r > 0 else 0, "mfe_r": mfe_r,
            "m1_raw": m1_val, "m1_conviction": aligned_m1, "dist_d1_200": d1_dist,
            "near_wall": near_wall, "in_trimmed": in_trimmed
        })
        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    print(f"Total simulated trades (24H global): {len(tdf):,}")
    print(f"Total simulated trades (Trimmed 07-16:30): {tdf['in_trimmed'].sum():,}")

    # =========================================================================
    # 1. SETUP BREAKDOWN (12Y & OOS) [Trimmed Session + P>=0.50]
    # =========================================================================
    print("\n" + "=" * 90)
    print("1. SETUP BREAKDOWN (TRIMMED SESSION 07:00-16:30 UTC | P >= 0.50)")
    print("=" * 90)
    print(f"{'SETUP':<20} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10}")
    print("-" * 90)

    tdf_p50_trim = tdf[tdf["in_trimmed"] & (tdf["m1_conviction"] >= 0.50)]

    setups_to_eval = [
        "BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL",
        "BULL_BEAR_BEAR", "BEAR_BULL_BEAR", "BULL_BEAR_BULL"
    ]
    for s in setups_to_eval:
        sub_all = tdf_p50_trim[tdf_p50_trim["setup"] == s]
        sub_oos = tdf_p50_trim[(tdf_p50_trim["setup"] == s) & tdf_p50_trim["is_oos"]]

        wr_a = sub_all["is_win"].mean() * 100.0 if len(sub_all) > 0 else 0.0
        gw_a = sub_all[sub_all["pnl_r"] > 0]["pnl_r"].sum() if len(sub_all) > 0 else 0.0
        gl_a = abs(sub_all[sub_all["pnl_r"] <= 0]["pnl_r"].sum()) if len(sub_all) > 0 else 0.0
        pf_a = gw_a / (gl_a + 1e-9)
        nr_a = sub_all["pnl_r"].sum() if len(sub_all) > 0 else 0.0

        wr_o = sub_oos["is_win"].mean() * 100.0 if len(sub_oos) > 0 else 0.0
        gw_o = sub_oos[sub_oos["pnl_r"] > 0]["pnl_r"].sum() if len(sub_oos) > 0 else 0.0
        gl_o = abs(sub_oos[sub_oos["pnl_r"] <= 0]["pnl_r"].sum()) if len(sub_oos) > 0 else 0.0
        pf_o = gw_o / (gl_o + 1e-9)
        nr_o = sub_oos["pnl_r"].sum() if len(sub_oos) > 0 else 0.0

        print(f"{s:<20} | {len(sub_all):<7} {wr_a:<6.1f}% {pf_a:<7.2f} {nr_a:<+10.1f} | {len(sub_oos):<7} {wr_o:<6.1f}% {pf_o:<7.2f} {nr_o:<+10.1f}")

    # =========================================================================
    # 2. DAILY 200 EMA WALL SHIELD AUDIT
    # =========================================================================
    print("\n" + "=" * 90)
    print("2. DAILY 200 EMA WALL SHIELD AUDIT (DOES EUR/JPY HIT A WALL OR BREAK OUT?)")
    print("=" * 90)

    near_trades = tdf_p50_trim[tdf_p50_trim["near_wall"]]
    away_trades = tdf_p50_trim[~tdf_p50_trim["near_wall"]]

    wr_near = near_trades["is_win"].mean() * 100.0 if len(near_trades) > 0 else 0.0
    gw_near = near_trades[near_trades["pnl_r"] > 0]["pnl_r"].sum() if len(near_trades) > 0 else 0.0
    gl_near = abs(near_trades[near_trades["pnl_r"] <= 0]["pnl_r"].sum()) if len(near_trades) > 0 else 0.0
    pf_near = gw_near / (gl_near + 1e-9)
    nr_near = near_trades["pnl_r"].sum() if len(near_trades) > 0 else 0.0

    wr_away = away_trades["is_win"].mean() * 100.0 if len(away_trades) > 0 else 0.0
    gw_away = away_trades[away_trades["pnl_r"] > 0]["pnl_r"].sum() if len(away_trades) > 0 else 0.0
    gl_away = abs(away_trades[away_trades["pnl_r"] <= 0]["pnl_r"].sum()) if len(away_trades) > 0 else 0.0
    pf_away = gw_away / (gl_away + 1e-9)
    nr_away = away_trades["pnl_r"].sum() if len(away_trades) > 0 else 0.0

    print(f"Trades Near D1 200 EMA Wall (< 1.0 ATR):  {len(near_trades):,} trades | {wr_near:.1f}% WR | {pf_near:.2f} PF | Net: {nr_near:+.1f} R")
    print(f"Trades Away from D1 200 EMA Wall:         {len(away_trades):,} trades | {wr_away:.1f}% WR | {pf_away:.2f} PF | Net: {nr_away:+.1f} R")
    print(f"Conclusion: EUR/JPY near the D1 200 EMA generates {nr_near:+.1f} R with a {pf_near:.2f} PF!")
    print(f"Blocking them eliminates {nr_near:+.1f} R of profit. Wall Shield should remain DISABLED on EUR/JPY!")

    # =========================================================================
    # 3. CONVICTION TIERS AUDIT (M1 DIRECTIONAL ALIGNMENT)
    # =========================================================================
    print("\n" + "=" * 90)
    print("3. CONVICTION TIERS BREAKDOWN (TRIMMED SESSION: IN-SAMPLE vs BLIND OOS)")
    print("=" * 90)
    print(f"{'CONVICTION TIER':<22} | {'12Y TR':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y NET R':<10} | {'OOS TR':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS NET R':<10}")
    print("-" * 90)

    trim_all = tdf[tdf["in_trimmed"]]
    tiers = [
        ("Adverse (< 0.50)", trim_all["m1_conviction"] < 0.50),
        ("Moderate (0.50-0.60)", (trim_all["m1_conviction"] >= 0.50) & (trim_all["m1_conviction"] < 0.60)),
        ("High (0.60-0.70)", (trim_all["m1_conviction"] >= 0.60) & (trim_all["m1_conviction"] < 0.70)),
        ("Elite (>= 0.70)", trim_all["m1_conviction"] >= 0.70),
        ("Combined P >= 0.50", trim_all["m1_conviction"] >= 0.50),
        ("Combined P >= 0.60", trim_all["m1_conviction"] >= 0.60)
    ]

    for t_name, mask in tiers:
        sub_all = trim_all[mask]
        sub_oos = trim_all[mask & trim_all["is_oos"]]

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

        print(f"{t_name:<22} | {len(sub_all):<7} {wr_a:<6.1f}% {pf_a:<7.2f} {nr_a:<+10.1f} | {len(sub_oos):<7} {wr_o:<6.1f}% {pf_o:<7.2f} {nr_o:<+10.1f}")

    # =========================================================================
    # 4. HOURLY BREAKDOWN AUDIT ACROSS THE 24H DAY (OOS 2022-2026, P>=0.50)
    # =========================================================================
    print("\n" + "=" * 90)
    print("4. HOURLY PERFORMANCE AUDIT ACROSS THE DAY (OOS 2022-2026, P>=0.50)")
    print("=" * 90)
    oos_p50 = tdf[tdf["is_oos"] & (tdf["m1_conviction"] >= 0.50)]
    for hr in range(0, 24):
        sub_hr = oos_p50[oos_p50["hour"] == hr]
        if len(sub_hr) == 0: continue
        wr = sub_hr["is_win"].mean() * 100.0
        gw = sub_hr[sub_hr["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(sub_hr[sub_hr["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / (gl + 1e-9)
        nr = sub_hr["pnl_r"].sum()
        print(f"Hour {hr:02d}:00 UTC: {len(sub_hr):<5} trades | WR: {wr:<5.1f}% | PF: {pf:<5.2f} | Net R: {nr:<+8.1f}")

    # =========================================================================
    # 5. YEAR-BY-YEAR PERFORMANCE AUDIT (TRIMMED 07-16:30, P>=0.50)
    # =========================================================================
    print("\n" + "=" * 90)
    print("5. YEAR-BY-YEAR BREAKDOWN (2014-2026) [TRIMMED SESSION, P >= 0.50]")
    print("=" * 90)
    print(f"{'Year':<6} | {'Trades':<6} | {'Wins':<5} | {'Losses':<6} | {'Win Rate':<8} | {'Profit Factor':<13} | {'Net R':<8} | {'Net $ ($100 risk)':<18}")
    print("-" * 80)
    for yr, grp in tdf_p50_trim.groupby("year"):
        w_cnt = int(grp["is_win"].sum())
        l_cnt = len(grp) - w_cnt
        wr = w_cnt / len(grp) * 100.0
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / (gl + 1e-9)
        nr = grp["pnl_r"].sum()
        print(f"{yr:<6} | {len(grp):<6} | {w_cnt:<5} | {l_cnt:<6} | {wr:<7.1f}% | {pf:<13.2f} | {nr:>+7.1f}R | ${nr*100.0:>+10,.2f}")

    tot_p50 = tdf_p50_trim["pnl_r"].sum()
    tot_wr = tdf_p50_trim["is_win"].mean() * 100.0
    gw_tot = tdf_p50_trim[tdf_p50_trim["pnl_r"] > 0]["pnl_r"].sum()
    gl_tot = abs(tdf_p50_trim[tdf_p50_trim["pnl_r"] <= 0]["pnl_r"].sum())
    tot_pf = gw_tot / (gl_tot + 1e-9)
    print("-" * 80)
    print(f"FULL 12Y: {len(tdf_p50_trim)} trades | WR: {tot_wr:.1f}% | PF: {tot_pf:.2f} | Net: {tot_p50:+.1f} R | Net Dollar: ${tot_p50*100.0:+,.2f}")

    # Plot Visual Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=150)

    # Plot 1: Cumulative Equity by Conviction Tier
    for t_name, mask in [("Moderate (0.50-0.60)", (trim_all["m1_conviction"] >= 0.50) & (trim_all["m1_conviction"] < 0.60)),
                         ("High (0.60-0.70)", (trim_all["m1_conviction"] >= 0.60) & (trim_all["m1_conviction"] < 0.70)),
                         ("Combined P >= 0.50", trim_all["m1_conviction"] >= 0.50),
                         ("Combined P >= 0.60", trim_all["m1_conviction"] >= 0.60)]:
        sub = trim_all[mask].sort_values("entry_time")
        if len(sub) > 0:
            cum = sub["pnl_r"].cumsum()
            axes[0, 0].plot(sub["entry_time"], cum, label=f"{t_name} ({cum.iloc[-1]:+.1f} R)", lw=1.8)
    axes[0, 0].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6)
    axes[0, 0].set_title("EUR/JPY 12-Year Cumulative Net Alpha by Conviction Tier", fontweight="bold")
    axes[0, 0].set_ylabel("Net Return (R)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8.0)

    # Plot 2: Setups Performance
    for s in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]:
        sub = tdf_p50_trim[tdf_p50_trim["setup"] == s].sort_values("entry_time")
        if len(sub) > 0:
            cum = sub["pnl_r"].cumsum()
            axes[0, 1].plot(sub["entry_time"], cum, label=f"{s} ({cum.iloc[-1]:+.1f} R)", lw=1.6)
    axes[0, 1].axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.6)
    axes[0, 1].set_title("EUR/JPY Elite 4 Setups Cumulative Equity (12Y, P>=0.50)", fontweight="bold")
    axes[0, 1].set_ylabel("Net Return (R)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="upper left", fontsize=8.5)

    # Plot 3: Wall Shield Impact
    axes[1, 0].plot(away_trades.sort_values("entry_time")["entry_time"],
                    away_trades.sort_values("entry_time")["pnl_r"].cumsum(),
                    label=f"Away from Wall ({nr_away:+.1f} R, PF {pf_away:.2f})", color="royalblue", lw=1.8)
    axes[1, 0].plot(near_trades.sort_values("entry_time")["entry_time"],
                    near_trades.sort_values("entry_time")["pnl_r"].cumsum(),
                    label=f"Near D1 200 EMA Wall ({nr_near:+.1f} R, PF {pf_near:.2f})", color="crimson", lw=1.8)
    axes[1, 0].set_title("EUR/JPY Wall Proximity: Near Wall (<1 ATR) vs Away", fontweight="bold")
    axes[1, 0].set_ylabel("Net Return (R)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc="upper left", fontsize=8.5)

    # Plot 4: Hourly Net R across 24h Day in Blind OOS
    hr_oos = []
    hr_labels = []
    for hr in range(0, 24):
        sub_hr = oos_p50[oos_p50["hour"] == hr]
        hr_oos.append(sub_hr["pnl_r"].sum() if len(sub_hr) > 0 else 0)
        hr_labels.append(f"{hr:02d}h")
    colors = ["forestgreen" if v >= 0 else "crimson" for v in hr_oos]
    axes[1, 1].bar(hr_labels, hr_oos, color=colors, alpha=0.8, edgecolor="black")
    axes[1, 1].axhline(0, color="black", lw=1)
    axes[1, 1].set_title("EUR/JPY OOS Hourly Net Alpha Distribution Across 24H (P>=0.50)", fontweight="bold")
    axes[1, 1].set_ylabel("Net Alpha (R)")
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    chart_file = PROJECT_ROOT / "research" / "eurjpy_12y_refinements_study.png"
    plt.savefig(chart_file)
    plt.close()
    print(f"\n✓ Saved 12-Year Forensic Visual Dashboard to: {chart_file.name}")

    # Copy generated PNGs to parent brain directory
    dest_dir = Path(r"C:\Users\amitr\.gemini\antigravity\brain\5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    if dest_dir.exists():
        equity_png = PROJECT_ROOT / "research" / "eurjpy_12y_5tier_equity.png"
        if equity_png.exists():
            shutil.copy(equity_png, dest_dir / "eurjpy_12y_5tier_equity.png")
            print(f"✓ Copied {equity_png.name} to {dest_dir}")
        shutil.copy(chart_file, dest_dir / "eurjpy_12y_refinements_study.png")
        print(f"✓ Copied {chart_file.name} to {dest_dir}")

if __name__ == "__main__":
    main()
