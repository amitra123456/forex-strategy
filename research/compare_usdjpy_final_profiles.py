"""
USD/JPY 12-YEAR 5-TIER HYBRID: FINAL PROFILE COMPARISON
======================================================
Compares top candidate operational profiles across 2014-2026.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "USDJPY_MTF_5TIER_12Y_models.joblib"

    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(bundle_path)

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

    raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
    if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
        raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
    df["p_m1"] = compute_ml_probabilities(raw_m15, "USDJPY", "M15")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = (df["atr_15"].values * 100.0)
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values

    def run_simulation(setups_list, m1_thresh, hr_start, hr_end, sl_mult=1.5, tp_mult=4.5, max_hold=32):
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit: continue
            hr = hours[i]; dow = dows[i]

            if not (hr_start <= hr <= hr_end): continue
            if dow == 6: continue
            if dow == 0 and hr < 0: continue
            if dow == 4 and hr >= 15: continue

            p_st = prev_states[i]
            c_st = states[i]

            sig = None; s_name = None

            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"

            if sig is None or s_name not in setups_list: continue

            m1_val = p_m1_arr[i]
            if sig == "BUY" and m1_val < m1_thresh: continue
            if sig == "SELL" and m1_val > (1.0 - m1_thresh): continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_dist = sl_mult * atr_p / 100.0
            tp_dist = tp_mult * atr_p / 100.0

            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

            exit_p = None; exit_idx = None
            max_fav_price = entry_p

            for k in range(i + 1, min(i + 1 + max_hold, N)):
                if sig == "BUY" and highs[k] > max_fav_price: max_fav_price = highs[k]
                elif sig == "SELL" and lows[k] < max_fav_price: max_fav_price = lows[k]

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
            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

            trades.append({
                "entry_time": entry_dt,
                "year": entry_dt.year,
                "is_oos": is_oos,
                "setup": s_name,
                "side": sig,
                "pnl_r": pnl_r,
                "is_win": 1 if pnl_r > 0 else 0,
                "pnl_pips": pnl_pips
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        return tdf

    def stats(tdf):
        n = len(tdf)
        w = tdf[tdf["pnl_r"] > 0]
        l = tdf[tdf["pnl_r"] <= 0]
        wr = len(w) / n if n > 0 else 0
        pf = (w["pnl_r"].sum() / abs(l["pnl_r"].sum())) if len(l) > 0 else 999.0
        net_r = tdf["pnl_r"].sum()
        cum = tdf["pnl_r"].cumsum()
        dd = (cum.cummax() - cum).max()
        return {"trades": n, "wr": wr, "pf": pf, "net_r": net_r, "dd": dd}

    elite4 = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]
    elite3 = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BEAR_BEAR_BULL"]

    profiles = [
        ("Profile A: Symmetric Elite 4 (London/NY 07-17, M1>=0.50)", elite4, 0.50, 7, 17),
        ("Profile B: Symmetric Elite 4 (London/NY 07-17, M1>=0.52)", elite4, 0.52, 7, 17),
        ("Profile C: Asymmetric Elite 3 (London/NY 07-17, M1>=0.52)", elite3, 0.52, 7, 17),
        ("Profile D: Extended Global (Tokyo+Lon+NY 01-18, Elite 4, M1>=0.52)", elite4, 0.52, 1, 18),
        ("Profile E: Extended Global (Tokyo+Lon+NY 01-18, Elite 3, M1>=0.52)", elite3, 0.52, 1, 18),
    ]

    print("=" * 115)
    print(f"{'Profile Name':<42} | {'12Y Trd':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y Net R':<10} {'Max DD':<8} | {'OOS Trd':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS Net R':<10}")
    print("-" * 115)

    profile_dfs = {}
    for name, s_list, m1_t, h_s, h_e in profiles:
        tdf = run_simulation(s_list, m1_t, h_s, h_e)
        profile_dfs[name] = tdf
        tot = stats(tdf)
        oos = stats(tdf[tdf["is_oos"]])
        print(f"{name:<42} | {tot['trades']:<7} {tot['wr']:<7.1%} {tot['pf']:<7.2f} {tot['net_r']:<+10.1f} {tot['dd']:<8.1f} | {oos['trades']:<7} {oos['wr']:<7.1%} {oos['pf']:<7.2f} {oos['net_r']:<+10.1f}")

    # Generate comparative plot
    artifact_dir = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, (name, _, _, _, _) in enumerate(profiles):
        tdf = profile_dfs[name].copy()
        tdf["cum_r"] = tdf["pnl_r"].cumsum()
        tot = stats(tdf)
        ax.plot(tdf["entry_time"], tdf["cum_r"], label=f"{name.split(':')[1].strip()} (+{tot['net_r']:.1f}R, PF {tot['pf']:.2f})", lw=2, color=colors[i])

    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="grey", linestyle="--", label="Blind OOS Split (2022)")
    ax.set_title("USD/JPY 12-Year 5-Tier Hybrid: Operational Profiles Benchmark (2014-2026)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative Net Return (R Multiples)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10)
    plt.tight_layout()

    comp_plot_path = artifact_dir / "usdjpy_12y_profiles_comparison.png"
    plt.savefig(comp_plot_path, dpi=200)
    plt.close()
    print(f"\n✓ Comparison plot saved to {comp_plot_path}")

    # Print Annual Table for Profile C (Elite 3, 07-17, M1>=0.52)
    print("\n" + "=" * 90)
    print("DETAILED ANNUAL BREAKDOWN: PROFILE C (Asymmetric Elite 3, London/NY, M1 >= 0.52)")
    print("=" * 90)
    tdf_c = profile_dfs["Profile C: Asymmetric Elite 3 (London/NY 07-17, M1>=0.52)"]
    print(f"{'Year':<6} | {'Trades':<6} | {'Wins':<5} | {'Losses':<6} | {'Win Rate':<8} | {'Profit Factor':<13} | {'Net R':<8} | {'Net Dollar ($100 risk)'}")
    print("-" * 90)
    for yr, grp in tdf_c.groupby("year"):
        s = stats(grp)
        w = int(grp["is_win"].sum())
        l = len(grp) - w
        d = s["net_r"] * 100.0
        print(f"{yr:<6} | {s['trades']:<6} | {w:<5} | {l:<6} | {s['wr']:<8.1%} | {s['pf']:<13.2f} | {s['net_r']:>+7.1f}R | ${d:>+10,.2f}")
    tot_c = stats(tdf_c)
    is_c = stats(tdf_c[~tdf_c["is_oos"]])
    oos_c = stats(tdf_c[tdf_c["is_oos"]])
    print("-" * 90)
    print(f"IN-SAMPLE (2014-2021):  {is_c['trades']} trades | WR: {is_c['wr']:.1%} | PF: {is_c['pf']:.2f} | Net: {is_c['net_r']:+.1f} R | Max DD: {is_c['dd']:.1f} R")
    print(f"BLIND OOS (2022-2026):  {oos_c['trades']} trades | WR: {oos_c['wr']:.1%} | PF: {oos_c['pf']:.2f} | Net: {oos_c['net_r']:+.1f} R | Max DD: {oos_c['dd']:.1f} R")
    print(f"FULL 12Y (2014-2026):   {tot_c['trades']} trades | WR: {tot_c['wr']:.1%} | PF: {tot_c['pf']:.2f} | Net: {tot_c['net_r']:+.1f} R | Max DD: {tot_c['dd']:.1f} R")

if __name__ == "__main__":
    main()
