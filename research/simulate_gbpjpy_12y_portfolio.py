"""
GBP/JPY 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION & HORIZON AUDIT (2014-2026)
=============================================================================
Simulates 318,054 M15 bars across 12.8 years:
1. Evaluates 5-Tier MTF transitions across the full 12.8-year history.
2. Compares Legacy Wide Targets (2.5x SL / 7.5x TP / 80-bar max hold) vs
   Calibrated Intraday Targets (1.5x SL / 4.5x TP / 32-bar max hold).
3. Tests the Daily 200 EMA Wall Shield (1.0x ATR buffer).
4. Tests Session Windows:
   - Wide (06:00-18:00 UTC)
   - Trimmed (07:00-16:30 UTC)
   - Asian/London Overlap (06:00-12:00 UTC)
   - Asian Full + London (00:00-16:30 UTC)
5. Tests M1 Conviction Gates (Unfiltered vs P>=0.50 vs High P>=0.60 vs Elite P>=0.70).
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
    print("GBP/JPY 12-YEAR 5-TIER HYBRID SIMULATION & CALIBRATION AUDIT (2014-2026)")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features_12y.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "GBPJPY_MTF_5TIER_12Y_models.joblib"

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
    print("\n[Step 1] Computing 5-Tier State Predictions across bars...")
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
    df["p_m1"] = compute_ml_probabilities(raw_m15, "GBPJPY", "M15")
    print("   ✓ M1 probabilities computed.")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    # Pip multiplier for GBPJPY is 100.0
    PIP_MULT = 100.0
    atrs = (df["atr_15"].values * PIP_MULT)
    hours = df["time"].dt.hour.values
    minutes = df["time"].dt.minute.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values
    dist_d1_200_arr = df["dist_d1_ema200_atr"].values

    def run_backtest(
        sl_mult=1.5,
        tp_mult=4.5,
        max_hold=32,
        m1_min=0.0,
        wall_shield=False,
        session_mode="trimmed",  # "wide" (06-18), "trimmed" (07-16.5), "overlap" (06-12), "asian_london" (00-16.5)
        setups=["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]
    ):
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
            if session_mode == "wide":
                if not (6.0 <= t_dec <= 18.0):
                    continue
            elif session_mode == "trimmed":
                if not (7.0 <= t_dec <= 16.5):
                    continue
            elif session_mode == "overlap":
                if not (6.0 <= t_dec <= 12.0):
                    continue
            elif session_mode == "asian_london":
                if not (0.0 <= t_dec <= 16.5):
                    continue

            # Sunday reopen blackout: skip Sunday before Monday 00:00 UTC
            if dow == 6 or (dow == 0 and hr < 0):
                continue
            # Friday auto-liquidation window (no entries after 15:00 UTC)
            if dow == 4 and hr >= 15:
                continue

            p_st = prev_states[i]
            c_st = states[i]

            sig = None
            s_name = None

            # Transitions
            # Elite 4 Setups
            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"
            # Secondary Setups
            elif p_st == "BULL_BEAR_BEAR_BEAR" and c_st == "BULL_BEAR_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BEAR"
            elif p_st == "BEAR_BULL_BULL_BULL" and c_st == "BEAR_BULL_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"
            elif p_st == "BULL_BEAR_BULL_BEAR" and c_st == "BULL_BEAR_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BULL"
            elif p_st == "BEAR_BULL_BEAR_BULL" and c_st == "BEAR_BULL_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"

            if sig is None or s_name not in setups:
                continue

            # M1 Filter
            m1_val = p_m1_arr[i]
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
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_p = entry_p - (sl_mult * atr_p / PIP_MULT) if sig == "BUY" else entry_p + (sl_mult * atr_p / PIP_MULT)
            tp_p = entry_p + (tp_mult * atr_p / PIP_MULT) if sig == "BUY" else entry_p - (tp_mult * atr_p / PIP_MULT)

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

            pnl_pips = (exit_p - entry_p) * PIP_MULT if sig == "BUY" else (entry_p - exit_p) * PIP_MULT
            risk_pips = sl_mult * atr_p
            pnl_r = pnl_pips / risk_pips
            mfe_pips = (max_fav_p - entry_p) * PIP_MULT if sig == "BUY" else (entry_p - max_fav_p) * PIP_MULT
            mfe_r = mfe_pips / risk_pips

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
                "pnl_pips": pnl_pips,
                "pnl_r": pnl_r,
                "is_win": 1 if pnl_r > 0 else 0,
                "bars_held": exit_idx - (i + 1),
                "mfe_r": mfe_r,
                "m1_prob": m1_val,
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
    # MATRIX TESTING
    # =========================================================================
    configs = [
        # Targets comparison
        ("1. Legacy Wide (2.5x/7.5x/80b, Wide Sess, Unfiltered)",
         dict(sl_mult=2.5, tp_mult=7.5, max_hold=80, m1_min=0.0, wall_shield=False, session_mode="wide")),
        ("2. Calibrated Base (1.5x/4.5x/32b, Wide Sess, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_mode="wide")),
        
        # Session Windows
        ("3. Calibrated (1.5x/4.5x, Trimmed 07-16:30, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_mode="trimmed")),
        ("4. Calibrated (1.5x/4.5x, Asian/London Overlap 06-12, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_mode="overlap")),
        ("5. Calibrated (1.5x/4.5x, Asian+London 00-16:30, Unfiltered)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.0, wall_shield=False, session_mode="asian_london")),

        # M1 Conviction Gates (on Trimmed session)
        ("6. Calibrated (Trimmed 07-16:30, M1 P >= 0.50)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=False, session_mode="trimmed")),
        ("7. Calibrated (Trimmed 07-16:30, High M1 P >= 0.60)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=False, session_mode="trimmed")),
        ("8. Calibrated (Trimmed 07-16:30, Elite M1 P >= 0.70)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.70, wall_shield=False, session_mode="trimmed")),

        # Daily 200 EMA Wall Shield
        ("9. Calibrated (Trimmed 07-16:30, M1 P >= 0.50 + Wall Shield ON)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=True, session_mode="trimmed")),
        ("10. Calibrated (Trimmed 07-16:30, High M1 P >= 0.60 + Wall Shield ON)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.60, wall_shield=True, session_mode="trimmed")),

        # Setup Variations
        ("11. Calibrated (Trimmed 07-16:30, M1 P >= 0.50, All 8 Setups)",
         dict(sl_mult=1.5, tp_mult=4.5, max_hold=32, m1_min=0.50, wall_shield=False, session_mode="trimmed",
              setups=["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL",
                      "BULL_BEAR_BEAR", "BEAR_BULL_BEAR", "BULL_BEAR_BULL", "BEAR_BULL_BEAR"])),
    ]

    print("\n" + "=" * 115)
    print(f"{'CONFIGURATION':<55} | {'12Y TR':<6} {'12Y WR':<6} {'12Y PF':<6} {'12Y R':<8} {'12Y DD':<6} | {'OOS TR':<6} {'OOS WR':<6} {'OOS PF':<6} {'OOS R':<8} {'OOS DD':<6}")
    print("=" * 115)

    results = {}
    trade_dfs = {}

    for name, params in configs:
        tdf = run_backtest(**params)
        trade_dfs[name] = tdf

        m_all = calc_metrics(tdf)
        m_oos = calc_metrics(tdf[tdf["is_oos"]])

        results[name] = {"all": m_all, "oos": m_oos}

        print(f"{name:<55} | {m_all['trades']:<6} {m_all['wr']:<5.1f}% {m_all['pf']:<6.2f} {m_all['net_r']:<+8.1f} {m_all['max_dd_r']:<6.1f} | "
              f"{m_oos['trades']:<6} {m_oos['wr']:<5.1f}% {m_oos['pf']:<6.2f} {m_oos['net_r']:<+8.1f} {m_oos['max_dd_r']:<6.1f}")

    # =========================================================================
    # YEAR-BY-YEAR BREAKDOWN (Best Configuration)
    # =========================================================================
    # We will pick the top performer on OOS and full 12Y
    best_name = "6. Calibrated (Trimmed 07-16:30, M1 P >= 0.50)"
    best_tdf = trade_dfs[best_name]

    print("\n" + "=" * 80)
    print(f"YEAR-BY-YEAR PERFORMANCE AUDIT: {best_name}")
    print("=" * 80)
    print(f"{'YEAR':<6} | {'TRADES':<8} | {'WIN RATE':<10} | {'PROFIT FACTOR':<14} | {'NET ALPHA (R)':<14} | {'MAX DD (R)':<10}")
    print("-" * 80)

    for yr in sorted(best_tdf["year"].unique()):
        sub_yr = best_tdf[best_tdf["year"] == yr]
        m_yr = calc_metrics(sub_yr)
        tag = " (OOS)" if yr >= 2022 else " (IS)"
        print(f"{str(yr) + tag:<10} | {m_yr['trades']:<8} | {m_yr['wr']:<9.1f}% | {m_yr['pf']:<14.2f} | {m_yr['net_r']:<+14.1f} | {m_yr['max_dd_r']:<10.1f}")

    # =========================================================================
    # PLOT EQUITY CURVES
    # =========================================================================
    print("\nGenerating comparative equity curves...")
    plt.figure(figsize=(14, 8), dpi=150)

    plot_keys = [
        ("1. Legacy Wide (2.5x/7.5x/80b, Wide Sess, Unfiltered)", "gray", "--", 1.2),
        ("2. Calibrated Base (1.5x/4.5x/32b, Wide Sess, Unfiltered)", "deepskyblue", ":", 1.2),
        ("3. Calibrated (1.5x/4.5x, Trimmed 07-16:30, Unfiltered)", "steelblue", "-", 1.4),
        ("6. Calibrated (Trimmed 07-16:30, M1 P >= 0.50)", "forestgreen", "-", 2.0),
        ("7. Calibrated (Trimmed 07-16:30, High M1 P >= 0.60)", "navy", "-", 2.0),
        ("9. Calibrated (Trimmed 07-16:30, M1 P >= 0.50 + Wall Shield ON)", "crimson", "-.", 1.5),
    ]

    for k, color, ls, lw in plot_keys:
        if k in trade_dfs and len(trade_dfs[k]) > 0:
            df_k = trade_dfs[k].sort_values("entry_time").copy()
            df_k["cum_r"] = df_k["pnl_r"].cumsum()
            lbl = f"{k.split('(')[0].strip()} ({df_k['cum_r'].iloc[-1]:+.1f} R)"
            plt.plot(df_k["entry_time"], df_k["cum_r"], label=lbl, color=color, linestyle=ls, linewidth=lw)

    plt.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="black", linestyle="--", alpha=0.7, label="2022 Blind OOS Cutoff")
    plt.title("GBP/JPY 12-Year 5-Tier Hybrid System: Multi-Decade Strategy Evolution (2014-2026)", fontsize=13, fontweight="bold")
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Cumulative Net Return (R)", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()

    out_png = PROJECT_ROOT / "research" / "gbpjpy_12y_5tier_equity.png"
    plt.savefig(out_png)
    plt.close()
    print(f"✓ Saved comparative equity curves to: {out_png}")

if __name__ == "__main__":
    main()
