"""
EUR/USD 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION (2014-2026)
==============================================================
Simulates 315,084 M15 bars across 12.8 years:
1. Maps all 8 MTF State Transitions (Bull vs Bear Expectancy Matrix)
2. Evaluates the Symmetric Elite 4 Engine:
   - BULL_BULL_BULL (Full Trend Alignment Long)
   - BEAR_BEAR_BEAR (Full Trend Alignment Short)
   - BULL_BULL_BEAR (Shallow H1 Dip Long)
   - BEAR_BEAR_BULL (Bear Trend Hourly Dip Short)
3. Evaluates M1 Microstructure Confirmation (p_m1 matches) and M1-Sniper (p_m1 >= 0.52)
4. Compares In-Sample (2014-2021) vs Out-of-Sample (2022-2026)
5. Generates Year-by-Year breakdown across all 12 years (2014-2026)
6. Saves visual equity curves and performance plots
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
    print("EUR/USD 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION (2014-2026)")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_MTF_5TIER_12Y_models.joblib"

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
    print("\n[Step 1] Computing 5-Tier State Predictions across 315,084 bars...")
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

    # 2. Compute M1 Momentum Probabilities
    print("\n[Step 2] Computing Model 1 (M1) Microstructure Momentum Probabilities...")
    raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
    if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
        raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
    df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")
    print("   ✓ M1 probabilities computed.")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = (df["atr_15"].values * 10000.0)
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values

    # 3. Simulate function
    def simulate_strategy(setup_mode="elite4", m1_mode="none"):
        """
        setup_mode: 'elite4', 'all_8', or specific setup name
        m1_mode: 'none', 'agree', 'sniper_52'
        """
        sl_mult = 2.5; tp_mult = 7.5; max_hold = 80
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit: continue
            hr = hours[i]; dow = dows[i]
            # Session Filter: 07:00 to 17:00 UTC (London + NY overlap, skip 08:00 London Fix churn)
            if not (7 <= hr <= 17) or hr == 8: continue
            # Sunday reopen blackout: skip Sunday before Monday 00:00 UTC
            if dow == 0 and hr < 7: continue
            # Friday auto-liquidation window
            if dow == 4 and hr >= 15: continue

            p_st = prev_states[i]
            c_st = states[i]

            sig = None
            s_name = None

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
                sig = "SELL"; s_name = "BEAR_BULL_BULL"
            # 4. H4 Correction Resumption
            elif p_st == "BULL_BEAR_BULL_BEAR" and c_st == "BULL_BEAR_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BULL"
            elif p_st == "BEAR_BULL_BEAR_BULL" and c_st == "BEAR_BULL_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"

            if sig is None: continue

            # Filter by setup mode
            if setup_mode == "elite4" and s_name not in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]:
                continue
            elif setup_mode not in ["elite4", "all_8"] and s_name != setup_mode:
                continue

            # M1 Filter
            m1_val = p_m1_arr[i]
            if m1_mode == "agree":
                if sig == "BUY" and m1_val < 0.50: continue
                if sig == "SELL" and m1_val > 0.50: continue
            elif m1_mode == "sniper_52":
                if sig == "BUY" and m1_val < 0.52: continue
                if sig == "SELL" and m1_val > 0.48: continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 3.0 else 10.0
            sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
            tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)

            exit_p = None; exit_idx = None
            max_fav_price = entry_p

            for k in range(i + 1, min(i + 1 + max_hold, N)):
                if sig == "BUY" and highs[k] > max_fav_price: max_fav_price = highs[k]
                elif sig == "SELL" and lows[k] < max_fav_price: max_fav_price = lows[k]

                # Friday Auto-Liquidation: 3:45 PM NY Time (19:45 / 20:45 UTC)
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

            mfe_pips = (max_fav_price - entry_p) * 10000.0 if sig == "BUY" else (entry_p - max_fav_price) * 10000.0
            mfe_r = mfe_pips / risk_pips

            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            exit_dt = pd.to_datetime(times[exit_idx], utc=True)
            bars_held = exit_idx - (i + 1)
            is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

            trades.append({
                "entry_time": entry_dt,
                "exit_time": exit_dt,
                "year": entry_dt.year,
                "is_oos": is_oos,
                "setup": s_name,
                "side": sig,
                "pnl_pips": pnl_pips,
                "pnl_r": pnl_r,
                "pnl_dollar": pnl_dollar,
                "is_win": 1 if pnl_r > 0 else 0,
                "bars_held": bars_held,
                "mfe_r": mfe_r,
                "m1_prob": m1_val
            })
            last_exit = exit_idx + 1

        tdf = pd.DataFrame(trades)
        if len(tdf) > 0:
            tdf["cum_dollar"] = tdf["pnl_dollar"].cumsum()
            tdf["equity"] = 10000.0 + tdf["cum_dollar"]
            tdf["peak"] = tdf["equity"].cummax()
            tdf["dd_dollar"] = tdf["equity"] - tdf["peak"]
            tdf["dd_pct"] = (tdf["dd_dollar"] / tdf["peak"]) * 100.0
        return tdf

    print("\n[Step 3] Auditing All 8 MTF State Transitions across 12 Years...")
    print("=" * 95)
    print(f"{'State Transition Setup':<24} | {'Dir':<4} | {'Trades':<7} | {'Win Rate':<9} | {'PF':<6} | {'Net Alpha (R)':<14} | {'Net Dollar ($10k)':<18}")
    print("-" * 95)

    all_setups = [
        ("BULL_BULL_BULL", "BUY"), ("BEAR_BEAR_BEAR", "SELL"),
        ("BULL_BULL_BEAR", "BUY"), ("BEAR_BEAR_BULL", "SELL"),
        ("BULL_BEAR_BEAR", "BUY"), ("BEAR_BULL_BULL", "SELL"),
        ("BULL_BEAR_BULL", "BUY"), ("BEAR_BULL_BEAR", "SELL")
    ]

    for s_name, s_dir in all_setups:
        sub = simulate_strategy(setup_mode=s_name, m1_mode="none")
        if len(sub) == 0: continue
        w = len(sub[sub["is_win"] == 1])
        wr = w / len(sub) * 100.0
        gw = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(sub[sub["pnl_r"] < 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        nr = sub["pnl_r"].sum()
        nd = sub["pnl_dollar"].sum()
        print(f"{s_name:<24} | {s_dir:<4} | {len(sub):<7} | {wr:.1f}%{'':<4} | {pf:.2f}{'':<2} | {nr:+8.1f} R{'':<5} | +${nd:,.2f}")

    print("\n" + "=" * 95)
    print("BENCHMARKING SYMMETRIC ELITE 4: BASELINE VS M1-CONFIRMED VS M1-SNIPER")
    print("=" * 95)

    t_base = simulate_strategy(setup_mode="elite4", m1_mode="none")
    t_agree = simulate_strategy(setup_mode="elite4", m1_mode="agree")
    t_sniper = simulate_strategy(setup_mode="elite4", m1_mode="sniper_52")

    def print_summary(df_trades, label):
        total = len(df_trades)
        wins = df_trades[df_trades["is_win"] == 1]
        losses = df_trades[df_trades["is_win"] == 0]
        wr = len(wins) / total * 100.0
        gw = wins["pnl_r"].sum()
        gl = abs(losses["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        nr = df_trades["pnl_r"].sum()
        npips = df_trades["pnl_pips"].sum()
        nd = df_trades["pnl_dollar"].sum()
        max_dd_pct = abs(df_trades["dd_pct"].min())
        max_dd_dol = abs(df_trades["dd_dollar"].min())

        # IS vs OOS
        is_sub = df_trades[df_trades["is_oos"] == False]
        oos_sub = df_trades[df_trades["is_oos"] == True]
        is_wr = len(is_sub[is_sub["is_win"] == 1]) / len(is_sub) * 100.0 if len(is_sub) > 0 else 0
        is_pf = is_sub[is_sub["pnl_r"] > 0]["pnl_r"].sum() / abs(is_sub[is_sub["pnl_r"] < 0]["pnl_r"].sum()) if len(is_sub) > 0 else 0
        oos_wr = len(oos_sub[oos_sub["is_win"] == 1]) / len(oos_sub) * 100.0 if len(oos_sub) > 0 else 0
        oos_pf = oos_sub[oos_sub["pnl_r"] > 0]["pnl_r"].sum() / abs(oos_sub[oos_sub["pnl_r"] < 0]["pnl_r"].sum()) if len(oos_sub) > 0 else 0

        print(f"\n--------------------------------------------------------")
        print(f"CONFIGURATION: {label}")
        print(f"--------------------------------------------------------")
        print(f"Total 12-Year Trades:    {total:,} (~{total/148:.1f} trades/month)")
        print(f"Wins / Losses:           {len(wins)} / {len(losses)}")
        print(f"Win Rate:                {wr:.2f}%")
        print(f"Profit Factor:           {pf:.2f}")
        print(f"Net Alpha (R):           +{nr:.1f} R")
        print(f"Net Pips:                +{npips:,.1f} pips")
        print(f"Net Profit ($10k base):  +${nd:,.2f} (+{nd/100:.1f}%)")
        print(f"Max Drawdown:            -{max_dd_pct:.2f}% (-${max_dd_dol:,.2f})")
        print(f"In-Sample (2014-2021):   {len(is_sub)} tr | WR: {is_wr:.1f}% | PF: {is_pf:.2f} | Net: +{is_sub['pnl_r'].sum():.1f} R")
        print(f"Blind OOS (2022-2026):   {len(oos_sub)} tr | WR: {oos_wr:.1f}% | PF: {oos_pf:.2f} | Net: +{oos_sub['pnl_r'].sum():.1f} R")

        print("\nBreakdown by Calendar Year:")
        for yr in sorted(df_trades["year"].unique()):
            y_sub = df_trades[df_trades["year"] == yr]
            y_w = len(y_sub[y_sub["is_win"] == 1])
            y_wr = y_w / len(y_sub) * 100.0
            y_gw = y_sub[y_sub["pnl_r"] > 0]["pnl_r"].sum()
            y_gl = abs(y_sub[y_sub["pnl_r"] < 0]["pnl_r"].sum())
            y_pf = y_gw / y_gl if y_gl > 0 else 999.0
            y_nr = y_sub["pnl_r"].sum()
            y_nd = y_sub["pnl_dollar"].sum()
            tag = "[BLIND OOS]" if yr >= 2022 else "[IN-SAMPLE]"
            print(f"  * Year {yr} {tag}: {len(y_sub):3d} tr | WR: {y_wr:5.1f}% | PF: {y_pf:4.2f} | Net: {y_nr:+6.1f} R (+${y_nd:8,.2f})")

    print_summary(t_base, "1. BASELINE SYMMETRIC ELITE 4 (12 YEARS)")
    print_summary(t_agree, "2. M1-CONFIRMED SYMMETRIC ELITE 4 (p_m1 agreement)")
    print_summary(t_sniper, "3. M1-SNIPER SYMMETRIC ELITE 4 (M1 >= 0.52)")

    # Plot Equity Curves
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.plot(t_base["entry_time"], t_base["equity"], label=f"1. Baseline Elite 4 (12Y: {len(t_base)} tr, {len(t_base[t_base['is_win']==1])/len(t_base)*100:.1f}% WR, PF {t_base[t_base['pnl_r']>0]['pnl_r'].sum()/abs(t_base[t_base['pnl_r']<0]['pnl_r'].sum()):.2f}, +${t_base['pnl_dollar'].sum():,.0f})", color="#7f8c8d", lw=1.5, alpha=0.7)
    ax.plot(t_agree["entry_time"], t_agree["equity"], label=f"2. M1-Confirmed Elite 4 (12Y: {len(t_agree)} tr, {len(t_agree[t_agree['is_win']==1])/len(t_agree)*100:.1f}% WR, PF {t_agree[t_agree['pnl_r']>0]['pnl_r'].sum()/abs(t_agree[t_agree['pnl_r']<0]['pnl_r'].sum()):.2f}, +${t_agree['pnl_dollar'].sum():,.0f})", color="#2980b9", lw=2.2)
    ax.plot(t_sniper["entry_time"], t_sniper["equity"], label=f"3. M1-Sniper Elite 4 (12Y: {len(t_sniper)} tr, {len(t_sniper[t_sniper['is_win']==1])/len(t_sniper)*100:.1f}% WR, PF {t_sniper[t_sniper['pnl_r']>0]['pnl_r'].sum()/abs(t_sniper[t_sniper['pnl_r']<0]['pnl_r'].sum()):.2f}, +${t_sniper['pnl_dollar'].sum():,.0f})", color="#27ae60", lw=2.5)

    ax.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="#e74c3c", linestyle="--", lw=2, label="Strict In-Sample (8Y) vs Blind Out-of-Sample (4.8Y) Cutoff")
    ax.set_title("EUR/USD 12-Year 5-Tier Hybrid Portfolio Equity (2014 - 2026): Baseline vs M1-Confirmed vs M1-Sniper", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Account Balance ($ USD on $10,000 Base)", fontsize=11)
    ax.yaxis.set_major_formatter("${x:,.0f}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=11, frameon=True)

    plt.tight_layout()
    out_plot = PROJECT_ROOT / "research" / "eurusd_12y_5tier_equity.png"
    plt.savefig(out_plot, dpi=150)
    print(f"\n✓ Saved 12-Year Equity Comparison Plot to: {out_plot}")

if __name__ == "__main__":
    main()
