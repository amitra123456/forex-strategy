"""
USD/JPY BLIND OUT-OF-SAMPLE (2022-2026) LOSS FORENSICS AUDIT
============================================================
Runs the deep loss forensics specifically on the 4.8-year Blind OOS period:
2022-01-01 to 2026-10-05 (~118,000 M15 bars, 497 total trades, 216 losers).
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
    print("=" * 95)
    print("USD/JPY BLIND OUT-OF-SAMPLE (2022-2026) LOSS FORENSICS AUDIT")
    print("=" * 95)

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

    atr_ratio_arr = df["atr_ratio"].values
    rsi14_arr = df["rsi_14"].values
    h1_rsi14_arr = df["h1_rsi14"].values
    d1_rsi14_arr = df["d1_rsi14"].values
    dist_ema20_atr_arr = df["dist_ema20_atr"].values
    upper_wick_ratio_arr = df["upper_wick_ratio"].values
    lower_wick_ratio_arr = df["lower_wick_ratio"].values
    close_loc_arr = df["close_loc"].values

    setups_list = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BEAR_BEAR_BULL"]
    sl_mult = 1.5; tp_mult = 4.5; max_hold = 32

    trades = []
    last_exit = -1

    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; dow = dows[i]

        if not (7 <= hr <= 17): continue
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
        elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
            sig = "SELL"; s_name = "BEAR_BEAR_BULL"

        if sig is None or s_name not in setups_list: continue

        m1_val = p_m1_arr[i]
        if sig == "BUY" and m1_val < 0.52: continue
        if sig == "SELL" and m1_val > 0.48: continue

        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        # FILTER ONLY FOR OOS PERIOD (2022-2026)
        if entry_dt < pd.Timestamp("2022-01-01", tz="UTC"):
            continue

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
        sl_dist = sl_mult * atr_p / 100.0
        tp_dist = tp_mult * atr_p / 100.0

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_idx = None
        max_fav_price = entry_p
        max_adv_price = entry_p

        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if sig == "BUY":
                if highs[k] > max_fav_price: max_fav_price = highs[k]
                if lows[k] < max_adv_price: max_adv_price = lows[k]
            else:
                if lows[k] < max_fav_price: max_fav_price = lows[k]
                if highs[k] > max_adv_price: max_adv_price = highs[k]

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

        mfe_pips = (max_fav_price - entry_p) * 100.0 if sig == "BUY" else (entry_p - max_fav_price) * 100.0
        mfe_r = mfe_pips / risk_pips

        mae_pips = (entry_p - max_adv_price) * 100.0 if sig == "BUY" else (max_adv_price - entry_p) * 100.0
        mae_r = mae_pips / risk_pips

        exit_dt = pd.to_datetime(times[exit_idx], utc=True)
        bars_held = exit_idx - (i + 1)
        is_win = 1 if pnl_r > 0 else 0

        if pnl_r <= -0.99:
            exit_cause = "FULL_SL"
        elif pnl_r > 0:
            exit_cause = "FULL_TP" if abs(pnl_r - 3.0) < 0.1 else "TIMEOUT_WIN"
        else:
            exit_cause = "TIMEOUT_LOSS"

        adverse_wick = upper_wick_ratio_arr[i] if sig == "BUY" else lower_wick_ratio_arr[i]

        trades.append({
            "entry_time": entry_dt,
            "exit_time": exit_dt,
            "year": entry_dt.year,
            "month": entry_dt.month,
            "dow": dow,
            "hour_utc": hr,
            "side": sig,
            "setup": s_name,
            "pnl_r": pnl_r,
            "pnl_pips": pnl_pips,
            "is_win": is_win,
            "bars_held": bars_held,
            "mfe_r": mfe_r,
            "mae_r": mae_r,
            "exit_cause": exit_cause,
            "atr_pips": atr_p,
            "atr_ratio": atr_ratio_arr[i],
            "rsi14": rsi14_arr[i],
            "h1_rsi14": h1_rsi14_arr[i],
            "d1_rsi14": d1_rsi14_arr[i],
            "dist_ema20_atr": dist_ema20_atr_arr[i],
            "adverse_wick": adverse_wick,
            "close_loc": close_loc_arr[i],
            "m1_prob": m1_val,
            "m1_conviction": m1_val if sig == "BUY" else (1.0 - m1_val)
        })
        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    wins = tdf[tdf["is_win"] == 1]
    losses = tdf[tdf["is_win"] == 0]

    print(f"\n[BLIND OOS 2022-2026 OVERVIEW]")
    print(f"Total OOS Trades: {len(tdf):,}")
    print(f"Wins:             {len(wins):,} ({len(wins)/len(tdf):.1%}) | Total R: {wins['pnl_r'].sum():+.1f} R")
    print(f"Losses:           {len(losses):,} ({len(losses)/len(tdf):.1%}) | Total R: {losses['pnl_r'].sum():+.1f} R")
    print(f"Net Alpha:        {tdf['pnl_r'].sum():+.1f} R | Profit Factor: {wins['pnl_r'].sum() / abs(losses['pnl_r'].sum()):.2f}")
    cum = tdf["pnl_r"].cumsum()
    print(f"Max Drawdown:     {(cum.cummax() - cum).max():.1f} R")

    # 1. Exit Anatomy & Duration
    print("\n" + "=" * 90)
    print("OOS FORENSIC 1: EXIT ANATOMY & DURATION ON 216 LOSERS")
    print("=" * 90)
    for cause, grp in losses.groupby("exit_cause"):
        print(f"  {cause:<15}: {len(grp)} trades ({len(grp)/len(losses):.1%}) | Avg Duration: {grp['bars_held'].mean():.1f} bars ({grp['bars_held'].mean()*15/60:.1f}h) | Avg Loss: {grp['pnl_r'].mean():.2f} R")

    flash = losses[losses["bars_held"] <= 4]
    slow = losses[losses["bars_held"] >= 20]
    print(f"  Flash Stopouts (<= 4 bars / 1 hour): {len(flash)} ({len(flash)/len(losses):.1%})")
    print(f"  Slow Grinding Stopouts (>= 20 bars / 5+ hours): {len(slow)} ({len(slow)/len(losses):.1%})")

    # MFE Excursion
    mfe_05 = len(losses[losses["mfe_r"] >= 0.5])
    mfe_10 = len(losses[losses["mfe_r"] >= 1.0])
    mfe_15 = len(losses[losses["mfe_r"] >= 1.5])
    mfe_20 = len(losses[losses["mfe_r"] >= 2.0])
    print(f"\n  OOS Losing Trades that Reached:")
    print(f"    >= +0.5 R MFE before reversing: {mfe_05} ({mfe_05/len(losses):.1%})")
    print(f"    >= +1.0 R MFE before reversing: {mfe_10} ({mfe_10/len(losses):.1%})")
    print(f"    >= +1.5 R MFE before reversing: {mfe_15} ({mfe_15/len(losses):.1%})")
    print(f"    >= +2.0 R MFE before reversing: {mfe_20} ({mfe_20/len(losses):.1%})")

    # 2. Hourly Distribution
    print("\n" + "=" * 90)
    print("OOS FORENSIC 2: HOURLY WIN RATE & LOSS DENSITY IN OOS (2022-2026)")
    print("=" * 90)
    print(f"{'Hour UTC':<10} | {'Total':<6} | {'Wins':<5} | {'Losses':<6} | {'Loss Rate':<10} | {'Net R':<8} | {'PF':<6}")
    print("-" * 65)
    hourly_stats_oos = []
    for hr, grp in tdf.groupby("hour_utc"):
        w = len(grp[grp["is_win"] == 1])
        l = len(grp[grp["is_win"] == 0])
        tot = len(grp)
        loss_rate = l / tot
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        hourly_stats_oos.append({"hour": hr, "total": tot, "loss_rate": loss_rate, "net_r": net_r, "pf": pf})
        print(f"{hr:02d}:00 UTC  | {tot:<6} | {w:<5} | {l:<6} | {loss_rate:<10.1%} | {net_r:>+7.1f}R | {pf:<5.2f}")

    # 3. Day of Week Distribution
    print("\n" + "=" * 90)
    print("OOS FORENSIC 3: DAY OF WEEK WIN RATE & LOSS DENSITY IN OOS")
    print("=" * 90)
    dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for dow_idx, grp in tdf.groupby("dow"):
        w = len(grp[grp["is_win"] == 1])
        l = len(grp[grp["is_win"] == 0])
        tot = len(grp)
        loss_rate = l / tot
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"{dow_names[dow_idx]:<10} | {tot:<6} | {w:<5} | {l:<6} | Loss Rate: {loss_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # 4. Volatility Regimes (ATR Ratio)
    print("\n" + "=" * 90)
    print("OOS FORENSIC 4: VOLATILITY REGIMES IN OOS")
    print("=" * 90)
    tdf["vol_bin"] = pd.qcut(tdf["atr_ratio"], q=4, labels=["Q1_LowVol", "Q2_Normal", "Q3_Elevated", "Q4_HighVol"])
    for v_bin, grp in tdf.groupby("vol_bin"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"{v_bin:<15} | {len(grp):<5} Trd | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # 5. M1 Conviction Bands in OOS
    print("\n" + "=" * 90)
    print("OOS FORENSIC 5: M1 PROBABILITY CONVICTION BANDS IN OOS")
    print("=" * 90)
    tdf["conv_bin"] = pd.cut(tdf["m1_conviction"], bins=[0.519, 0.55, 0.60, 0.70, 1.01], labels=["Marginal (0.52 - 0.55)", "Solid (0.55 - 0.60)", "High (0.60 - 0.70)", "Elite (>0.70)"])
    for c_bin, grp in tdf.groupby("conv_bin"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"M1 Conviction {c_bin:<25} | {len(grp):<5} Trd | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # 6. Directional Performance in OOS (BUY vs SELL)
    print("\n" + "=" * 90)
    print("OOS FORENSIC 6: DIRECTIONAL (LONG VS SHORT) IN OOS")
    print("=" * 90)
    for side, grp in tdf.groupby("side"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"{side:<5} Trades | {len(grp):<5} Trd | WR: {grp['is_win'].mean():.1%} | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # 7. Setup Performance in OOS
    print("\n" + "=" * 90)
    print("OOS FORENSIC 7: SETUP PERFORMANCE IN OOS")
    print("=" * 90)
    for s_name, grp in tdf.groupby("setup"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"{s_name:<20} | {len(grp):<5} Trd | WR: {grp['is_win'].mean():.1%} | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # Visualizations
    artifact_dir = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("USD/JPY Blind Out-of-Sample (2022-2026): Loss Forensics & Excursion Dynamics", fontsize=15, fontweight="bold")

    # Plot 1: OOS Hourly Loss Rate & Net R
    ax1 = axes[0, 0]
    hr_df = pd.DataFrame(hourly_stats_oos)
    color1 = 'tab:red'
    ax1.set_xlabel('Hour UTC')
    ax1.set_ylabel('Loss Rate (%)', color=color1, fontweight='bold')
    ax1.plot(hr_df['hour'], hr_df['loss_rate'] * 100.0, color=color1, marker='o', lw=2)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)
    ax1_twin = ax1.twinx()
    color2 = 'tab:blue'
    ax1_twin.set_ylabel('Net Return (R)', color=color2, fontweight='bold')
    ax1_twin.bar(hr_df['hour'], hr_df['net_r'], color=color2, alpha=0.3, width=0.6)
    ax1_twin.tick_params(axis='y', labelcolor=color2)
    ax1.set_title("OOS Hourly Loss Rate vs Net R Multiples", fontweight="bold")

    # Plot 2: OOS MFE on Losers
    ax2 = axes[0, 1]
    ax2.hist(losses["mfe_r"], bins=20, color="crimson", edgecolor="black", alpha=0.75)
    ax2.axvline(1.0, color="blue", linestyle="--", lw=2, label=f"1.0R MFE ({mfe_10/len(losses):.1%})")
    ax2.axvline(2.0, color="purple", linestyle="--", lw=2, label=f"2.0R MFE ({mfe_20/len(losses):.1%})")
    ax2.set_title(f"OOS Losers MFE Distribution ({len(losses)} Losers)", fontweight="bold")
    ax2.set_xlabel("MFE (R Multiples)")
    ax2.set_ylabel("Count")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Plot 3: OOS M1 Conviction Distribution
    ax3 = axes[1, 0]
    ax3.hist(wins["m1_conviction"], bins=15, alpha=0.6, label="Wins", color="forestgreen", edgecolor="black")
    ax3.hist(losses["m1_conviction"], bins=15, alpha=0.6, label="Losses", color="firebrick", edgecolor="black")
    ax3.set_title("OOS M1 Conviction Distribution (Wins vs Losses)", fontweight="bold")
    ax3.set_xlabel("M1 Conviction (0.52 to 1.00)")
    ax3.set_ylabel("Trade Count")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # Plot 4: OOS Bars Held (Duration)
    ax4 = axes[1, 1]
    ax4.hist(losses["bars_held"], bins=32, range=(1, 33), alpha=0.6, label=f"Losses (Avg {losses['bars_held'].mean():.1f}b / {losses['bars_held'].mean()*15/60:.1f}h)", color="crimson", edgecolor="black")
    ax4.hist(wins["bars_held"], bins=32, range=(1, 33), alpha=0.6, label=f"Wins (Avg {wins['bars_held'].mean():.1f}b / {wins['bars_held'].mean()*15/60:.1f}h)", color="forestgreen", edgecolor="black")
    ax4.set_title("OOS Duration: Wins vs Losses", fontweight="bold")
    ax4.set_xlabel("Bars Held (15-min bars)")
    ax4.set_ylabel("Count")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    oos_chart_path = artifact_dir / "usdjpy_oos_loss_forensics_audit.png"
    plt.savefig(oos_chart_path, dpi=200)
    plt.close()
    print(f"\n✓ OOS Loss Patterns Chart saved to {oos_chart_path}")

    # Test what happens when 17:00 UTC is trimmed specifically in OOS!
    oos_no_17 = tdf[tdf["hour_utc"] != 17]
    w_17 = oos_no_17[oos_no_17["is_win"] == 1]
    l_17 = oos_no_17[oos_no_17["is_win"] == 0]
    print("\n" + "=" * 90)
    print("OOS IMPACT OF TRIMMING 17:00 UTC ENTRY WINDOW:")
    print("=" * 90)
    print(f"OOS Baseline (All 07-17): 497 Trd | WR: {len(wins)/len(tdf):.1%} | PF: {wins['pnl_r'].sum()/abs(losses['pnl_r'].sum()):.2f} | Net R: {tdf['pnl_r'].sum():+.1f} R | DD: {(tdf['pnl_r'].cumsum().cummax() - tdf['pnl_r'].cumsum()).max():.1f} R")
    print(f"OOS Trimmed (07-16 UTC):  {len(oos_no_17)} Trd | WR: {len(w_17)/len(oos_no_17):.1%} | PF: {w_17['pnl_r'].sum()/abs(l_17['pnl_r'].sum()):.2f} | Net R: {oos_no_17['pnl_r'].sum():+.1f} R | DD: {(oos_no_17['pnl_r'].cumsum().cummax() - oos_no_17['pnl_r'].cumsum()).max():.1f} R")
    print("=" * 90)

if __name__ == "__main__":
    main()
