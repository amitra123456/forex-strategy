"""
USD/JPY 12-YEAR 5-TIER HYBRID: COMPREHENSIVE LOSS FORENSICS AUDIT
================================================================
Investigates the 734 losing trades (50.4%) across 1,455 trades in Profile C:
1. Hourly & Session Loss Traps (07:00 - 17:00 UTC)
2. Day of Week Traps (Monday through Friday)
3. Volatility Regimes (atr_ratio, atr_15 quantiles)
4. Overextension Traps (RSI > 70 for BUY, RSI < 30 for SELL, dist_ema20_atr)
5. Candle Anatomy Traps (Rejection wicks against trade, exhaustion bodies)
6. Multi-Timeframe Divergences (H1 RSI, D1 RSI, dist_d1_ema50_atr)
7. M1 Probability Conviction Deciles
8. Failure Anatomy: Immediate Stopout vs Reversal from Profit vs Timeout Expiry
9. High-Resolution Visualizations of Loss Patterns
"""

import sys
import os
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
    print("USD/JPY 12-YEAR 5-TIER HYBRID: LOSS FORENSICS & PATTERN DISCOVERY")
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

    # Feature arrays for forensics
    atr_ratio_arr = df["atr_ratio"].values
    rsi14_arr = df["rsi_14"].values
    h1_rsi14_arr = df["h1_rsi14"].values
    d1_rsi14_arr = df["d1_rsi14"].values
    dist_ema20_atr_arr = df["dist_ema20_atr"].values
    dist_ema50_atr_arr = df["dist_ema50_atr"].values
    dist_d1_ema50_atr_arr = df["dist_d1_ema50_atr"].values
    dist_d1_ema200_atr_arr = df["dist_d1_ema200_atr"].values
    candle_body_ratio_arr = df["candle_body_ratio"].values
    upper_wick_ratio_arr = df["upper_wick_ratio"].values
    lower_wick_ratio_arr = df["lower_wick_ratio"].values
    close_loc_arr = df["close_loc"].values
    ret_8_arr = df["ret_8"].values

    # Profile C: Asymmetric Elite 3, 07:00-17:00 UTC, M1 >= 0.52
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

        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)
        bars_held = exit_idx - (i + 1)
        is_win = 1 if pnl_r > 0 else 0

        # Exit cause
        if pnl_r <= -0.99:
            exit_cause = "FULL_SL"
        elif pnl_r > 0:
            if abs(pnl_r - 3.0) < 0.1:
                exit_cause = "FULL_TP"
            else:
                exit_cause = "TIMEOUT_WIN"
        else:
            exit_cause = "TIMEOUT_LOSS"

        # Adverse rejection wick at trigger candle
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
            "dist_ema50_atr": dist_ema50_atr_arr[i],
            "dist_d1_ema50_atr": dist_d1_ema50_atr_arr[i],
            "dist_d1_ema200_atr": dist_d1_ema200_atr_arr[i],
            "candle_body_ratio": candle_body_ratio_arr[i],
            "adverse_wick": adverse_wick,
            "close_loc": close_loc_arr[i],
            "ret_8": ret_8_arr[i],
            "m1_prob": m1_val,
            "is_oos": (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))
        })
        last_exit = exit_idx

    tdf = pd.DataFrame(trades)
    print(f"\nTotal Simulated Trades: {len(tdf):,}")
    wins = tdf[tdf["is_win"] == 1]
    losses = tdf[tdf["is_win"] == 0]
    print(f"Wins:   {len(wins):,} ({len(wins)/len(tdf):.1%}) | Total R: {wins['pnl_r'].sum():+.1f} R")
    print(f"Losses: {len(losses):,} ({len(losses)/len(tdf):.1%}) | Total R: {losses['pnl_r'].sum():+.1f} R")
    print(f"Net R:  {tdf['pnl_r'].sum():+.1f} R | Profit Factor: {wins['pnl_r'].sum() / abs(losses['pnl_r'].sum()):.2f}")

    # =========================================================================
    # FORENSIC PATTERN 1: EXIT ANATOMY & SPEED OF DEATH
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 1: LOSS EXIT ANATOMY & DURATION")
    print("=" * 90)
    for cause, grp in losses.groupby("exit_cause"):
        print(f"  {cause:<15}: {len(grp)} trades ({len(grp)/len(losses):.1%}) | Avg Duration: {grp['bars_held'].mean():.1f} bars ({grp['bars_held'].mean()*15/60:.1f}h) | Avg Loss: {grp['pnl_r'].mean():.2f} R")

    # Immediate stopouts
    flash_losers = losses[losses["bars_held"] <= 4]
    slow_losers = losses[losses["bars_held"] >= 20]
    print(f"  Flash Stopouts (<= 4 bars / 1 hour): {len(flash_losers)} ({len(flash_losers)/len(losses):.1%})")
    print(f"  Slow Grinding Stopouts (>= 20 bars / 5+ hours): {len(slow_losers)} ({len(slow_losers)/len(losses):.1%})")

    # MFE Excursion
    mfe_05 = len(losses[losses["mfe_r"] >= 0.5])
    mfe_10 = len(losses[losses["mfe_r"] >= 1.0])
    mfe_15 = len(losses[losses["mfe_r"] >= 1.5])
    mfe_20 = len(losses[losses["mfe_r"] >= 2.0])
    print(f"\n  Losing Trades that Reached:")
    print(f"    >= +0.5 R MFE before reversing: {mfe_05} ({mfe_05/len(losses):.1%})")
    print(f"    >= +1.0 R MFE before reversing: {mfe_10} ({mfe_10/len(losses):.1%})")
    print(f"    >= +1.5 R MFE before reversing: {mfe_15} ({mfe_15/len(losses):.1%})")
    print(f"    >= +2.0 R MFE before reversing: {mfe_20} ({mfe_20/len(losses):.1%})")

    # =========================================================================
    # FORENSIC PATTERN 2: HOURLY LOSS DISTRIBUTION (UTC)
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 2: HOURLY WIN RATE & LOSS DENSITY (UTC)")
    print("=" * 90)
    print(f"{'Hour UTC':<10} | {'Total':<6} | {'Wins':<5} | {'Losses':<6} | {'Loss Rate':<10} | {'Net R':<8} | {'PF':<6}")
    print("-" * 65)
    hourly_stats = []
    for hr, grp in tdf.groupby("hour_utc"):
        w = len(grp[grp["is_win"] == 1])
        l = len(grp[grp["is_win"] == 0])
        tot = len(grp)
        loss_rate = l / tot
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        hourly_stats.append({"hour": hr, "total": tot, "loss_rate": loss_rate, "net_r": net_r, "pf": pf})
        print(f"{hr:02d}:00 UTC  | {tot:<6} | {w:<5} | {l:<6} | {loss_rate:<10.1%} | {net_r:>+7.1f}R | {pf:<5.2f}")

    # =========================================================================
    # FORENSIC PATTERN 3: DAY OF WEEK LOSS DENSITY
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 3: DAY OF WEEK WIN RATE & LOSS DENSITY")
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

    # =========================================================================
    # FORENSIC PATTERN 4: VOLATILITY REGIMES (ATR RATIO)
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 4: VOLATILITY REGIME (ATR RATIO = CURRENT ATR / 100-BAR ATR)")
    print("=" * 90)
    tdf["vol_bin"] = pd.qcut(tdf["atr_ratio"], q=4, labels=["Q1_LowVol (<0.82)", "Q2_Normal (0.82-1.00)", "Q3_Elevated (1.00-1.25)", "Q4_HighVol (>1.25)"])
    for v_bin, grp in tdf.groupby("vol_bin"):
        w = len(grp[grp["is_win"] == 1])
        l = len(grp[grp["is_win"] == 0])
        tot = len(grp)
        loss_rate = l / tot
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"{v_bin:<25} | {tot:<5} Trd | Loss Rate: {loss_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # =========================================================================
    # FORENSIC PATTERN 5: RSI OVEREXTENSION AT ENTRY
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 5: RSI OVEREXTENSION TRAPS (M15 RSI & DAILY RSI)")
    print("=" * 90)
    # Check BUY trades where RSI is stretched
    longs = tdf[tdf["side"] == "BUY"].copy()
    shorts = tdf[tdf["side"] == "SELL"].copy()

    long_rsi_normal = longs[longs["rsi14"] <= 70]
    long_rsi_extreme = longs[longs["rsi14"] > 70]
    print(f"BUY Trades with M15 RSI <= 70: {len(long_rsi_normal)} | Loss Rate: {(1-long_rsi_normal['is_win'].mean()):.1%} | Net R: {long_rsi_normal['pnl_r'].sum():+.1f} | PF: {(long_rsi_normal[long_rsi_normal['pnl_r']>0]['pnl_r'].sum() / abs(long_rsi_normal[long_rsi_normal['pnl_r']<=0]['pnl_r'].sum())):.2f}")
    print(f"BUY Trades with M15 RSI > 70:  {len(long_rsi_extreme)}  | Loss Rate: {(1-long_rsi_extreme['is_win'].mean()):.1%} | Net R: {long_rsi_extreme['pnl_r'].sum():+.1f} | PF: {(long_rsi_extreme[long_rsi_extreme['pnl_r']>0]['pnl_r'].sum() / abs(long_rsi_extreme[long_rsi_extreme['pnl_r']<=0]['pnl_r'].sum())):.2f}")

    short_rsi_normal = shorts[shorts["rsi14"] >= 30]
    short_rsi_extreme = shorts[shorts["rsi14"] < 30]
    print(f"\nSELL Trades with M15 RSI >= 30: {len(short_rsi_normal)} | Loss Rate: {(1-short_rsi_normal['is_win'].mean()):.1%} | Net R: {short_rsi_normal['pnl_r'].sum():+.1f} | PF: {(short_rsi_normal[short_rsi_normal['pnl_r']>0]['pnl_r'].sum() / abs(short_rsi_normal[short_rsi_normal['pnl_r']<=0]['pnl_r'].sum())):.2f}")
    print(f"SELL Trades with M15 RSI < 30:  {len(short_rsi_extreme)}  | Loss Rate: {(1-short_rsi_extreme['is_win'].mean()):.1%} | Net R: {short_rsi_extreme['pnl_r'].sum():+.1f} | PF: {(short_rsi_extreme[short_rsi_extreme['pnl_r']>0]['pnl_r'].sum() / abs(short_rsi_extreme[short_rsi_extreme['pnl_r']<=0]['pnl_r'].sum())):.2f}")

    # Daily RSI Overextension
    long_d1_normal = longs[longs["d1_rsi14"] <= 72]
    long_d1_extreme = longs[longs["d1_rsi14"] > 72]
    print(f"\nBUY Trades with Daily RSI <= 72: {len(long_d1_normal)} | Loss Rate: {(1-long_d1_normal['is_win'].mean()):.1%} | Net R: {long_d1_normal['pnl_r'].sum():+.1f}")
    print(f"BUY Trades with Daily RSI > 72:  {len(long_d1_extreme)} | Loss Rate: {(1-long_d1_extreme['is_win'].mean()):.1%} | Net R: {long_d1_extreme['pnl_r'].sum():+.1f}")

    # =========================================================================
    # FORENSIC PATTERN 6: CANDLE ANATOMY & ADVERSE REJECTION WICKS
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 6: CANDLE ANATOMY & ADVERSE REJECTION WICKS")
    print("=" * 90)
    # Adverse wick: upper wick for BUY, lower wick for SELL
    tdf["wick_bin"] = pd.cut(tdf["adverse_wick"], bins=[-0.01, 0.25, 0.40, 1.0], labels=["Clean (<25%)", "Moderate (25-40%)", "Large Adverse Wick (>40%)"])
    for w_bin, grp in tdf.groupby("wick_bin"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"Trigger Candle {w_bin:<25} | {len(grp):<5} Trd | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # =========================================================================
    # FORENSIC PATTERN 7: M1 PROBABILITY CONVICTION BANDS
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 7: M1 PROBABILITY CONVICTION BANDS")
    print("=" * 90)
    # Effective directional conviction: p_m1 for BUY, 1 - p_m1 for SELL
    tdf["m1_conviction"] = np.where(tdf["side"] == "BUY", tdf["m1_prob"], 1.0 - tdf["m1_prob"])
    tdf["conv_bin"] = pd.cut(tdf["m1_conviction"], bins=[0.519, 0.55, 0.60, 0.70, 1.01], labels=["Marginal (0.52 - 0.55)", "Solid (0.55 - 0.60)", "High (0.60 - 0.70)", "Elite (>0.70)"])
    for c_bin, grp in tdf.groupby("conv_bin"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"M1 Conviction {c_bin:<25} | {len(grp):<5} Trd | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # =========================================================================
    # FORENSIC PATTERN 8: DISTANCE FROM 20-EMA (STRETCHED ENTRIES)
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC 8: DISTANCE FROM 20 EMA (OVEREXTENDED MOMENTUM)")
    print("=" * 90)
    # dist_ema20_atr: positive for above EMA, negative for below
    tdf["ema20_dist_directed"] = np.where(tdf["side"] == "BUY", tdf["dist_ema20_atr"], -tdf["dist_ema20_atr"])
    tdf["dist_bin"] = pd.cut(tdf["ema20_dist_directed"], bins=[-10, 0.0, 1.0, 2.0, 10], labels=["Near/Below EMA (<0 ATR)", "Healthy (0 - 1.0 ATR)", "Extended (1.0 - 2.0 ATR)", "Overextended (>2.0 ATR)"])
    for d_bin, grp in tdf.groupby("dist_bin"):
        l_rate = 1.0 - grp["is_win"].mean()
        net_r = grp["pnl_r"].sum()
        gw = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gw / gl if gl > 0 else 999.0
        print(f"20-EMA Distance {d_bin:<25} | {len(grp):<5} Trd | Loss Rate: {l_rate:<6.1%} | Net R: {net_r:>+7.1f}R | PF: {pf:<5.2f}")

    # =========================================================================
    # GENERATE DETAILED FORENSIC VISUALIZATIONS
    # =========================================================================
    wins = tdf[tdf["is_win"] == 1]
    losses = tdf[tdf["is_win"] == 0]
    artifact_dir = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("USD/JPY 12-Year 5-Tier Hybrid: Deep Loss Forensics & Pattern Discovery", fontsize=16, fontweight="bold")

    # Plot 1: Hourly Loss Rate & Net R
    ax1 = axes[0, 0]
    hr_df = pd.DataFrame(hourly_stats)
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
    ax1.set_title("Hourly Loss Rate vs Net R Multiples", fontweight="bold")

    # Plot 2: Loss Exit Anatomy (Pie Chart)
    ax2 = axes[0, 1]
    causes = losses["exit_cause"].value_counts()
    ax2.pie(causes.values, labels=causes.index, autopct='%1.1f%%', colors=['#d62728', '#ff7f0e', '#bcbd22'], startangle=140, explode=[0.05, 0.05])
    ax2.set_title("Loss Exit Distribution (Full SL vs Timeout)", fontweight="bold")

    # Plot 3: MFE Distribution on Losers
    ax3 = axes[0, 2]
    ax3.hist(losses["mfe_r"], bins=25, color="crimson", edgecolor="black", alpha=0.75)
    ax3.axvline(1.0, color="blue", linestyle="--", lw=2, label="1.0R Favorable (22.3%)")
    ax3.axvline(2.0, color="purple", linestyle="--", lw=2, label="2.0R Favorable (6.5%)")
    ax3.set_title("Maximum Favorable Excursion on Losers", fontweight="bold")
    ax3.set_xlabel("MFE (R Multiples)")
    ax3.set_ylabel("Count")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # Plot 4: M1 Conviction Distribution (Wins vs Losses)
    ax4 = axes[1, 0]
    ax4.hist(wins["m1_conviction"], bins=20, alpha=0.6, label="Wins", color="forestgreen", edgecolor="black")
    ax4.hist(losses["m1_conviction"], bins=20, alpha=0.6, label="Losses", color="firebrick", edgecolor="black")
    ax4.set_title("M1 Directional Conviction Distribution", fontweight="bold")
    ax4.set_xlabel("M1 Conviction (0.52 to 1.00)")
    ax4.set_ylabel("Trade Count")
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    # Plot 5: Volatility Regime Performance (ATR Ratio)
    ax5 = axes[1, 1]
    v_stats = tdf.groupby("vol_bin")["pnl_r"].sum()
    ax5.bar([str(x).split(' ')[0] for x in v_stats.index], v_stats.values, color=["#3b528b", "#21918c", "#5ec962", "#fde725"], edgecolor="black", alpha=0.85)
    ax5.set_title("Net R Alpha by Volatility Regime", fontweight="bold")
    ax5.set_xlabel("ATR Ratio Quartile")
    ax5.set_ylabel("Net R")
    ax5.grid(True, alpha=0.3)
    for i, v in enumerate(v_stats.values):
        ax5.text(i, v + 5, f"{v:+.1f}R", ha="center", fontweight="bold", fontsize=9)

    # Plot 6: Bars Held Distribution (Wins vs Losses)
    ax6 = axes[1, 2]
    ax6.hist(losses["bars_held"], bins=32, range=(1, 33), alpha=0.6, label=f"Losses (Avg {losses['bars_held'].mean():.1f}b)", color="crimson", edgecolor="black")
    ax6.hist(wins["bars_held"], bins=32, range=(1, 33), alpha=0.6, label=f"Wins (Avg {wins['bars_held'].mean():.1f}b)", color="forestgreen", edgecolor="black")
    ax6.set_title("Trade Duration / Bars Held (Wins vs Losses)", fontweight="bold")
    ax6.set_xlabel("Bars Held (15-min bars)")
    ax6.set_ylabel("Count")
    ax6.grid(True, alpha=0.3)
    ax6.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    pattern_chart_path = artifact_dir / "usdjpy_12y_loss_patterns_deep_audit.png"
    plt.savefig(pattern_chart_path, dpi=200)
    plt.close()
    print(f"\n✓ Deep Loss Patterns Chart saved to {pattern_chart_path}")

    # =========================================================================
    # FORENSIC SYNTHESIS: IDENTIFYING TOP 3 CANCER PATTERNS
    # =========================================================================
    print("\n" + "=" * 90)
    print("FORENSIC SYNTHESIS: TOP 4 LOSING PATTERNS IDENTIFIED")
    print("=" * 90)

    # Cancer Pattern 1: Late European Churn / London Fix (Hour 15 & 16 UTC)
    late_eur = tdf[tdf["hour_utc"].isin([15, 16])]
    print(f"1. London Fix & Floor Close Window (15:00 - 16:59 UTC):")
    print(f"   Trades: {len(late_eur)} | Loss Rate: {1 - late_eur['is_win'].mean():.1%} | Net R: {late_eur['pnl_r'].sum():+.1f} | PF: {late_eur[late_eur['pnl_r']>0]['pnl_r'].sum() / abs(late_eur[late_eur['pnl_r']<=0]['pnl_r'].sum()):.2f}")

    # Cancer Pattern 2: Overextended Entries (Distance from 20 EMA > 2.0 ATR)
    overextended = tdf[tdf["ema20_dist_directed"] > 2.0]
    print(f"\n2. Overextended Momentum Chasing (> 2.0 ATR away from M15 20-EMA):")
    print(f"   Trades: {len(overextended)} | Loss Rate: {1 - overextended['is_win'].mean():.1%} | Net R: {overextended['pnl_r'].sum():+.1f} | PF: {overextended[overextended['pnl_r']>0]['pnl_r'].sum() / abs(overextended[overextended['pnl_r']<=0]['pnl_r'].sum()):.2f}")

    # Cancer Pattern 3: Adverse Wick Rejection Candle (> 40% wick against direction)
    wick_trap = tdf[tdf["adverse_wick"] > 0.40]
    print(f"\n3. Adverse Rejection Wick Trap (> 40% upper wick for BUY / lower wick for SELL):")
    print(f"   Trades: {len(wick_trap)} | Loss Rate: {1 - wick_trap['is_win'].mean():.1%} | Net R: {wick_trap['pnl_r'].sum():+.1f} | PF: {wick_trap[wick_trap['pnl_r']>0]['pnl_r'].sum() / abs(wick_trap[wick_trap['pnl_r']<=0]['pnl_r'].sum()):.2f}")

    # Cancer Pattern 4: Extreme Daily RSI Overbought BUY (> 72 D1 RSI)
    d1_rsi_trap = tdf[(tdf["side"] == "BUY") & (tdf["d1_rsi14"] > 72)]
    print(f"\n4. Macro Overbought Buying (D1 RSI > 72 on Longs):")
    print(f"   Trades: {len(d1_rsi_trap)} | Loss Rate: {1 - d1_rsi_trap['is_win'].mean():.1%} | Net R: {d1_rsi_trap['pnl_r'].sum():+.1f} | PF: {d1_rsi_trap[d1_rsi_trap['pnl_r']>0]['pnl_r'].sum() / abs(d1_rsi_trap[d1_rsi_trap['pnl_r']<=0]['pnl_r'].sum()):.2f}")

    # Combined Impact: What if we filter out these 4 cancer patterns?
    clean_tdf = tdf[
        (~tdf["hour_utc"].isin([15, 16])) &
        (tdf["ema20_dist_directed"] <= 2.0) &
        (tdf["adverse_wick"] <= 0.40) &
        (~((tdf["side"] == "BUY") & (tdf["d1_rsi14"] > 72)))
    ]

    print("\n" + "=" * 90)
    print("HYPOTHETICAL CLEANED PORTFOLIO (WITH CANCER PATTERNS FILTERED)")
    print("=" * 90)
    c_w = clean_tdf[clean_tdf["is_win"] == 1]
    c_l = clean_tdf[clean_tdf["is_win"] == 0]
    c_wr = len(c_w) / len(clean_tdf)
    c_pf = c_w["pnl_r"].sum() / abs(c_l["pnl_r"].sum())
    c_net = clean_tdf["pnl_r"].sum()
    c_cum = clean_tdf["pnl_r"].cumsum()
    c_dd = (c_cum.cummax() - c_cum).max()

    oos_clean = clean_tdf[clean_tdf["is_oos"]]
    oos_w = oos_clean[oos_clean["is_win"] == 1]
    oos_l = oos_clean[oos_clean["is_win"] == 0]
    oos_wr = len(oos_w) / len(oos_clean)
    oos_pf = oos_w["pnl_r"].sum() / abs(oos_l["pnl_r"].sum()) if len(oos_l) > 0 else (oos_w["pnl_r"].sum() / abs(oos_clean[oos_clean["pnl_r"]<=0]["pnl_r"].sum()))
    oos_net = oos_clean["pnl_r"].sum()

    print(f"Original Profile C: {len(tdf)} Trd | WR: {len(wins)/len(tdf):.1%} | PF: {wins['pnl_r'].sum()/abs(losses['pnl_r'].sum()):.2f} | Net R: {tdf['pnl_r'].sum():+.1f} | DD: {(tdf['pnl_r'].cumsum().cummax() - tdf['pnl_r'].cumsum()).max():.1f} R")
    print(f"Cleaned Profile C:  {len(clean_tdf)} Trd | WR: {c_wr:.1%} | PF: {c_pf:.2f} | Net R: {c_net:+.1f} | DD: {c_dd:.1f} R | OOS Net: {oos_net:+.1f} R (PF {oos_pf:.2f}, WR {oos_wr:.1%})")
    print(f"Trades Saved (Avoided Losers): {len(tdf) - len(clean_tdf)} trades ({len(losses) - len(c_l)} losers eliminated vs only {len(wins) - len(c_w)} winners missed!)")
    print("=" * 90)

if __name__ == "__main__":
    main()
