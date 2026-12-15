"""
USD/JPY 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION & OPTIMIZATION (2014-2026)
=============================================================================
Simulates 316,124 M15 bars across 12.8 years on USD/JPY:
1. State Transitions Expectancy Matrix (All 8 setups evaluated individually)
2. Directional Asymmetry Audit (Carry Long vs Short)
3. Session Window Analysis (Tokyo vs London vs NY)
4. Daily 200 EMA Wall Shield Sensitivity Sweep
5. M1 Microstructure Confirmation Sweep (None, 0.50, 0.52, 0.55)
6. Risk-Reward & Horizon Calibration
7. Full 12-Year Annual Breakdown (2014-2026)
8. High-Resolution Visualizations & Forensic Charts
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
    print("USD/JPY 12-YEAR 5-TIER HYBRID PORTFOLIO SIMULATION & OPTIMIZATION (2014-2026)")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "USDJPY_MTF_5TIER_12Y_models.joblib"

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

    print(f"\nLoading trained USD/JPY 5-Tier Hybrid Bundle from {bundle_path.name}...")
    bundle = joblib.load(bundle_path)

    # 1. Predict 5-Tier States
    print("\n[Step 1] Computing 5-Tier State Predictions across 316,124 bars...")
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
    df["p_m1"] = compute_ml_probabilities(raw_m15, "USDJPY", "M15")
    print("   ✓ M1 probabilities computed.")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    # For USDJPY, 1 pip = 0.01. atr_15 is in price units (e.g. 0.15). Multiplied by 100.0 gives pips.
    atrs = (df["atr_15"].values * 100.0)
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values

    d1_ema200_arr = df["d1_ema200"].values
    dist_d1_ema200_atr_arr = df["dist_d1_ema200_atr"].values

    # Simulation engine function
    def simulate_strategy(
        setup_mode="elite4",
        m1_mode="none",
        use_d1_shield=False,
        d1_shield_buffer=1.0,
        session_window="london_ny",
        sl_mult=1.5,
        tp_mult=4.5,
        max_hold=32
    ):
        """
        Runs full simulation across 316,124 bars.
        setup_mode: 'elite4', 'all_8', or specific setup name ('BULL_BULL_BULL', etc.)
        m1_mode: 'none', 'agree', 'sniper_52', 'sniper_55'
        use_d1_shield: bool (Daily 200 EMA Wall Shield)
        d1_shield_buffer: float (ATR distance threshold)
        session_window: 'london_ny' (07-17 UTC), 'global' (00-21 UTC), 'tokyo_only' (00-09 UTC)
        """
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit: continue
            hr = hours[i]; dow = dows[i]

            # Session filter
            if session_window == "london_ny":
                if not (7 <= hr <= 17) or hr == 8: continue
            elif session_window == "global":
                if not (0 <= hr <= 21): continue
            elif session_window == "tokyo_only":
                if not (0 <= hr <= 9): continue

            # Global Sunday Reopen Blackout: Skip Sunday before Monday 00:00 UTC
            if dow == 6: continue
            if dow == 0 and hr < 0: continue

            # Mandatory Friday Auto-Liquidation: No entries after Friday 15:00 UTC to ensure flat before 15:45 NY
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
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"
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

            # Daily 200 EMA Wall Shield
            if use_d1_shield:
                dist_atr = dist_d1_ema200_atr_arr[i]
                price = closes[i]
                d1_ema = d1_ema200_arr[i]
                if sig == "BUY" and price < d1_ema and dist_atr >= -d1_shield_buffer:
                    continue  # Blocked by D1 200 EMA Wall Shield
                elif sig == "SELL" and price > d1_ema and dist_atr <= d1_shield_buffer:
                    continue  # Blocked by D1 200 EMA Wall Shield

            # M1 Microstructure Filter
            m1_val = p_m1_arr[i]
            if m1_mode == "agree":
                if sig == "BUY" and m1_val < 0.50: continue
                if sig == "SELL" and m1_val > 0.50: continue
            elif m1_mode == "sniper_52":
                if sig == "BUY" and m1_val < 0.52: continue
                if sig == "SELL" and m1_val > 0.48: continue
            elif m1_mode == "sniper_55":
                if sig == "BUY" and m1_val < 0.55: continue
                if sig == "SELL" and m1_val > 0.45: continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0  # USDJPY min ATR pips
            # 1 pip = 0.01 for USDJPY
            sl_dist = sl_mult * atr_p / 100.0
            tp_dist = tp_mult * atr_p / 100.0

            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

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

            pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
            risk_pips = sl_mult * atr_p
            pnl_r = pnl_pips / risk_pips
            pnl_dollar = pnl_r * 100.0

            mfe_pips = (max_fav_price - entry_p) * 100.0 if sig == "BUY" else (entry_p - max_fav_price) * 100.0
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
                "m1_prob": m1_val,
                "d1_dist_atr": dist_d1_ema200_atr_arr[i]
            })
            last_exit = exit_idx

        return pd.DataFrame(trades)

    def calc_stats(tdf):
        if len(tdf) == 0:
            return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd_r": 0.0, "expectancy": 0.0}
        n = len(tdf)
        wins = tdf[tdf["pnl_r"] > 0]
        losses = tdf[tdf["pnl_r"] <= 0]
        wr = len(wins) / n
        gross_win = wins["pnl_r"].sum()
        gross_loss = abs(losses["pnl_r"].sum())
        pf = (gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)
        net_r = tdf["pnl_r"].sum()
        cum = tdf["pnl_r"].cumsum()
        peak = cum.cummax()
        dd = peak - cum
        max_dd = dd.max() if len(dd) > 0 else 0.0
        exp = tdf["pnl_r"].mean()
        return {"trades": n, "wr": wr, "pf": pf, "net_r": net_r, "max_dd_r": max_dd, "expectancy": exp}

    # =========================================================================
    # PART 1: ALL 8 MTF STATE TRANSITIONS EXPECTANCY MATRIX
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 1: USD/JPY 12-YEAR MTF STATE TRANSITION EXPECTANCY MATRIX")
    print("=" * 95)

    all_setups = [
        "BULL_BULL_BULL", "BEAR_BEAR_BEAR",
        "BULL_BULL_BEAR", "BEAR_BEAR_BULL",
        "BULL_BEAR_BEAR", "BEAR_BULL_BEAR",
        "BULL_BEAR_BULL"
    ]

    print(f"{'Setup Name':<20} | {'IS Trd':<6} {'IS WR':<7} {'IS PF':<7} {'IS Net R':<9} | {'OOS Trd':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS Net R':<10} | {'12Y Net R':<9}")
    print("-" * 105)

    matrix_rows = []
    for s in all_setups:
        tdf_s = simulate_strategy(setup_mode=s, m1_mode="none", use_d1_shield=False)
        is_df = tdf_s[~tdf_s["is_oos"]]
        oos_df = tdf_s[tdf_s["is_oos"]]
        s_is = calc_stats(is_df)
        s_oos = calc_stats(oos_df)
        s_tot = calc_stats(tdf_s)
        matrix_rows.append({
            "setup": s,
            "is_trd": s_is["trades"], "is_wr": s_is["wr"], "is_pf": s_is["pf"], "is_r": s_is["net_r"],
            "oos_trd": s_oos["trades"], "oos_wr": s_oos["wr"], "oos_pf": s_oos["pf"], "oos_r": s_oos["net_r"],
            "tot_r": s_tot["net_r"], "tot_trd": s_tot["trades"], "tot_pf": s_tot["pf"]
        })
        print(f"{s:<20} | {s_is['trades']:<6} {s_is['wr']:<7.1%} {s_is['pf']:<7.2f} {s_is['net_r']:<+9.1f} | {s_oos['trades']:<7} {s_oos['wr']:<7.1%} {s_oos['pf']:<7.2f} {s_oos['net_r']:<+10.1f} | {s_tot['net_r']:<+9.1f}")

    # =========================================================================
    # PART 2: DIRECTIONAL ASYMMETRY AUDIT (LONG VS SHORT)
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 2: DIRECTIONAL ASYMMETRY AUDIT (LONG VS SHORT)")
    print("=" * 95)
    tdf_elite = simulate_strategy(setup_mode="elite4", m1_mode="none", use_d1_shield=False)
    longs = tdf_elite[tdf_elite["side"] == "BUY"]
    shorts = tdf_elite[tdf_elite["side"] == "SELL"]
    s_l = calc_stats(longs)
    s_s = calc_stats(shorts)
    s_e = calc_stats(tdf_elite)
    print(f"Long Trades:  {s_l['trades']} trades | WR: {s_l['wr']:.1%} | PF: {s_l['pf']:.2f} | Net R: {s_l['net_r']:+.1f} R")
    print(f"Short Trades: {s_s['trades']} trades | WR: {s_s['wr']:.1%} | PF: {s_s['pf']:.2f} | Net R: {s_s['net_r']:+.1f} R")
    print(f"Combined:     {s_e['trades']} trades | WR: {s_e['wr']:.1%} | PF: {s_e['pf']:.2f} | Net R: {s_e['net_r']:+.1f} R")

    # =========================================================================
    # PART 3: SESSION WINDOW ANALYSIS
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 3: SESSION WINDOW ANALYSIS (LONDON/NY vs GLOBAL vs TOKYO)")
    print("=" * 95)
    windows = ["london_ny", "global", "tokyo_only"]
    for w in windows:
        tdf_w = simulate_strategy(setup_mode="elite4", m1_mode="none", use_d1_shield=False, session_window=w)
        is_w = calc_stats(tdf_w[~tdf_w["is_oos"]])
        oos_w = calc_stats(tdf_w[tdf_w["is_oos"]])
        tot_w = calc_stats(tdf_w)
        print(f"Session {w:<12} | 12Y: {tot_w['trades']:<5} Trd | WR: {tot_w['wr']:.1%} | PF: {tot_w['pf']:.2f} | Net: {tot_w['net_r']:>+7.1f} R | OOS Net: {oos_w['net_r']:>+6.1f} R (PF {oos_w['pf']:.2f})")

    # =========================================================================
    # PART 4: DAILY 200 EMA WALL SHIELD SENSITIVITY SWEEP
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 4: DAILY 200 EMA WALL SHIELD SENSITIVITY SWEEP")
    print("=" * 95)
    buffers = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5]
    print(f"{'Buffer (ATR)':<14} | {'12Y Trd':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y Net R':<10} {'Max DD':<8} | {'OOS Trd':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS Net R':<10}")
    print("-" * 95)
    for b in buffers:
        use_s = (b > 0.0)
        tdf_b = simulate_strategy(setup_mode="elite4", m1_mode="none", use_d1_shield=use_s, d1_shield_buffer=b)
        tot_b = calc_stats(tdf_b)
        oos_b = calc_stats(tdf_b[tdf_b["is_oos"]])
        b_str = "None (Off)" if b == 0.0 else f"{b:.2f} ATR"
        print(f"{b_str:<14} | {tot_b['trades']:<7} {tot_b['wr']:<7.1%} {tot_b['pf']:<7.2f} {tot_b['net_r']:<+10.1f} {tot_b['max_dd_r']:<8.1f} | {oos_b['trades']:<7} {oos_b['wr']:<7.1%} {oos_b['pf']:<7.2f} {oos_b['net_r']:<+10.1f}")

    # =========================================================================
    # PART 5: M1 MICROSTRUCTURE CONFIRMATION SWEEP
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 5: M1 MICROSTRUCTURE CONFIRMATION SWEEP (WITH D1 SHIELD)")
    print("=" * 95)
    m1_configs = ["none", "agree", "sniper_52", "sniper_55"]
    print(f"{'M1 Filter':<15} | {'12Y Trd':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y Net R':<10} {'Max DD':<8} | {'OOS Trd':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS Net R':<10}")
    print("-" * 95)
    for m in m1_configs:
        tdf_m = simulate_strategy(setup_mode="elite4", m1_mode=m, use_d1_shield=True, d1_shield_buffer=1.0)
        tot_m = calc_stats(tdf_m)
        oos_m = calc_stats(tdf_m[tdf_m["is_oos"]])
        print(f"{m:<15} | {tot_m['trades']:<7} {tot_m['wr']:<7.1%} {tot_m['pf']:<7.2f} {tot_m['net_r']:<+10.1f} {tot_m['max_dd_r']:<8.1f} | {oos_m['trades']:<7} {oos_m['wr']:<7.1%} {oos_m['pf']:<7.2f} {oos_m['net_r']:<+10.1f}")

    # =========================================================================
    # PART 6: RISK-REWARD & HORIZON CALIBRATION
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 6: RISK-REWARD & HORIZON CALIBRATION ON USD/JPY")
    print("=" * 95)
    rr_configs = [
        ("1.5x SL / 4.5x TP (32 bars)", 1.5, 4.5, 32),
        ("1.5x SL / 4.5x TP (48 bars)", 1.5, 4.5, 48),
        ("2.0x SL / 5.0x TP (40 bars)", 2.0, 5.0, 40),
        ("2.0x SL / 6.0x TP (48 bars)", 2.0, 6.0, 48),
        ("2.5x SL / 7.5x TP (80 bars)", 2.5, 7.5, 80),
    ]
    print(f"{'Configuration':<28} | {'12Y Trd':<7} {'12Y WR':<7} {'12Y PF':<7} {'12Y Net R':<10} {'Max DD':<8} | {'OOS Trd':<7} {'OOS WR':<7} {'OOS PF':<7} {'OOS Net R':<10}")
    print("-" * 105)
    for label, sl_m, tp_m, mh in rr_configs:
        tdf_rr = simulate_strategy(
            setup_mode="elite4",
            m1_mode="agree",
            use_d1_shield=True,
            d1_shield_buffer=1.0,
            sl_mult=sl_m,
            tp_mult=tp_m,
            max_hold=mh
        )
        tot_rr = calc_stats(tdf_rr)
        oos_rr = calc_stats(tdf_rr[tdf_rr["is_oos"]])
        print(f"{label:<28} | {tot_rr['trades']:<7} {tot_rr['wr']:<7.1%} {tot_rr['pf']:<7.2f} {tot_rr['net_r']:<+10.1f} {tot_rr['max_dd_r']:<8.1f} | {oos_rr['trades']:<7} {oos_rr['wr']:<7.1%} {oos_rr['pf']:<7.2f} {oos_rr['net_r']:<+10.1f}")

    # =========================================================================
    # PART 7: BEST CONFIGURATION YEAR-BY-YEAR TABLE & LOSS FORENSICS
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 7: BEST CONFIGURATION YEAR-BY-YEAR BREAKDOWN (2014-2026)")
    print("=" * 95)
    best_df = simulate_strategy(
        setup_mode="elite4",
        m1_mode="agree",
        use_d1_shield=True,
        d1_shield_buffer=1.0,
        sl_mult=1.5,
        tp_mult=4.5,
        max_hold=32
    )

    print(f"{'Year':<6} | {'Trades':<6} | {'Wins':<5} | {'Losses':<6} | {'Win Rate':<8} | {'Profit Factor':<13} | {'Net R':<8} | {'Net Dollar ($100 risk)':<22}")
    print("-" * 90)
    for yr, group in best_df.groupby("year"):
        s = calc_stats(group)
        w_cnt = int(group["is_win"].sum())
        l_cnt = len(group) - w_cnt
        d_val = s["net_r"] * 100.0
        print(f"{yr:<6} | {s['trades']:<6} | {w_cnt:<5} | {l_cnt:<6} | {s['wr']:<8.1%} | {s['pf']:<13.2f} | {s['net_r']:>+7.1f}R | ${d_val:>+10,.2f}")

    tot_best = calc_stats(best_df)
    is_best = calc_stats(best_df[~best_df["is_oos"]])
    oos_best = calc_stats(best_df[best_df["is_oos"]])
    print("-" * 90)
    print(f"IN-SAMPLE (2014-2021):  {is_best['trades']} trades | WR: {is_best['wr']:.1%} | PF: {is_best['pf']:.2f} | Net: {is_best['net_r']:+.1f} R | Max DD: {is_best['max_dd_r']:.1f} R")
    print(f"BLIND OOS (2022-2026):  {oos_best['trades']} trades | WR: {oos_best['wr']:.1%} | PF: {oos_best['pf']:.2f} | Net: {oos_best['net_r']:+.1f} R | Max DD: {oos_best['max_dd_r']:.1f} R")
    print(f"FULL 12Y (2014-2026):   {tot_best['trades']} trades | WR: {tot_best['wr']:.1%} | PF: {tot_best['pf']:.2f} | Net: {tot_best['net_r']:+.1f} R | Max DD: {tot_best['max_dd_r']:.1f} R")

    # =========================================================================
    # PART 8: LOSS FORENSICS
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART 8: LOSS FORENSICS AUDIT ON USD/JPY")
    print("=" * 95)
    losses = best_df[best_df["pnl_r"] <= 0].copy()
    wins = best_df[best_df["pnl_r"] > 0].copy()
    print(f"Total Losses: {len(losses)} / {len(best_df)} ({len(losses)/len(best_df):.1%})")

    # Audit loss reasons:
    # 1. Full stop vs timeout
    sl_hits = losses[losses["pnl_r"] <= -0.99]
    timeout_losses = losses[losses["pnl_r"] > -0.99]
    print(f"  - Full SL Hits (-1.0R): {len(sl_hits)} ({len(sl_hits)/len(losses):.1%})")
    print(f"  - Timeout Expiries (< -1.0R): {len(timeout_losses)} ({len(timeout_losses)/len(losses):.1%})")

    # 2. Losses by setup
    print("\nLosses by State Transition Setup:")
    for s_name, grp in best_df.groupby("setup"):
        s_loss = grp[grp["pnl_r"] <= 0]
        print(f"  {s_name:<20}: {len(s_loss)}/{len(grp)} losses ({len(s_loss)/len(grp):.1%} loss rate) | Net R: {grp['pnl_r'].sum():+.1f}")

    # 3. Holding duration
    print(f"\nAverage Holding Duration: Wins = {wins['bars_held'].mean():.1f} bars ({wins['bars_held'].mean()*15/60:.1f}h) | Losses = {losses['bars_held'].mean():.1f} bars ({losses['bars_held'].mean()*15/60:.1f}h)")

    # 4. MFE analysis on losses
    fav_1r = len(losses[losses["mfe_r"] >= 1.0])
    fav_2r = len(losses[losses["mfe_r"] >= 2.0])
    print(f"Losing trades reaching >= +1.0R before failing: {fav_1r} ({fav_1r/len(losses):.1%})")
    print(f"Losing trades reaching >= +2.0R before failing: {fav_2r} ({fav_2r/len(losses):.1%})")

    # =========================================================================
    # PART 9: GENERATE HIGH-RES PLOTS
    # =========================================================================
    artifact_dir = Path("C:/Users/amitr/.gemini/antigravity/brain/5b4b00c0-014c-4ad8-bb8b-8c932deddc0a")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("USD/JPY 12-Year 5-Tier Hybrid Engine: Research & Benchmarking (2014-2026)", fontsize=16, fontweight="bold")

    # Plot 1: Cumulative Equity Curve (IS vs OOS)
    ax1 = axes[0, 0]
    best_df["cum_r"] = best_df["pnl_r"].cumsum()
    ax1.plot(best_df["entry_time"], best_df["cum_r"], label="5-Tier Hybrid + Shield + M1", color="#1f77b4", lw=2)
    ax1.axvline(pd.Timestamp("2022-01-01", tz="UTC"), color="red", linestyle="--", label="Blind OOS Split (2022)")
    ax1.set_title("12-Year Cumulative Equity Curve (Net R)", fontweight="bold")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Cumulative R Multiples")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Plot 2: Drawdown Curve
    ax2 = axes[0, 1]
    cum = best_df["cum_r"].values
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    ax2.fill_between(best_df["entry_time"], -dd, 0, color="crimson", alpha=0.4, label="Drawdown (R)")
    ax2.set_title(f"Underwater Drawdown (Max DD: {tot_best['max_dd_r']:.1f} R)", fontweight="bold")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Drawdown R")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left")

    # Plot 3: Annual R-Returns
    ax3 = axes[1, 0]
    annual_r = best_df.groupby("year")["pnl_r"].sum()
    colors = ["#2ca02c" if r > 0 else "#d62728" for r in annual_r.values]
    ax3.bar(annual_r.index.astype(str), annual_r.values, color=colors, edgecolor="black", alpha=0.85)
    ax3.axhline(0, color="black", lw=1)
    ax3.set_title("Annual Net Alpha (R Multiples)", fontweight="bold")
    ax3.set_xlabel("Year")
    ax3.set_ylabel("Net R")
    ax3.grid(True, alpha=0.3)
    for i, v in enumerate(annual_r.values):
        ax3.text(i, v + (1 if v >= 0 else -3), f"{v:+.1f}R", ha="center", fontsize=8, fontweight="bold")

    # Plot 4: Setup Expectancy Comparison
    ax4 = axes[1, 1]
    setup_r = best_df.groupby("setup")["pnl_r"].sum()
    ax4.barh(setup_r.index, setup_r.values, color="#3b528b", edgecolor="black", alpha=0.85)
    ax4.axvline(0, color="black", lw=1)
    ax4.set_title("Net Return by MTF State Transition", fontweight="bold")
    ax4.set_xlabel("Net R")
    ax4.grid(True, alpha=0.3)
    for i, v in enumerate(setup_r.values):
        ax4.text(v + (1 if v >= 0 else -3), i, f"{v:+.1f}R", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = artifact_dir / "usdjpy_12y_5tier_equity.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"\n✓ Equity & Performance Charts saved to {plot_path}")

    # Plot 5: Loss Forensics & M1 Distribution
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
    ax_mfe = axes2[0]
    ax_mfe.hist(losses["mfe_r"], bins=20, color="#d62728", edgecolor="black", alpha=0.7)
    ax_mfe.axvline(1.0, color="blue", linestyle="--", label="1.0R Favorable Excursion")
    ax_mfe.set_title("Losses Maximum Favorable Excursion (MFE in R)", fontweight="bold")
    ax_mfe.set_xlabel("MFE (R Multiples)")
    ax_mfe.set_ylabel("Count")
    ax_mfe.grid(True, alpha=0.3)
    ax_mfe.legend()

    ax_m1 = axes2[1]
    ax_m1.hist(wins["m1_prob"], bins=20, alpha=0.6, label="Wins", color="green", edgecolor="black")
    ax_m1.hist(losses["m1_prob"], bins=20, alpha=0.6, label="Losses", color="red", edgecolor="black")
    ax_m1.set_title("M1 Probability Distribution (Wins vs Losses)", fontweight="bold")
    ax_m1.set_xlabel("M1 Bullish Probability")
    ax_m1.set_ylabel("Count")
    ax_m1.grid(True, alpha=0.3)
    ax_m1.legend()

    plt.tight_layout()
    forensics_plot_path = artifact_dir / "usdjpy_12y_loss_forensics.png"
    plt.savefig(forensics_plot_path, dpi=200)
    plt.close()
    print(f"✓ Loss Forensics Chart saved to {forensics_plot_path}")

    print("\n" + "=" * 95)
    print("USD/JPY 12-YEAR 5-TIER SIMULATION & OPTIMIZATION COMPLETE!")
    print("=" * 95)

if __name__ == "__main__":
    main()
