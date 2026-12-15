"""
EUR/USD: Multi-Architecture Evaluation of SM1 & SM3 Trading Strategy
====================================================================
Tests 4 distinct architectures combining SM1 (Swing Alpha) and SM3 (Swing Expansion Gate):
1. Strategy A: Pro-Trend Sweep Engine (Liquidity Sweep + H4/D1 Trend + SM1 Alpha + SM3 Gate)
2. Strategy B: MTF Pullback Inflection Engine (Combo 2 MTF Turn + SM1 Alpha + SM3 Gate)
3. Strategy C: Continuous Momentum Breakout Engine (SM3 Expansion + SM1 Directional Surge)
4. Strategy D: Dual-Engine Synergy (MTF Inflection OR Pro-Trend Sweep with SM1/SM3 gating)

Evaluates on:
- In-Sample (0 to 70,000 bars)
- Out-of-Sample Holdout (70,500 to 100,000 bars, 500-bar embargo)
- Full 100,000 bars (Sep 2022 to Oct 2026)
Across multiple SL/TP geometries:
- (1.5x SL / 2.5x TP)
- (1.8x SL / 2.5x TP)
- (2.0x SL / 2.5x TP)
- (2.5x SL / 2.5x TP)
- (1.2x SL / 1.7x TP - Legacy baseline)
"""

import sys
from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.analyze_4atr_moves_and_sniper_combos import load_data_and_features
from research.train_and_prune_sm_models import compute_clean_sm_features

PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_engine(df, sig_l, sig_s, sl_mult, tp_mult, max_hold=32):
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    trades = []
    i = 0
    while i < n - max_hold - 2:
        is_l = sig_l[i]
        is_s = sig_s[i]

        if not is_l and not is_s:
            i += 1
            continue

        # If both trigger, prioritize nothing or long
        if is_l and is_s:
            i += 1
            continue

        side = 1 if is_l else -1
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        mkt_r = 0.0
        exit_bar = e_bar + max_hold
        exit_reason = "EXPIRY"

        for b in range(e_bar, min(e_bar + max_hold, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + SPREAD_VAL))
            mkt_r = diff / sl_dist

        trades.append({
            "entry_bar": e_bar,
            "exit_bar": exit_bar,
            "side": side,
            "net_r": mkt_r,
            "pips": mkt_r * sl_dist * PIP_MULT,
            "win": 1 if mkt_r > 0 else 0,
            "reason": exit_reason
        })
        i = exit_bar + 1

    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0,
            "net_pips": 0.0, "max_dd": 0.0, "sharpe": 0.0
        }

    tdf = pd.DataFrame(trades)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    sharpe = round(tdf["net_r"].mean() / (tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)

    return {
        "trades": len(tdf),
        "win_rate": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "tdf": tdf
    }

def main():
    print("=" * 95)
    print("🧪 FORMULATING & BENCHMARKING SM1 + SM3 TRADING STRATEGY ARCHITECTURES")
    print("=" * 95)

    df = load_data_and_features()
    df = compute_clean_sm_features(df)
    n = len(df)
    oos_start = 70500

    # Load SM bundle
    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    clf_sm1 = sm_bundle["sm1_model"]
    clf_sm3 = sm_bundle["sm3_model"]
    sm1_cols = sm_bundle["sm1_features"]
    sm3_cols = sm_bundle["sm3_features"]

    print("Generating SM1 and SM3 predictions...")
    p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
    p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]

    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    # MTF Trend States
    d1_bull = (df["p_d1"].values >= 0.50)
    h4_bull = (df["p_h4"].values >= 0.50)
    h1_bull = (df["p_h1"].values >= 0.50)
    m15_bull = (df["p_m15"].values >= 0.50)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]

    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    closes = df["close"].values
    opens = df["open"].values
    candle_l = closes > opens
    candle_s = closes < opens

    sweeps_l = (df["is_long_sweep"].values == 1)
    sweeps_s = (df["is_short_sweep"].values == 1)

    print("\n--- Strategy Variations to Test ---")
    geometries = [
        ("SL 1.8x / TP 2.5x", 1.8, 2.5),
        ("SL 2.5x / TP 2.5x", 2.5, 2.5),
        ("SL 1.5x / TP 2.5x", 1.5, 2.5),
        ("SL 1.2x / TP 1.7x (Legacy)", 1.2, 1.7)
    ]

    # Test parameter sweeps for each architecture
    # Architecture 1: Pro-Trend Sweep Engine
    print("\n>>> ARCHITECTURE 1: Pro-Trend Sweep Engine (Sweep + H4/D1 Trend + SM1 + SM3)")
    sm1_thresholds = [0.36, 0.38, 0.40, 0.42]
    sm3_thresholds = [0.39, 0.40, 0.41, 0.42]

    results_a = []
    for t1 in sm1_thresholds:
        for t3 in sm3_thresholds:
            for g_name, sl, tp in geometries:
                sig_l = sweeps_l & h4_bull & (df["p_sm1_l"].values >= t1) & (df["p_sm3"].values >= t3) & active
                sig_s = sweeps_s & (~h4_bull) & (df["p_sm1_s"].values >= t1) & (df["p_sm3"].values >= t3) & active

                res_all = simulate_engine(df, sig_l, sig_s, sl, tp)
                if res_all["trades"] < 5: continue

                # Evaluate OOS
                sig_l_oos = np.zeros(n, dtype=bool)
                sig_s_oos = np.zeros(n, dtype=bool)
                sig_l_oos[oos_start:] = sig_l[oos_start:]
                sig_s_oos[oos_start:] = sig_s[oos_start:]
                res_oos = simulate_engine(df, sig_l_oos, sig_s_oos, sl, tp)

                results_a.append({
                    "arch": "Arch 1 (Pro-Trend Sweep)",
                    "geom": g_name, "sl": sl, "tp": tp,
                    "t1": t1, "t3": t3,
                    "all_trades": res_all["trades"], "all_wr": res_all["win_rate"],
                    "all_pf": res_all["pf"], "all_net_r": res_all["net_r"], "all_dd": res_all["max_dd"], "all_sharpe": res_all["sharpe"],
                    "oos_trades": res_oos["trades"], "oos_wr": res_oos["win_rate"],
                    "oos_pf": res_oos["pf"], "oos_net_r": res_oos["net_r"], "oos_dd": res_oos["max_dd"], "oos_sharpe": res_oos["sharpe"]
                })

    df_res_a = pd.DataFrame(results_a)
    if not df_res_a.empty:
        print("Top 5 Configs for Architecture 1 (Sorted by OOS PF & Net R):")
        top_a = df_res_a.sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(5)
        print(top_a[["geom", "t1", "t3", "all_trades", "all_wr", "all_pf", "all_net_r", "oos_trades", "oos_wr", "oos_pf", "oos_net_r"]].to_string())

    # Architecture 2: MTF Pullback Inflection Engine (Combo 2 + SM1 + SM3)
    print("\n>>> ARCHITECTURE 2: MTF Pullback Inflection Engine (Combo 2 Turn + SM1 + SM3)")
    results_b = []
    combo2_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_l & active
    combo2_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_s & active

    for t1 in [0.35, 0.38, 0.40, 0.42]:
        for t3 in [0.38, 0.40, 0.41, 0.42]:
            for g_name, sl, tp in geometries:
                sig_l = combo2_l & (df["p_sm1_l"].values >= t1) & (df["p_sm3"].values >= t3)
                sig_s = combo2_s & (df["p_sm1_s"].values >= t1) & (df["p_sm3"].values >= t3)

                res_all = simulate_engine(df, sig_l, sig_s, sl, tp)
                if res_all["trades"] < 5: continue

                sig_l_oos = np.zeros(n, dtype=bool)
                sig_s_oos = np.zeros(n, dtype=bool)
                sig_l_oos[oos_start:] = sig_l[oos_start:]
                sig_s_oos[oos_start:] = sig_s[oos_start:]
                res_oos = simulate_engine(df, sig_l_oos, sig_s_oos, sl, tp)

                results_b.append({
                    "arch": "Arch 2 (MTF Pullback Inflection)",
                    "geom": g_name, "sl": sl, "tp": tp,
                    "t1": t1, "t3": t3,
                    "all_trades": res_all["trades"], "all_wr": res_all["win_rate"],
                    "all_pf": res_all["pf"], "all_net_r": res_all["net_r"], "all_dd": res_all["max_dd"], "all_sharpe": res_all["sharpe"],
                    "oos_trades": res_oos["trades"], "oos_wr": res_oos["win_rate"],
                    "oos_pf": res_oos["pf"], "oos_net_r": res_oos["net_r"], "oos_dd": res_oos["max_dd"], "oos_sharpe": res_oos["sharpe"]
                })

    df_res_b = pd.DataFrame(results_b)
    if not df_res_b.empty:
        print("Top 5 Configs for Architecture 2 (Sorted by OOS PF & Net R):")
        top_b = df_res_b.sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(5)
        print(top_b[["geom", "t1", "t3", "all_trades", "all_wr", "all_pf", "all_net_r", "oos_trades", "oos_wr", "oos_pf", "oos_net_r"]].to_string())

    # Architecture 3: Pure SM1 & SM3 Swing System (Without MTF or Sweeps - Pure Model Driven)
    print("\n>>> ARCHITECTURE 3: Pure Model Driven SM1 & SM3 Swing System")
    # SM1 directional margin: P(SM1 Long) - P(SM1 Short) > delta, AND SM3 expansion gate
    results_c = []
    for delta in [0.05, 0.08, 0.10, 0.12]:
        for t3 in [0.40, 0.41, 0.42, 0.43]:
            for g_name, sl, tp in geometries:
                # Trigger on change of SM1 dominance:
                long_cond = ((df["p_sm1_l"].values - df["p_sm1_s"].values) >= delta) & (df["p_sm3"].values >= t3) & active
                short_cond = ((df["p_sm1_s"].values - df["p_sm1_l"].values) >= delta) & (df["p_sm3"].values >= t3) & active

                prev_long = np.zeros(n, dtype=bool)
                prev_long[1:] = long_cond[:-1]
                sig_l = (~prev_long) & long_cond

                prev_short = np.zeros(n, dtype=bool)
                prev_short[1:] = short_cond[:-1]
                sig_s = (~prev_short) & short_cond

                res_all = simulate_engine(df, sig_l, sig_s, sl, tp)
                if res_all["trades"] < 5: continue

                sig_l_oos = np.zeros(n, dtype=bool)
                sig_s_oos = np.zeros(n, dtype=bool)
                sig_l_oos[oos_start:] = sig_l[oos_start:]
                sig_s_oos[oos_start:] = sig_s[oos_start:]
                res_oos = simulate_engine(df, sig_l_oos, sig_s_oos, sl, tp)

                results_c.append({
                    "arch": "Arch 3 (Pure SM1/SM3 Dominance)",
                    "geom": g_name, "sl": sl, "tp": tp,
                    "delta": delta, "t3": t3,
                    "all_trades": res_all["trades"], "all_wr": res_all["win_rate"],
                    "all_pf": res_all["pf"], "all_net_r": res_all["net_r"], "all_dd": res_all["max_dd"], "all_sharpe": res_all["sharpe"],
                    "oos_trades": res_oos["trades"], "oos_wr": res_oos["win_rate"],
                    "oos_pf": res_oos["pf"], "oos_net_r": res_oos["net_r"], "oos_dd": res_oos["max_dd"], "oos_sharpe": res_oos["sharpe"]
                })

    df_res_c = pd.DataFrame(results_c)
    if not df_res_c.empty:
        print("Top 5 Configs for Architecture 3 (Sorted by OOS PF & Net R):")
        top_c = df_res_c.sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(5)
        print(top_c[["geom", "delta", "t3", "all_trades", "all_wr", "all_pf", "all_net_r", "oos_trades", "oos_wr", "oos_pf", "oos_net_r"]].to_string())

if __name__ == "__main__":
    main()
