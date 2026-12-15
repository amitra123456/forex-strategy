"""
EUR/USD: Evaluation of Requested ATR SL/TP Geometries for SM1 & SM3 Strategy
===========================================================================
Requested Geometries:
1. 2.0x SL / 2.8x TP (interpreting "2/2/8x" as 2.0/2.8x)
2. 1.8x SL / 2.8x TP
3. 2.2x SL / 3.2x TP
Along with adjacent variants for completeness:
- 2.2x SL / 2.8x TP
- 2.0x SL / 3.0x TP (Reference)
- 1.2x SL / 1.7x TP (Legacy Reference)

Setup Conditions:
1. Macro Trend Concordance:
   - Long: P(D1) >= 0.50 AND P(H4) >= 0.50
   - Short: P(D1) < 0.50 AND P(H4) < 0.50
2. Candlestick Rejection Defense:
   - Long: Close > Open AND close_loc >= 0.50
   - Short: Close < Open AND close_loc <= 0.50
3. Dual Model Gating:
   - SM1 Alpha Gate: P(SM1) >= 0.42
   - SM3 Expansion Gate: P(SM3) >= 0.41
4. Trigger: M15 20-bar Liquidity Sweep (T3)
   Also benchmarks the Dual-Engine Portfolio (T3 Sweep + T4 MTF Turn)

Evaluates on:
- In-Sample (0 to 70,000 bars)
- Out-of-Sample Holdout (70,500 to 100,000 bars, 500-bar embargo)
- Full 100,000 bars (Sep 2022 to Oct 2026)
- Horizons: 32, 36, 40, 48 bars
- Breakeven Protection: Strictly DISABLED by design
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

def simulate_trades(opens, highs, lows, closes, atrs, times, sig_l, sig_s, sl_mult, tp_mult, max_hold, n):
    trades = []
    i = 0
    while i < n - max_hold - 2:
        is_l = sig_l[i]
        is_s = sig_s[i]

        if not is_l and not is_s:
            i += 1
            continue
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
            "entry_time": str(times[e_bar]),
            "exit_time": str(times[exit_bar]),
            "entry_bar": e_bar,
            "exit_bar": exit_bar,
            "bars_held": exit_bar - e_bar,
            "side": "BUY" if side == 1 else "SELL",
            "entry_price": round(mkt_entry, 5),
            "sl_price": round(mkt_sl, 5),
            "tp_price": round(mkt_tp, 5),
            "net_r": round(mkt_r, 4),
            "pips": round(mkt_r * sl_dist * PIP_MULT, 2),
            "win": 1 if mkt_r > 0 else 0,
            "reason": exit_reason
        })
        i = exit_bar + 1

    tdf = pd.DataFrame(trades)
    if tdf.empty:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "sharpe": 0.0, "recovery": 0.0, "tdf": tdf}

    tdf["cum_r"] = tdf["net_r"].cumsum()
    tdf["peak_r"] = tdf["cum_r"].cummax()
    tdf["dd_r"] = tdf["cum_r"] - tdf["peak_r"]

    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    max_dd = round(abs(tdf["dd_r"].min()), 2)
    sharpe = round(tdf["net_r"].mean() / (tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)
    recovery = round(net_r / max_dd, 2) if max_dd > 0 else 99.0

    return {
        "trades": len(tdf),
        "win_rate": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "recovery": recovery,
        "tdf": tdf
    }

def main():
    print("=" * 95)
    print("🔬 TESTING REQUESTED ATR GEOMETRIES ON SM1 & SM3 STRATEGY (EUR/USD)")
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

    p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
    p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]
    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    # 1. Macro Concordance
    d1_bull = (df["p_d1"].values >= 0.50)
    h4_bull = (df["p_h4"].values >= 0.50)

    # 2. Candlestick Rejection Defense
    candle_green = closes > opens
    candle_red = closes < opens
    close_loc = df["close_loc"].values

    # 3. M15 Sweeps
    sweeps_l = (df["is_long_sweep"].values == 1)
    sweeps_s = (df["is_short_sweep"].values == 1)

    # Trigger A: T3 Pro-Trend Sweep with SM1 & SM3
    t3_l = sweeps_l & d1_bull & h4_bull & candle_green & (close_loc >= 0.50) & active & (df["p_sm1_l"].values >= 0.42) & (df["p_sm3"].values >= 0.41)
    t3_s = sweeps_s & (~d1_bull) & (~h4_bull) & candle_red & (close_loc <= 0.50) & active & (df["p_sm1_s"].values >= 0.42) & (df["p_sm3"].values >= 0.41)

    # Trigger B: T4 MTF Inflection Turn with SM3
    h1_bull = (df["p_h1"].values >= 0.50)
    m15_bull = (df["p_m15"].values >= 0.50)
    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]
    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    t4_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active & (df["p_sm3"].values >= 0.41)
    t4_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active & (df["p_sm3"].values >= 0.41)

    portfolio_l = t3_l | t4_l
    portfolio_s = t3_s | t4_s

    # Geometries to evaluate
    requested_geometries = [
        ("SL 1.8x / TP 2.8x (Requested)", 1.8, 2.8),
        ("SL 2.0x / TP 2.8x (Requested 2/2/8x)", 2.0, 2.8),
        ("SL 2.2x / TP 3.2x (Requested)", 2.2, 3.2),
        ("SL 2.2x / TP 2.8x (Alternative)", 2.2, 2.8),
        ("SL 2.0x / TP 3.0x (Reference)", 2.0, 3.0),
        ("SL 1.2x / TP 1.7x (Legacy Reference)", 1.2, 1.7)
    ]

    horizons = [32, 36, 40]

    all_results = []

    print("\n--- Running Simulation on T3 (Pro-Trend Liquidity Sweep) ---")
    for g_label, sl, tp in requested_geometries:
        for max_h in horizons:
            res_all = simulate_trades(opens, highs, lows, closes, atrs, times, t3_l, t3_s, sl, tp, max_h, n)
            tdf = res_all["tdf"]

            tdf_is = tdf[tdf["entry_bar"] < 70000].copy()
            tdf_oos = tdf[tdf["entry_bar"] >= 70500].copy()

            def calc_metrics(sub_tdf):
                if sub_tdf.empty:
                    return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd": 0.0, "sharpe": 0.0}
                w = sub_tdf[sub_tdf["net_r"] > 0]["net_r"].sum()
                l = abs(sub_tdf[sub_tdf["net_r"] < 0]["net_r"].sum())
                pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
                wr = round(sub_tdf["win"].mean() * 100, 1)
                net_r = round(sub_tdf["net_r"].sum(), 2)
                cum = sub_tdf["net_r"].cumsum()
                max_dd = round(abs((cum - cum.cummax()).min()), 2)
                sharpe = round(sub_tdf["net_r"].mean() / (sub_tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)
                return {"trades": len(sub_tdf), "win_rate": wr, "pf": pf, "net_r": net_r, "max_dd": max_dd, "sharpe": sharpe}

            m_is = calc_metrics(tdf_is)
            m_oos = calc_metrics(tdf_oos)

            # Year by year
            tdf["year"] = pd.to_datetime(tdf["entry_time"]).dt.year
            yearly_r = {}
            for y, grp in tdf.groupby("year"):
                yearly_r[int(y)] = round(grp["net_r"].sum(), 2)

            all_results.append({
                "strategy": "T3_Trend_Sweep",
                "geometry": g_label,
                "sl": sl, "tp": tp, "payout": round(tp / sl, 2), "horizon": max_h,
                "all_trades": res_all["trades"], "all_wr": res_all["win_rate"], "all_pf": res_all["pf"],
                "all_net_r": res_all["net_r"], "all_pips": res_all["net_pips"], "all_dd": res_all["max_dd"],
                "all_sharpe": res_all["sharpe"], "recovery": res_all["recovery"],
                "is_trades": m_is["trades"], "is_wr": m_is["win_rate"], "is_pf": m_is["pf"], "is_net_r": m_is["net_r"], "is_dd": m_is["max_dd"],
                "oos_trades": m_oos["trades"], "oos_wr": m_oos["win_rate"], "oos_pf": m_oos["pf"], "oos_net_r": m_oos["net_r"], "oos_dd": m_oos["max_dd"], "oos_sharpe": m_oos["sharpe"],
                "yearly_net_r": yearly_r
            })

    print("\n--- Running Simulation on Dual-Engine Portfolio (T3 Sweep + T4 Turn) ---")
    for g_label, sl, tp in requested_geometries:
        for max_h in horizons:
            res_all = simulate_trades(opens, highs, lows, closes, atrs, times, portfolio_l, portfolio_s, sl, tp, max_h, n)
            tdf = res_all["tdf"]

            tdf_is = tdf[tdf["entry_bar"] < 70000].copy()
            tdf_oos = tdf[tdf["entry_bar"] >= 70500].copy()

            m_is = calc_metrics(tdf_is)
            m_oos = calc_metrics(tdf_oos)

            tdf["year"] = pd.to_datetime(tdf["entry_time"]).dt.year
            yearly_r = {}
            for y, grp in tdf.groupby("year"):
                yearly_r[int(y)] = round(grp["net_r"].sum(), 2)

            all_results.append({
                "strategy": "Dual_Engine_Portfolio",
                "geometry": g_label,
                "sl": sl, "tp": tp, "payout": round(tp / sl, 2), "horizon": max_h,
                "all_trades": res_all["trades"], "all_wr": res_all["win_rate"], "all_pf": res_all["pf"],
                "all_net_r": res_all["net_r"], "all_pips": res_all["net_pips"], "all_dd": res_all["max_dd"],
                "all_sharpe": res_all["sharpe"], "recovery": res_all["recovery"],
                "is_trades": m_is["trades"], "is_wr": m_is["win_rate"], "is_pf": m_is["pf"], "is_net_r": m_is["net_r"], "is_dd": m_is["max_dd"],
                "oos_trades": m_oos["trades"], "oos_wr": m_oos["win_rate"], "oos_pf": m_oos["pf"], "oos_net_r": m_oos["net_r"], "oos_dd": m_oos["max_dd"], "oos_sharpe": m_oos["sharpe"],
                "yearly_net_r": yearly_r
            })

    res_df = pd.DataFrame(all_results)
    output_csv = PROJECT_ROOT / "research" / "features" / "eurusd_requested_atr_geometries_results.csv"
    res_df.to_csv(output_csv, index=False)
    print(f"\nSaved requested geometry benchmark to: {output_csv}")

    # Output detailed comparison table for the T3 Trend Sweep
    print("\n" + "=" * 105)
    print("🏆 SUMMARY TABLE: T3 TREND SWEEP WITH REQUESTED GEOMETRIES")
    print("=" * 105)
    t3_df = res_df[res_df["strategy"] == "T3_Trend_Sweep"].sort_values(by=["all_pf", "all_net_r"], ascending=False)
    cols_display = ["geometry", "horizon", "payout", "all_trades", "all_wr", "all_pf", "all_net_r", "all_dd", "all_sharpe", "is_pf", "oos_pf", "oos_net_r"]
    print(t3_df[cols_display].to_string(index=False))

    print("\n" + "=" * 105)
    print("🏆 SUMMARY TABLE: DUAL-ENGINE PORTFOLIO WITH REQUESTED GEOMETRIES")
    print("=" * 105)
    port_df = res_df[res_df["strategy"] == "Dual_Engine_Portfolio"].sort_values(by=["all_pf", "all_net_r"], ascending=False)
    print(port_df[cols_display].to_string(index=False))

if __name__ == "__main__":
    main()
