"""
USD/CAD M1/M3 Core: Multi-Timeframe (D1 -> H4 -> H1 -> M15) Overlay & Turn Trigger Evaluation
===========================================================================================
Replaces artificial time filters with structural & ML multi-timeframe alignment:
- D1 / H4 / H1 establish the higher-timeframe alignment
- Entry Trigger: Strictly when the M15 candle changes direction in favor of the trade
  * Structural Turn: (close[t-1] <= ema20[t-1]) & (close[t] > ema20[t]) for BUY
  * ML Turn: (p_m15[t-1] < 0.50) & (p_m15[t] >= 0.50) for BUY
- Exit Geometry: SL 2.0x ATR / TP 2.8x ATR (1:1.40 R:R)
- Trading Window: Full New York session (12:00 - 18:00 UTC) with NO day-of-week or hour filters!
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_simulate_trades(
    opens, highs, lows, closes, atrs, signals,
    sl_mult=2.0, tp_mult=2.8, max_hold_bars=16
):
    n = len(opens)
    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0 and not np.isnan(atrs[i])) else 0.00078

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr
        sl_pips = sl_dist * PIP_MULT
        tp_pips = tp_dist * PIP_MULT

        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        pnl_r = 0.0
        exit_bar = e_bar + max_hold_bars

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_h >= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - entry_p) if side == 1 else (entry_p - (final_c + SPREAD_VAL))
            pnl_r = diff / sl_dist

        trades.append({
            "net_r": pnl_r,
            "pips": pnl_r * sl_pips,
            "win": 1 if pnl_r > 0 else 0,
            "side": side
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "df": pd.DataFrame()}

    tdf = pd.DataFrame(trades)
    cnt = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "df": tdf
    }

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    # Load 90d window models
    m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M1.joblib")
    m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M3.joblib")
    clf_m1 = m1_bundle["model"]
    clf_m3 = m3_bundle["model"]
    m1_feats = m1_bundle["feature_cols"]
    m3_feats = m3_bundle["feature_cols"]

    # Filter to test holdout (30,439 bars / 1.22 Years)
    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)

    # Generate M1 probabilities
    p_m1 = clf_m1.predict_proba(test_df[m1_feats].values)[:, 1]
    test_df["p_m1"] = p_m1
    test_df["m1_conviction"] = np.abs(p_m1 - 0.50)
    test_df["m1_direction"] = np.where(p_m1 >= 0.50, 1, -1)
    test_df["oil_tailwind"] = test_df["m1_direction"] * (-test_df["wti_ret_16b"])
    test_df["gold_tailwind"] = test_df["m1_direction"] * (-test_df["gold_ret_16b"])
    test_df["rate_spread_tailwind"] = test_df["m1_direction"] * test_df["us_ca_2y_chg_4b"]
    test_df["usd_leg_tailwind"] = test_df["m1_direction"] * test_df["usd_ex_cad_ret_4b"]
    test_df["driver_concordance"] = test_df["m1_direction"] * test_df["cad_vs_usd_driver"]
    test_df["anti_chase_dist_ema20"] = -test_df["m1_direction"] * test_df["dist_m15_ema20_atr"]
    test_df["anti_chase_dist_ema50"] = -test_df["m1_direction"] * test_df["dist_m15_ema50_atr"]

    # Generate M3 probabilities
    p_m3 = clf_m3.predict_proba(test_df[m3_feats].values)[:, 1]
    test_df["p_m3"] = p_m3

    # Multi-Timeframe states
    # Structural
    d1_bull_st = (test_df["close"] > test_df["d1_ema50"]).values
    h4_bull_st = (test_df["close"] > test_df["h4_ema50"]).values
    h1_bull_st = (test_df["close"] > test_df["h1_ema50"]).values

    # ML
    d1_bull_ml = (test_df["p_d1"] >= 0.50).values
    h4_bull_ml = (test_df["p_h4"] >= 0.50).values
    h1_bull_ml = (test_df["p_h1"] >= 0.50).values

    # M15 Turn Trigger (Price crosses M15 EMA20 in trade direction)
    prev_c = test_df["close"].shift(1).values
    cur_c = test_df["close"].values
    prev_ema20 = test_df["m15_ema20"].shift(1).values
    cur_ema20 = test_df["m15_ema20"].values

    m15_turn_long_st = (prev_c <= prev_ema20) & (cur_c > cur_ema20)
    m15_turn_short_st = (prev_c >= prev_ema20) & (cur_c < cur_ema20)

    # ML M15 Probability Turn (P(M15) crosses 0.50)
    prev_pm15 = test_df["p_m15"].shift(1).values
    cur_pm15 = test_df["p_m15"].values
    m15_turn_long_ml = (prev_pm15 < 0.50) & (cur_pm15 >= 0.50)
    m15_turn_short_ml = (prev_pm15 >= 0.50) & (cur_pm15 < 0.50)

    # Session mask: Full New York session (12:00 to 18:00 UTC) - NO day-of-week or hour filters!
    hours = test_df["hour"].values
    session_mask = (hours >= 12) & (hours < 18) & (~test_df["is_ny_deadzone_18utc"]) & (~test_df["is_blackout"])

    # Base M1/M3 Alpha Signals
    long_thr = 0.54
    short_thr = 0.46
    m3_thr = 0.48
    oil_tw = test_df["oil_tailwind"].values

    base_m1_m3_long = session_mask & (p_m1 >= long_thr) & (p_m3 >= m3_thr) & (oil_tw >= 0.0)
    base_m1_m3_short = session_mask & (p_m1 <= short_thr) & (p_m3 >= m3_thr) & (oil_tw >= 0.001)

    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = test_df["atr_15"].values

    print("=" * 115)
    print("USD/CAD M1/M3 CORE: MULTI-TIMEFRAME (D1 -> H4 -> H1 -> M15) OVERLAY EVALUATION")
    print(f"Scope: 1.22 Years Out-of-Sample Holdout ({len(test_df):,d} bars)")
    print("Rules: SL 2.0x ATR / TP 2.8x ATR | Entry strictly on M15 Turn Trigger | NO DAY/HOUR FILTERS")
    print("=" * 115)

    overlays = [
        # (Label, Long Condition, Short Condition, Turn Long, Turn Short)
        ("1. Baseline: M1/M3 without MTF or Turn (Immediate Market)",
         base_m1_m3_long, base_m1_m3_short,
         np.ones(len(test_df), dtype=bool), np.ones(len(test_df), dtype=bool)),

        ("2. M1/M3 + M15 Turn Trigger Only (Wait for M15 EMA20 Turn)",
         base_m1_m3_long, base_m1_m3_short,
         m15_turn_long_st, m15_turn_short_st),

        ("3. M1/M3 + M15 ML Probability Turn Only (P_M15 crosses 0.50)",
         base_m1_m3_long, base_m1_m3_short,
         m15_turn_long_ml, m15_turn_short_ml),

        ("4. Harmonic Pullback: Bull-Bear-Bull -> Bull Turn (ML)",
         base_m1_m3_long & d1_bull_ml & (~h4_bull_ml) & h1_bull_ml,
         base_m1_m3_short & (~d1_bull_ml) & h4_bull_ml & (~h1_bull_ml),
         m15_turn_long_ml, m15_turn_short_ml),

        ("5. Harmonic Pullback: Bull-Bear-Bull -> Bull Turn (Structural EMA)",
         base_m1_m3_long & d1_bull_st & (~h4_bull_st) & h1_bull_st,
         base_m1_m3_short & (~d1_bull_st) & h4_bull_st & (~h1_bull_st),
         m15_turn_long_st, m15_turn_short_st),

        ("6. Classic Trend Pullback: Bull-Bull-Bear -> Bull Turn (ML)",
         base_m1_m3_long & d1_bull_ml & h4_bull_ml & (~h1_bull_ml),
         base_m1_m3_short & (~d1_bull_ml) & (~h4_bull_ml) & h1_bull_ml,
         m15_turn_long_ml, m15_turn_short_ml),

        ("7. Master MTF Pullback Portfolio: (Harmonic + Classic) -> M15 Turn",
         base_m1_m3_long & d1_bull_ml & ((~h4_bull_ml & h1_bull_ml) | (h4_bull_ml & ~h1_bull_ml)),
         base_m1_m3_short & (~d1_bull_ml) & ((h4_bull_ml & ~h1_bull_ml) | (~h4_bull_ml & h1_bull_ml)),
         m15_turn_long_ml, m15_turn_short_ml),

        ("8. Macro Anchor Alignment: Bull-Any-Bull -> Bull Turn (D1+H1 Align)",
         base_m1_m3_long & d1_bull_ml & h1_bull_ml,
         base_m1_m3_short & (~d1_bull_ml) & (~h1_bull_ml),
         m15_turn_long_ml, m15_turn_short_ml),

        ("9. Full Trend Alignment: Bull-Bull-Bull -> Bull Turn (All Align)",
         base_m1_m3_long & d1_bull_ml & h4_bull_ml & h1_bull_ml,
         base_m1_m3_short & (~d1_bull_ml) & (~h4_bull_ml) & (~h1_bull_ml),
         m15_turn_long_ml, m15_turn_short_ml),

        ("10. Master Pullback + Macro Alignment -> M15 EMA20 Turn (Hybrid)",
         base_m1_m3_long & d1_bull_ml & (h1_bull_ml | (~h4_bull_ml)),
         base_m1_m3_short & (~d1_bull_ml) & ((~h1_bull_ml) | h4_bull_ml),
         m15_turn_long_st, m15_turn_short_st),
    ]

    records = []

    for label, l_cond, s_cond, turn_l, turn_s in overlays:
        sig = np.zeros(len(test_df), dtype=int)
        sig[l_cond & turn_l] = 1
        sig[s_cond & turn_s] = -1

        res = fast_simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=2.0, tp_mult=2.8, max_hold_bars=16)

        tdf = res["df"]
        l_df = tdf[tdf["side"] == 1] if len(tdf) > 0 else pd.DataFrame()
        s_df = tdf[tdf["side"] == -1] if len(tdf) > 0 else pd.DataFrame()

        def sub_calc(sub):
            if len(sub) == 0: return 0, "0%", 0.0, "+0.00R"
            wr = f"{round(sub['win'].mean() * 100, 1)}%"
            w = sub[sub["net_r"] > 0]["net_r"].sum()
            l = abs(sub[sub["net_r"] < 0]["net_r"].sum())
            pf = round(w / l, 2) if l > 0 else 99.0
            net_r = f"{sub['net_r'].sum():+.2f}R"
            return len(sub), wr, pf, net_r

        l_cnt, l_wr, l_pf, l_r = sub_calc(l_df)
        s_cnt, s_wr, s_pf, s_r = sub_calc(s_df)

        records.append({
            "Overlay Setup": label,
            "Total Trades": res["trades"],
            "Total WR": f"{res['wr']}%",
            "Total PF": res["pf"],
            "Total Net R": f"{res['net_r']:+.2f}R",
            "Total Pips": f"{res['net_pips']:+.1f}p",
            "Max DD": f"-{res['max_dd']}R",
            "Long (Trades/WR/PF/NetR)": f"{l_cnt} / {l_wr} / {l_pf} / {l_r}",
            "Short (Trades/WR/PF/NetR)": f"{s_cnt} / {s_wr} / {s_pf} / {s_r}"
        })

    res_df = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "research" / "usdcad_m1_m3_mtf_overlay_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved MTF overlay results to: {out_csv}")

    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 1000)
    print("\n" + "=" * 115)
    print("MTF OVERLAY PERFORMANCE RANKING ON M1/M3 (NO TIME/DAY FILTERS)")
    print("=" * 115)
    print(res_df[["Overlay Setup", "Total Trades", "Total WR", "Total PF", "Total Net R", "Total Pips", "Max DD"]].to_string())

    print("\n--- LONG VS SHORT BREAKDOWN ---")
    for idx, r in res_df.iterrows():
        print(f"[{r['Overlay Setup'][:50]}]")
        print(f"   • Longs:  {r['Long (Trades/WR/PF/NetR)']}")
        print(f"   • Shorts: {r['Short (Trades/WR/PF/NetR)']}")

if __name__ == "__main__":
    main()
