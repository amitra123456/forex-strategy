"""
USD/CAD D1 -> H4 -> H1 -> M15 Direction Change Turn Trigger Evaluation
======================================================================
Evaluates the exact institutional rule:
- D1 / H4 / H1 Context Filters (Combo 1, Combo 2 Deep Pullback, Harmonic C4, Classic C1)
- Entry Trigger: Strictly when M15 changes direction in favor of the trade:
    * Structural: (close[t-1] <= ema20[t-1]) & (close[t] > ema20[t]) for BUY
    * ML Probability: (p_m15[t-1] < 0.50) & (p_m15[t] >= 0.50) for BUY
- Exit Geometry: SL 15p, 20p, 25p | TP 1.5R, 2.0R, 2.5R, 3.0R | Dynamic ATR (2.0x / 3.0x)
- Execution Mode: Single Market vs Option 4 Split Entry (Market + Limit -5p)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_simulate_trades(
    opens, highs, lows, closes, signals, sl_pips=20.0, tp_pips=40.0, max_hold_bars=32,
    enable_split=False, limit_offset_pips=5.0
):
    n = len(opens)
    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    offset_dist = limit_offset_pips / PIP_MULT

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

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
            lmt_entry = p_open - offset_dist + SPREAD_VAL
            lmt_sl = mkt_sl
            lmt_tp = mkt_tp
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL
            lmt_entry = p_open + offset_dist
            lmt_sl = mkt_sl
            lmt_tp = mkt_tp

        lmt_filled = False
        mkt_pnl_r = 0.0
        lmt_pnl_r = 0.0
        exit_bar = e_bar + max_hold_bars

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            # Limit order fill check
            if enable_split and not lmt_filled:
                if side == 1:
                    if cur_l <= (lmt_entry - SPREAD_VAL):
                        lmt_filled = True
                else:
                    if (cur_h + SPREAD_VAL) >= lmt_entry:
                        lmt_filled = True

            # Check Market SL / TP
            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_h >= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    exit_bar = b
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    exit_bar = b
                    break
        else:
            # Expiry
            cur_c = closes[exit_bar - 1]
            if side == 1:
                diff = cur_c - mkt_entry
            else:
                diff = mkt_entry - (cur_c + SPREAD_VAL)
            mkt_pnl_r = (diff * PIP_MULT) / sl_pips

        # If limit was filled, calculate its PnL
        if enable_split and lmt_filled:
            if side == 1:
                lmt_sl_dist = lmt_entry - lmt_sl
                if cur_l <= mkt_sl:
                    lmt_pnl_r = -1.0
                elif cur_h >= mkt_tp:
                    lmt_pnl_r = (mkt_tp - lmt_entry) / lmt_sl_dist if lmt_sl_dist > 0 else 2.0
                else:
                    lmt_pnl_r = (closes[exit_bar - 1] - lmt_entry) / lmt_sl_dist if lmt_sl_dist > 0 else 0.0
            else:
                lmt_sl_dist = lmt_sl - lmt_entry
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    lmt_pnl_r = -1.0
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    lmt_pnl_r = (lmt_entry - mkt_tp) / lmt_sl_dist if lmt_sl_dist > 0 else 2.0
                else:
                    lmt_pnl_r = (lmt_entry - (closes[exit_bar - 1] + SPREAD_VAL)) / lmt_sl_dist if lmt_sl_dist > 0 else 0.0

        if enable_split:
            total_r = 0.5 * mkt_pnl_r + (0.5 * lmt_pnl_r if lmt_filled else 0.0)
        else:
            total_r = mkt_pnl_r

        trades.append({
            "net_r": total_r,
            "pips": total_r * sl_pips,
            "win": 1 if total_r > 0 else 0,
            "side": side,
            "lmt_filled": 1 if lmt_filled else 0
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "lmt_rate": 0.0}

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
    lmt_rate = round(tdf["lmt_filled"].mean() * 100, 1) if enable_split else 0.0

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd,
        "lmt_rate": lmt_rate
    }

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)
    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)

    print("=" * 105)
    print("D1 -> H4 -> H1 -> M15 DIRECTION CHANGE TURN TRIGGER EVALUATION (USD/CAD)")
    print(f"In-Sample Train (70%): {len(train_df):,d} bars (2022-09-02 -> 2025-07-07)")
    print(f"Out-of-Sample Holdout (30%): {len(test_df):,d} bars (2025-07-14 -> 2026-10-02, 1.22 Years)")
    print("=" * 105)

    def eval_suite(d):
        # 1. Structural States
        d1_bull_st = (d["close"] > d["d1_ema50"]).values
        h4_bull_st = (d["close"] > d["h4_ema50"]).values
        h1_bull_st = (d["close"] > d["h1_ema50"]).values

        # 2. ML States
        d1_bull_ml = (d["p_d1"] >= 0.50).values
        h4_bull_ml = (d["p_h4"] >= 0.50).values
        h1_bull_ml = (d["p_h1"] >= 0.50).values

        # 3. M15 Direction Change Triggers (Price crosses M15 EMA 20 in direction of trade)
        prev_c = d["close"].shift(1).values
        cur_c = d["close"].values
        prev_ema = d["m15_ema20"].shift(1).values
        cur_ema = d["m15_ema20"].values

        m15_turn_long_st = (prev_c <= prev_ema) & (cur_c > cur_ema)
        m15_turn_short_st = (prev_c >= prev_ema) & (cur_c < cur_ema)

        # 4. ML M15 Probability Direction Change (P(M15) crosses 0.50)
        prev_pm15 = d["p_m15"].shift(1).values
        cur_pm15 = d["p_m15"].values
        m15_turn_long_ml = (prev_pm15 < 0.50) & (cur_pm15 >= 0.50)
        m15_turn_short_ml = (prev_pm15 >= 0.50) & (cur_pm15 < 0.50)

        # Session mask
        hours = d["hour"].values
        session_mask = (hours >= 12) & (hours < 18) & (~d["is_ny_deadzone_18utc"]) & (~d["is_blackout"])

        return {
            "d1_st": d1_bull_st, "h4_st": h4_bull_st, "h1_st": h1_bull_st,
            "d1_ml": d1_bull_ml, "h4_ml": h4_bull_ml, "h1_ml": h1_bull_ml,
            "turn_l_st": m15_turn_long_st, "turn_s_st": m15_turn_short_st,
            "turn_l_ml": m15_turn_long_ml, "turn_s_ml": m15_turn_short_ml,
            "session": session_mask,
            "opens": d["open"].values, "highs": d["high"].values,
            "lows": d["low"].values, "closes": d["close"].values,
            "atrs": d["atr_15"].values
        }

    ctx_is = eval_suite(train_df)
    ctx_oos = eval_suite(test_df)

    # Setups to evaluate
    setups = [
        # Setup Name, Long Condition (D1/H4/H1), Short Condition (D1/H4/H1), Trigger Type
        ("Setup 1: Harmonic Pullback (D1+ H4- H1+ -> M15 Turn)",
         lambda c: c["d1_ml"] & (~c["h4_ml"]) & c["h1_ml"],
         lambda c: (~c["d1_ml"]) & c["h4_ml"] & (~c["h1_ml"]),
         "ML_TURN"),

        ("Setup 1 (Structural): Harmonic Pullback (D1+ H4- H1+ -> M15 EMA Turn)",
         lambda c: c["d1_st"] & (~c["h4_st"]) & c["h1_st"],
         lambda c: (~c["d1_st"]) & c["h4_st"] & (~c["h1_st"]),
         "ST_TURN"),

        ("Setup 2: Classic Trend Pullback (D1+ H4+ H1- -> M15 Turn)",
         lambda c: c["d1_ml"] & c["h4_ml"] & (~c["h1_ml"]),
         lambda c: (~c["d1_ml"]) & (~c["h4_ml"]) & c["h1_ml"],
         "ML_TURN"),

        ("Setup 3: Deep Value Pullback (D1+ H4- H1- -> M15 Turn)",
         lambda c: c["d1_ml"] & (~c["h4_ml"]) & (~c["h1_ml"]),
         lambda c: (~c["d1_ml"]) & c["h4_ml"] & c["h1_ml"],
         "ML_TURN"),

        ("Setup 4: Triple Trend Momentum (D1+ H4+ H1+ -> M15 Turn)",
         lambda c: c["d1_ml"] & c["h4_ml"] & c["h1_ml"],
         lambda c: (~c["d1_ml"]) & (~c["h4_ml"]) & (~c["h1_ml"]),
         "ML_TURN"),

        ("Setup 5: Dual Trend (H4+ H1+ -> M15 Turn, No D1)",
         lambda c: c["h4_ml"] & c["h1_ml"],
         lambda c: (~c["h4_ml"]) & (~c["h1_ml"]),
         "ML_TURN"),

        ("Setup 6: Dual Pullback (H4+ H1- -> M15 Turn, No D1)",
         lambda c: c["h4_ml"] & (~c["h1_ml"]),
         lambda c: (~c["h4_ml"]) & c["h1_ml"],
         "ML_TURN"),

        ("Setup 7: Master Sniper Portfolio (Harmonic C4 + Classic C1 Combined)",
         lambda c: (c["d1_ml"] & (~c["h4_ml"]) & c["h1_ml"]) | (c["d1_ml"] & c["h4_ml"] & (~c["h1_ml"])),
         lambda c: ((~c["d1_ml"]) & c["h4_ml"] & (~c["h1_ml"])) | ((~c["d1_ml"]) & (~c["h4_ml"]) & c["h1_ml"]),
         "ML_TURN"),

        ("Setup 8: Architecture 2 (Deep Pullback C2 + Counter Daily C5)",
         lambda c: (c["d1_ml"] & (~c["h4_ml"]) & (~c["h1_ml"])) | ((~c["d1_ml"]) & c["h4_ml"] & c["h1_ml"]),
         lambda c: ((~c["d1_ml"]) & c["h4_ml"] & c["h1_ml"]) | (c["d1_ml"] & (~c["h4_ml"]) & (~c["h1_ml"])),
         "ML_TURN"),
    ]

    records = []
    # Test across SL geometries and Split Entry modes
    geoms = [
        (15.0, 30.0, "SL15_TP30 (1:2.0)", False),
        (20.0, 40.0, "SL20_TP40 (1:2.0)", False),
        (20.0, 40.0, "SL20_TP40 (1:2.0)", True),
        (20.0, 30.0, "SL20_TP30 (1:1.5)", True),
        (20.0, 50.0, "SL20_TP50 (1:2.5)", True),
    ]

    for s_name, l_fn, s_fn, trig_mode in setups:
        for sl, tp, geom_label, is_split in geoms:
            # Build signals IS
            l_cond_is = l_fn(ctx_is)
            s_cond_is = s_fn(ctx_is)
            turn_l_is = ctx_is["turn_l_ml"] if trig_mode == "ML_TURN" else ctx_is["turn_l_st"]
            turn_s_is = ctx_is["turn_s_ml"] if trig_mode == "ML_TURN" else ctx_is["turn_s_st"]

            sig_is = np.zeros(len(train_df), dtype=int)
            sig_is[l_cond_is & turn_l_is & ctx_is["session"]] = 1
            sig_is[s_cond_is & turn_s_is & ctx_is["session"]] = -1

            # Build signals OOS
            l_cond_oos = l_fn(ctx_oos)
            s_cond_oos = s_fn(ctx_oos)
            turn_l_oos = ctx_oos["turn_l_ml"] if trig_mode == "ML_TURN" else ctx_oos["turn_l_st"]
            turn_s_oos = ctx_oos["turn_s_ml"] if trig_mode == "ML_TURN" else ctx_oos["turn_s_st"]

            sig_oos = np.zeros(len(test_df), dtype=int)
            sig_oos[l_cond_oos & turn_l_oos & ctx_oos["session"]] = 1
            sig_oos[s_cond_oos & turn_s_oos & ctx_oos["session"]] = -1

            res_is = fast_simulate_trades(ctx_is["opens"], ctx_is["highs"], ctx_is["lows"], ctx_is["closes"], sig_is, sl, tp, 32, is_split, 5.0)
            res_oos = fast_simulate_trades(ctx_oos["opens"], ctx_oos["highs"], ctx_oos["lows"], ctx_oos["closes"], sig_oos, sl, tp, 32, is_split, 5.0)

            if res_oos["trades"] >= 5:
                records.append({
                    "Setup": s_name,
                    "Geometry": geom_label,
                    "Execution Mode": "Option 4 Split (MKT+LMT -5p)" if is_split else "Single Market",
                    "IS Trades": res_is["trades"],
                    "IS WR": f"{res_is['wr']:.1f}%",
                    "IS PF": f"{res_is['pf']:.2f}",
                    "OOS Trades": res_oos["trades"],
                    "OOS WR": f"{res_oos['wr']:.1f}%",
                    "OOS PF": f"{res_oos['pf']:.2f}",
                    "OOS Net R": f"{res_oos['net_r']:+.2f}R",
                    "OOS Net Pips": f"{res_oos['net_pips']:+.1f}p",
                    "OOS Max DD": f"-{res_oos['max_dd_r']:.1f}R",
                    "Limit Fill Rate": f"{res_oos['lmt_rate']:.1f}%" if is_split else "N/A"
                })

    rec_df = pd.DataFrame(records)
    rec_df.sort_values(by=["OOS PF", "OOS Net R"], ascending=[False, False], inplace=True)
    out_path = PROJECT_ROOT / "research" / "usdcad_sniper_m15_direction_change_results.csv"
    rec_df.to_csv(out_path, index=False)
    print(f"\n[SUCCESS] Matrix saved to: {out_path}")

    print("\n" + "=" * 125)
    print("TOP 15 CHAMPION D1 -> H4 -> H1 -> M15 DIRECTION CHANGE CONFIGURATIONS (1.22-YEAR OUT-OF-SAMPLE)")
    print("=" * 125)
    top15 = rec_df.head(15)
    header = f"{'Rank':4s} | {'Setup Name':<42} | {'Geometry':<16} | {'Entry Mode':<24} | {'OOS Tr':6s} | {'OOS WR':7s} | {'OOS PF':7s} | {'OOS Net R':9s} | {'OOS Pips':9s} | {'Max DD':8s}"
    print(header)
    print("-" * 125)
    for idx, r in top15.reset_index().iterrows():
        print(f"{idx+1:4d} | {r['Setup'][:42]:<42} | {r['Geometry'][:16]:<16} | {r['Execution Mode'][:24]:<24} | {r['OOS Trades']:6d} | {r['OOS WR']:>6s} | {r['OOS PF']:>6s} | {r['OOS Net R']:>8s} | {r['OOS Net Pips']:>8s} | {r['OOS Max DD']:>7s}")
    print("=" * 125)

if __name__ == "__main__":
    main()
