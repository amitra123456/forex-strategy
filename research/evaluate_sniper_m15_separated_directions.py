"""
USD/CAD D1 -> H4 -> H1 -> M15 Directional Separation Evaluation
===============================================================
Evaluates each multi-timeframe directional setup completely SEPARATELY:
- Long Only: Bull - Bear - Bull -> Bull
- Short Only: Bear - Bull - Bear -> Bear
- Long Only: Bull - Bull - Bear -> Bull
- Short Only: Bear - Bear - Bull -> Bear
- Long Only: Bull - Bear - Bear -> Bull
- Short Only: Bear - Bull - Bull -> Bear
- Long Only: Bull - Bull - Bull -> Bull
- Short Only: Bear - Bear - Bear -> Bear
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
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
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

    def eval_suite(d):
        d1_bull_ml = (d["p_d1"] >= 0.50).values
        h4_bull_ml = (d["p_h4"] >= 0.50).values
        h1_bull_ml = (d["p_h1"] >= 0.50).values

        prev_pm15 = d["p_m15"].shift(1).values
        cur_pm15 = d["p_m15"].values
        m15_turn_long_ml = (prev_pm15 < 0.50) & (cur_pm15 >= 0.50)
        m15_turn_short_ml = (prev_pm15 >= 0.50) & (cur_pm15 < 0.50)

        hours = d["hour"].values
        session_mask = (hours >= 12) & (hours < 18) & (~d["is_ny_deadzone_18utc"]) & (~d["is_blackout"])

        return {
            "d1_ml": d1_bull_ml, "h4_ml": h4_bull_ml, "h1_ml": h1_bull_ml,
            "turn_l_ml": m15_turn_long_ml, "turn_s_ml": m15_turn_short_ml,
            "session": session_mask,
            "opens": d["open"].values, "highs": d["high"].values,
            "lows": d["low"].values, "closes": d["close"].values,
        }

    ctx_is = eval_suite(train_df)
    ctx_oos = eval_suite(test_df)

    # Define each individual directional sequence explicitly
    individual_setups = [
        # (Sequence Name, Side, Condition Lambda, Turn Lambda)
        ("Bull - Bear - Bull -> Bull", "LONG",
         lambda c: c["d1_ml"] & (~c["h4_ml"]) & c["h1_ml"],
         lambda c: c["turn_l_ml"]),

        ("Bear - Bull - Bear -> Bear", "SHORT",
         lambda c: (~c["d1_ml"]) & c["h4_ml"] & (~c["h1_ml"]),
         lambda c: c["turn_s_ml"]),

        ("Bull - Bull - Bear -> Bull", "LONG",
         lambda c: c["d1_ml"] & c["h4_ml"] & (~c["h1_ml"]),
         lambda c: c["turn_l_ml"]),

        ("Bear - Bear - Bull -> Bear", "SHORT",
         lambda c: (~c["d1_ml"]) & (~c["h4_ml"]) & c["h1_ml"],
         lambda c: c["turn_s_ml"]),

        ("Bull - Bear - Bear -> Bull", "LONG",
         lambda c: c["d1_ml"] & (~c["h4_ml"]) & (~c["h1_ml"]),
         lambda c: c["turn_l_ml"]),

        ("Bear - Bull - Bull -> Bear", "SHORT",
         lambda c: (~c["d1_ml"]) & c["h4_ml"] & c["h1_ml"],
         lambda c: c["turn_s_ml"]),

        ("Bull - Bull - Bull -> Bull", "LONG",
         lambda c: c["d1_ml"] & c["h4_ml"] & c["h1_ml"],
         lambda c: c["turn_l_ml"]),

        ("Bear - Bear - Bear -> Bear", "SHORT",
         lambda c: (~c["d1_ml"]) & (~c["h4_ml"]) & (~c["h1_ml"]),
         lambda c: c["turn_s_ml"]),
    ]

    geometries = [
        ("SL20_TP40 (1:2.0)", 20.0, 40.0),
        ("SL20_TP50 (1:2.5)", 20.0, 50.0),
        ("SL20_TP30 (1:1.5)", 20.0, 30.0),
    ]

    exec_modes = [
        ("Option 4 Split (MKT+LMT -5p)", True),
        ("Single Market", False),
    ]

    records = []

    for name, side_str, cond_fn, turn_fn in individual_setups:
        # Build signals
        # For IS
        sig_is = np.zeros(len(ctx_is["opens"]), dtype=int)
        cond_is = cond_fn(ctx_is) & turn_fn(ctx_is) & ctx_is["session"]
        sig_is[cond_is] = 1 if side_str == "LONG" else -1

        # For OOS
        sig_oos = np.zeros(len(ctx_oos["opens"]), dtype=int)
        cond_oos = cond_fn(ctx_oos) & turn_fn(ctx_oos) & ctx_oos["session"]
        sig_oos[cond_oos] = 1 if side_str == "LONG" else -1

        for g_name, sl, tp in geometries:
            for em_name, is_split in exec_modes:
                res_is = fast_simulate_trades(
                    ctx_is["opens"], ctx_is["highs"], ctx_is["lows"], ctx_is["closes"],
                    sig_is, sl_pips=sl, tp_pips=tp, enable_split=is_split
                )
                res_oos = fast_simulate_trades(
                    ctx_oos["opens"], ctx_oos["highs"], ctx_oos["lows"], ctx_oos["closes"],
                    sig_oos, sl_pips=sl, tp_pips=tp, enable_split=is_split
                )

                records.append({
                    "Sequence": name,
                    "Side": side_str,
                    "Geometry": g_name,
                    "Execution Mode": em_name,
                    "IS Trades": res_is["trades"],
                    "IS WR": f"{res_is['wr']}%",
                    "IS PF": res_is["pf"],
                    "OOS Trades": res_oos["trades"],
                    "OOS WR": f"{res_oos['wr']}%",
                    "OOS PF": res_oos["pf"],
                    "OOS Net R": f"+{res_oos['net_r']}R" if res_oos["net_r"] >= 0 else f"{res_oos['net_r']}R",
                    "OOS Net Pips": f"+{res_oos['net_pips']}p" if res_oos["net_pips"] >= 0 else f"{res_oos['net_pips']}p",
                    "OOS Max DD": f"-{res_oos['max_dd_r']}R",
                    "Limit Fill Rate": f"{res_oos['lmt_rate']}%" if is_split else "N/A"
                })

    res_df = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "research" / "usdcad_sniper_separated_directional_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Saved separated directional results to {out_csv}")

    # Display clean table
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 1000)
    print(res_df.to_string())

if __name__ == "__main__":
    main()
