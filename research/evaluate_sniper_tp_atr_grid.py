"""
USD/CAD Sniper System: Comprehensive TP ATR Sweep
=================================================
Compares TP ATR multipliers: 3.0x, 3.5x, 4.0x, 4.5x, and 5.0x ATR
Across:
- SL = 2.0x ATR (Current Baseline) and SL = 2.5x ATR
- Out-of-Sample (1.22 Years) and Full 4.5-Year History
- Option 4 Split (50% Market + 50% Limit -0.5x ATR discount) vs Market Only
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_atr_trades(
    opens, highs, lows, closes, atrs, signals,
    sl_atr_mult=2.0, tp_atr_mult=5.0, lmt_atr_mult=0.5,
    max_hold_bars=32, enable_split=True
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
        cur_atr = atrs[i]

        if cur_atr <= 0 or np.isnan(cur_atr):
            cur_atr = 0.00078

        sl_dist = sl_atr_mult * cur_atr
        tp_dist = tp_atr_mult * cur_atr
        offset_dist = lmt_atr_mult * cur_atr

        sl_pips = sl_dist * PIP_MULT
        tp_pips = tp_dist * PIP_MULT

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

            # Check limit order fill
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
                    mkt_pnl_r = tp_atr_mult / sl_atr_mult
                    exit_bar = b
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_pnl_r = tp_atr_mult / sl_atr_mult
                    exit_bar = b
                    break
        else:
            # Expiry
            cur_c = closes[exit_bar - 1]
            if side == 1:
                diff = cur_c - mkt_entry
            else:
                diff = mkt_entry - (cur_c + SPREAD_VAL)
            mkt_pnl_r = diff / sl_dist

        # If limit was filled, calculate its PnL
        if enable_split and lmt_filled:
            if side == 1:
                lmt_sl_dist = lmt_entry - lmt_sl
                if cur_l <= mkt_sl:
                    lmt_pnl_r = -1.0
                elif cur_h >= mkt_tp:
                    lmt_pnl_r = (mkt_tp - lmt_entry) / lmt_sl_dist if lmt_sl_dist > 0 else (tp_atr_mult / sl_atr_mult)
                else:
                    lmt_pnl_r = (closes[exit_bar - 1] - lmt_entry) / lmt_sl_dist if lmt_sl_dist > 0 else 0.0
            else:
                lmt_sl_dist = lmt_sl - lmt_entry
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    lmt_pnl_r = -1.0
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    lmt_pnl_r = (lmt_entry - mkt_tp) / lmt_sl_dist if lmt_sl_dist > 0 else (tp_atr_mult / sl_atr_mult)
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
            "lmt_filled": 1 if lmt_filled else 0,
            "atr_pips": cur_atr * PIP_MULT,
            "sl_pips": sl_pips,
            "tp_pips": tp_pips
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "lmt_rate": 0.0, "avg_atr": 0.0, "avg_sl": 0.0, "avg_tp": 0.0, "exp_r": 0.0}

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
    avg_atr = round(tdf["atr_pips"].mean(), 1)
    avg_sl = round(tdf["sl_pips"].mean(), 1)
    avg_tp = round(tdf["tp_pips"].mean(), 1)
    exp_r = round(tdf["net_r"].mean(), 3)

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd,
        "lmt_rate": lmt_rate,
        "avg_atr": avg_atr,
        "avg_sl": avg_sl,
        "avg_tp": avg_tp,
        "exp_r": exp_r
    }

def get_signals(d):
    d1_bull = (d["p_d1"] >= 0.50).values
    h4_bull = (d["p_h4"] >= 0.50).values
    h1_bull = (d["p_h1"] >= 0.50).values
    prev_pm15 = d["p_m15"].shift(1).values
    cur_pm15 = d["p_m15"].values
    turn_l = (prev_pm15 < 0.50) & (cur_pm15 >= 0.50)
    turn_s = (prev_pm15 >= 0.50) & (cur_pm15 < 0.50)
    hours = d["hour"].values
    session = (hours >= 12) & (hours < 18) & (~d["is_ny_deadzone_18utc"]) & (~d["is_blackout"])

    c4_long = d1_bull & (~h4_bull) & h1_bull & turn_l & session
    c4_short = (~d1_bull) & h4_bull & (~h1_bull) & turn_s & session
    c1_short = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & session
    c1_long = d1_bull & h4_bull & (~h1_bull) & turn_l & session

    comb_long = (c4_long | c1_long)
    comb_short = (c4_short | c1_short)

    sig_c4_long = np.zeros(len(d), dtype=int)
    sig_c4_long[c4_long] = 1

    sig_c4_short = np.zeros(len(d), dtype=int)
    sig_c4_short[c4_short] = -1

    sig_c1_short = np.zeros(len(d), dtype=int)
    sig_c1_short[c1_short] = -1

    sig_comb = np.zeros(len(d), dtype=int)
    sig_comb[comb_long] = 1
    sig_comb[comb_short] = -1

    return {
        "c4_long": sig_c4_long,
        "c4_short": sig_c4_short,
        "c1_short": sig_c1_short,
        "comb": sig_comb,
        "opens": d["open"].values, "highs": d["high"].values,
        "lows": d["low"].values, "closes": d["close"].values,
        "atrs": d["atr_15"].values
    }

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)
    all_df = df.copy().reset_index(drop=True)

    ctx_oos = get_signals(test_df)
    ctx_all = get_signals(all_df)

    tp_mults = [3.0, 3.5, 4.0, 4.5, 5.0]
    sl_mults = [2.0, 2.5]

    datasets = [
        ("Out-of-Sample (1.22Y)", ctx_oos),
        ("Full 4.5Y History", ctx_all)
    ]

    records = []

    for ds_label, ctx in datasets:
        for sl_m in sl_mults:
            for tp_m in tp_mults:
                rr_str = f"1:{tp_m / sl_m:.2f}"
                geom_label = f"SL {sl_m:.1f}x / TP {tp_m:.1f}x ({rr_str})"
                lmt_m = 0.5 if sl_m == 2.0 else 0.6

                # Split Entry
                res_split = simulate_atr_trades(
                    ctx["opens"], ctx["highs"], ctx["lows"], ctx["closes"],
                    ctx["atrs"], ctx["comb"], sl_atr_mult=sl_m, tp_atr_mult=tp_m, lmt_atr_mult=lmt_m,
                    enable_split=True
                )

                # Market Only
                res_mkt = simulate_atr_trades(
                    ctx["opens"], ctx["highs"], ctx["lows"], ctx["closes"],
                    ctx["atrs"], ctx["comb"], sl_atr_mult=sl_m, tp_atr_mult=tp_m, lmt_atr_mult=lmt_m,
                    enable_split=False
                )

                records.append({
                    "Dataset": ds_label,
                    "SL ATR": f"{sl_m:.1f}x",
                    "TP ATR": f"{tp_m:.1f}x",
                    "R:R": rr_str,
                    "Exec Mode": "Option 4 Split",
                    "Trades": res_split["trades"],
                    "Win Rate": f"{res_split['wr']}%",
                    "PF": res_split["pf"],
                    "Net R": f"+{res_split['net_r']}R" if res_split["net_r"] >= 0 else f"{res_split['net_r']}R",
                    "Net Pips": f"+{res_split['net_pips']}p" if res_split["net_pips"] >= 0 else f"{res_split['net_pips']}p",
                    "Expectancy": f"{res_split['exp_r']:+.3f}R",
                    "Max DD": f"-{res_split['max_dd_r']}R",
                    "Avg SL": f"{res_split['avg_sl']}p",
                    "Avg TP": f"{res_split['avg_tp']}p",
                    "Limit Fill": f"{res_split['lmt_rate']}%"
                })

                records.append({
                    "Dataset": ds_label,
                    "SL ATR": f"{sl_m:.1f}x",
                    "TP ATR": f"{tp_m:.1f}x",
                    "R:R": rr_str,
                    "Exec Mode": "Market Only",
                    "Trades": res_mkt["trades"],
                    "Win Rate": f"{res_mkt['wr']}%",
                    "PF": res_mkt["pf"],
                    "Net R": f"+{res_mkt['net_r']}R" if res_mkt["net_r"] >= 0 else f"{res_mkt['net_r']}R",
                    "Net Pips": f"+{res_mkt['net_pips']}p" if res_mkt["net_pips"] >= 0 else f"{res_mkt['net_pips']}p",
                    "Expectancy": f"{res_mkt['exp_r']:+.3f}R",
                    "Max DD": f"-{res_mkt['max_dd_r']}R",
                    "Avg SL": f"{res_mkt['avg_sl']}p",
                    "Avg TP": f"{res_mkt['avg_tp']}p",
                    "Limit Fill": "N/A"
                })

    res_df = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "research" / "usdcad_sniper_tp_atr_grid_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] Saved comprehensive TP ATR results to: {out_csv}")

    # Print summary tables
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 1000)

    print("\n" + "=" * 120)
    print("USD/CAD SNIPER SYSTEM: TP ATR SWEEP (SL = 2.0x ATR | Option 4 Split Entry)")
    print("=" * 120)
    sub = res_df[(res_df["SL ATR"] == "2.0x") & (res_df["Exec Mode"] == "Option 4 Split")]
    print(sub[["Dataset", "TP ATR", "R:R", "Trades", "Win Rate", "PF", "Net R", "Net Pips", "Expectancy", "Max DD", "Avg SL", "Avg TP", "Limit Fill"]].to_string(index=False))

    print("\n" + "=" * 120)
    print("USD/CAD SNIPER SYSTEM: TP ATR SWEEP (SL = 2.0x ATR | Market Only Entry)")
    print("=" * 120)
    sub_mkt = res_df[(res_df["SL ATR"] == "2.0x") & (res_df["Exec Mode"] == "Market Only")]
    print(sub_mkt[["Dataset", "TP ATR", "R:R", "Trades", "Win Rate", "PF", "Net R", "Net Pips", "Expectancy", "Max DD", "Avg SL", "Avg TP"]].to_string(index=False))

    print("\n" + "=" * 120)
    print("USD/CAD SNIPER SYSTEM: TP ATR SWEEP (SL = 2.5x ATR | Option 4 Split Entry)")
    print("=" * 120)
    sub25 = res_df[(res_df["SL ATR"] == "2.5x") & (res_df["Exec Mode"] == "Option 4 Split")]
    print(sub25[["Dataset", "TP ATR", "R:R", "Trades", "Win Rate", "PF", "Net R", "Net Pips", "Expectancy", "Max DD", "Avg SL", "Avg TP"]].to_string(index=False))

if __name__ == "__main__":
    main()
