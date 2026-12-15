"""
USD/CAD Sniper System: Translation of Fixed Pips to Dynamic ATR
=============================================================
1. Measures the entry-time M15 ATR (14-period) during New York active trading hours (12-18 UTC).
2. Calculates exact ATR multipliers corresponding to SL 15p, 20p, TP 30p, 40p, 50p, Limit 5p.
3. Simulates true Dynamic ATR execution where SL = k_sl * ATR_entry, TP = k_tp * ATR_entry,
   and Limit Offset = k_lmt * ATR_entry across the 1.22-Year Out-of-Sample Holdout.
4. Compares Dynamic ATR vs Fixed Pips side-by-side.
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
    sl_atr_mult=2.5, tp_atr_mult=5.0, lmt_atr_mult=0.6,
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
        cur_atr = atrs[i]  # ATR known at signal candle close

        # Guard against zero or NaN ATR
        if cur_atr <= 0 or np.isnan(cur_atr):
            cur_atr = 0.0008  # default 8 pips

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
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "lmt_rate": 0.0, "avg_atr": 0.0, "avg_sl": 0.0, "avg_tp": 0.0}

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
        "avg_tp": avg_tp
    }

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)
    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)

    print("=" * 115)
    print("USD/CAD TRANSLATION OF SL AND TP TO DYNAMIC ATR MULTIPLIERS")
    print(f"Total Bars: {len(df):,d} | In-Sample: {len(train_df):,d} | Out-of-Sample: {len(test_df):,d} (1.22 Years)")
    print("=" * 115)

    # 1. Entry-Time ATR Distribution during Trading Hours (12-18 UTC)
    ny_mask = (df["hour"] >= 12) & (df["hour"] < 18) & (~df["is_ny_deadzone_18utc"])
    ny_atr = df.loc[ny_mask, "atr_15"] * PIP_MULT

    print("\n--- 1. Entry-Time M15 ATR Distribution (New York Hours: 12-18 UTC) ---")
    print(f"Mean ATR:   {ny_atr.mean():.2f} pips")
    print(f"Median ATR: {ny_atr.median():.2f} pips")
    print(f"25th Pct:   {ny_atr.quantile(0.25):.2f} pips (Quiet Market)")
    print(f"75th Pct:   {ny_atr.quantile(0.75):.2f} pips (Active Market)")
    print(f"90th Pct:   {ny_atr.quantile(0.90):.2f} pips (High Volatility Expansion)")

    mean_atr = ny_atr.mean()
    print("\n--- 2. Direct Fixed Pips to ATR Translation ---")
    print(f"At Mean ATR = {mean_atr:.2f} pips:")
    print(f"• Fixed SL 20.0 pips = {20.0 / mean_atr:.2f}x ATR (approximately 2.5x ATR)")
    print(f"• Fixed SL 15.0 pips = {15.0 / mean_atr:.2f}x ATR (approximately 1.85x ATR)")
    print(f"• Fixed TP 40.0 pips = {40.0 / mean_atr:.2f}x ATR (approximately 5.0x ATR, giving 1:2.0 R:R)")
    print(f"• Fixed TP 50.0 pips = {50.0 / mean_atr:.2f}x ATR (approximately 6.25x ATR, giving 1:2.5 R:R)")
    print(f"• Fixed TP 30.0 pips = {30.0 / mean_atr:.2f}x ATR (approximately 3.75x ATR, giving 1:1.5 R:R)")
    print(f"• Limit Offset -5.0 pips = {5.0 / mean_atr:.2f}x ATR (approximately 0.6x ATR discount)")

    # 3. Simulate True Dynamic ATR SL & TP on the 1.22-Year Out-of-Sample Holdout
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

        # Harmonic setups
        c4_long = d1_bull & (~h4_bull) & h1_bull & turn_l & session
        c4_short = (~d1_bull) & h4_bull & (~h1_bull) & turn_s & session

        # Classic pullback setups
        c1_long = d1_bull & h4_bull & (~h1_bull) & turn_l & session
        c1_short = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & session

        # Combined portfolio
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

    ctx_oos = get_signals(test_df)

    atr_geometries = [
        # (Label, SL_ATR, TP_ATR, LMT_ATR, R:R)
        ("Dynamic ATR 2.5x / 5.0x (1:2.0)", 2.5, 5.0, 0.6),
        ("Dynamic ATR 2.5x / 6.25x (1:2.5)", 2.5, 6.25, 0.6),
        ("Dynamic ATR 2.0x / 4.0x (1:2.0)", 2.0, 4.0, 0.5),
        ("Dynamic ATR 2.0x / 5.0x (1:2.5)", 2.0, 5.0, 0.5),
        ("Dynamic ATR 2.0x / 3.0x (1:1.5)", 2.0, 3.0, 0.5),
        ("Dynamic ATR 1.85x / 3.7x (1:2.0)", 1.85, 3.7, 0.5),
    ]

    records = []

    target_signals = [
        ("Long: Bull - Bear - Bull -> Bull", ctx_oos["c4_long"]),
        ("Short: Bear - Bear - Bull -> Bear", ctx_oos["c1_short"]),
        ("Short: Bear - Bull - Bear -> Bear", ctx_oos["c4_short"]),
        ("Master Sniper Combined Portfolio", ctx_oos["comb"]),
    ]

    for s_name, sigs in target_signals:
        for geom_label, sl_m, tp_m, lmt_m in atr_geometries:
            # Test Split Entry
            res_split = simulate_atr_trades(
                ctx_oos["opens"], ctx_oos["highs"], ctx_oos["lows"], ctx_oos["closes"],
                ctx_oos["atrs"], sigs, sl_atr_mult=sl_m, tp_atr_mult=tp_m, lmt_atr_mult=lmt_m,
                enable_split=True
            )
            # Test Single Market
            res_mkt = simulate_atr_trades(
                ctx_oos["opens"], ctx_oos["highs"], ctx_oos["lows"], ctx_oos["closes"],
                ctx_oos["atrs"], sigs, sl_atr_mult=sl_m, tp_atr_mult=tp_m, lmt_atr_mult=lmt_m,
                enable_split=False
            )

            records.append({
                "Setup": s_name,
                "ATR Geometry": geom_label,
                "Exec Mode": "Option 4 Split",
                "Trades": res_split["trades"],
                "Win Rate": f"{res_split['wr']}%",
                "PF": res_split["pf"],
                "Net R": f"+{res_split['net_r']}R" if res_split["net_r"] >= 0 else f"{res_split['net_r']}R",
                "Net Pips": f"+{res_split['net_pips']}p" if res_split["net_pips"] >= 0 else f"{res_split['net_pips']}p",
                "Max DD": f"-{res_split['max_dd_r']}R",
                "Avg SL (pips)": f"{res_split['avg_sl']}p",
                "Avg TP (pips)": f"{res_split['avg_tp']}p",
                "Limit Fill": f"{res_split['lmt_rate']}%"
            })

            records.append({
                "Setup": s_name,
                "ATR Geometry": geom_label,
                "Exec Mode": "Market Only",
                "Trades": res_mkt["trades"],
                "Win Rate": f"{res_mkt['wr']}%",
                "PF": res_mkt["pf"],
                "Net R": f"+{res_mkt['net_r']}R" if res_mkt["net_r"] >= 0 else f"{res_mkt['net_r']}R",
                "Net Pips": f"+{res_mkt['net_pips']}p" if res_mkt["net_pips"] >= 0 else f"{res_mkt['net_pips']}p",
                "Max DD": f"-{res_mkt['max_dd_r']}R",
                "Avg SL (pips)": f"{res_mkt['avg_sl']}p",
                "Avg TP (pips)": f"{res_mkt['avg_tp']}p",
                "Limit Fill": "N/A"
            })

    res_df = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "research" / "usdcad_sniper_dynamic_atr_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved Dynamic ATR results to: {out_csv}")

    # Print top results
    print("\n--- 3. Dynamic ATR Out-of-Sample Results ---")
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 1000)
    print(res_df[res_df["Exec Mode"] == "Option 4 Split"].head(15).to_string())

if __name__ == "__main__":
    main()
