"""
USD/CAD: Testing Concrete Mechanics to Reliably Capture a 2.5 ATR Move from 4+ ATR Swings
========================================================================================
Tests 5 distinct institutional entry and filtering mechanics:

Strategy 1: Pro-Trend Sweep + M15 Turn Trigger (SL 1.8x ATR / TP 2.5x ATR)
Strategy 2: Volatility Squeeze (atr_ratio < 0.90) + Pro-Trend Sweep + M15 Turn
Strategy 3: Option 4 Split Entry (50% Mkt + 50% Limit @ -0.5 ATR discount) into Pro-Trend Sweep
Strategy 4: Deep H1 Pullback into H4 Tide (Bull-Bull-Bear -> M15 Turn) targeting 2.5 ATR
Strategy 5: Oil Tailwind Concordance + Liquidity Sweep + M15 Turn targeting 2.5 ATR

Evaluates across:
- All Data (101,463 bars / 4.08 Years)
- In-Sample (70,544 bars / 2.85 Years)
- Out-of-Sample Holdout (30,439 bars / 1.22 Years)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_VAL = 1.2 / PIP_MULT

def fast_simulate_split_and_mkt(
    opens, highs, lows, closes, atrs, signals,
    sl_mult=1.8, tp_mult=2.5, lmt_mult=0.5, max_hold_bars=32, is_split=False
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
        lmt_offset = lmt_mult * cur_atr

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
            lmt_entry = p_open - lmt_offset + SPREAD_VAL
            lmt_sl = mkt_sl
            lmt_tp = mkt_tp
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL
            lmt_entry = p_open + lmt_offset
            lmt_sl = mkt_sl
            lmt_tp = mkt_tp

        lmt_filled = False
        mkt_r = 0.0
        lmt_r = 0.0
        exit_bar = e_bar + max_hold_bars
        exit_reason = "MAX_HOLD"

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            # Check limit fill
            if is_split and not lmt_filled:
                if side == 1 and cur_l <= (lmt_entry - SPREAD_VAL):
                    lmt_filled = True
                elif side == -1 and (cur_h + SPREAD_VAL) >= lmt_entry:
                    lmt_filled = True

            # Check SL / TP
            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_r = -1.0
                    lmt_r = -1.0 if lmt_filled else 0.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    lmt_r = (tp_mult + lmt_mult) / sl_mult if lmt_filled else 0.0
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_r = -1.0
                    lmt_r = -1.0 if lmt_filled else 0.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    lmt_r = (tp_mult + lmt_mult) / sl_mult if lmt_filled else 0.0
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff_mkt = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + SPREAD_VAL))
            mkt_r = diff_mkt / sl_dist
            if lmt_filled:
                diff_lmt = (final_c - lmt_entry) if side == 1 else (lmt_entry - (final_c + SPREAD_VAL))
                lmt_r = diff_lmt / sl_dist
            else:
                lmt_r = 0.0

        if is_split:
            total_r = (0.5 * mkt_r) + (0.5 * lmt_r if lmt_filled else 0.0)
            trade_win = 1 if total_r > 0 else 0
        else:
            total_r = mkt_r
            trade_win = 1 if mkt_r > 0 else 0

        trades.append({
            "net_r": total_r,
            "pips": total_r * sl_dist * PIP_MULT,
            "win": trade_win,
            "exit_reason": exit_reason,
            "lmt_filled": lmt_filled if is_split else False,
            "side": side
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "lmt_rate": 0.0, "df": pd.DataFrame()}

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
    lmt_rate = round(tdf["lmt_filled"].mean() * 100, 1) if is_split else 0.0

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "lmt_rate": lmt_rate,
        "df": tdf
    }

def main():
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    test_mask = (df["split_set"] == "TEST_30")
    train_mask = (df["split_set"] == "TRAIN_70")

    # Features
    l_sw = (df["is_long_sweep"] == 1).values
    s_sw = (df["is_short_sweep"] == 1).values
    p_sm1 = df["p_sm1"].values
    p_m3 = df["p_m3"].values
    p_h4 = df["p_h4"].values
    p_d1 = df["p_d1"].values
    p_h1 = df["p_h1"].values
    oil_tw = df["oil_tailwind"].values
    atr_ratio = df["atr_ratio"].values
    session = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])

    # M15 Candle Turn (Close in direction of trade)
    cur_c = df["close"].values
    cur_o = df["open"].values
    m15_green = (cur_c > cur_o)
    m15_red = (cur_c < cur_o)

    # Multi-Timeframe Alignment
    d1_bull = (p_d1 >= 0.50)
    h4_bull = (p_h4 >= 0.50)
    h1_bull = (p_h1 >= 0.50)

    # Define test strategies
    strategies = [
        # (Name, Long Signal, Short Signal, SL_ATR, TP_ATR, is_split)
        ("1. Pro-Trend Sweep + M15 Turn (Market Entry | SL 1.8x / TP 2.5x ATR)",
         l_sw & (p_sm1 >= 0.38) & h4_bull & m15_green & session,
         s_sw & (p_sm1 >= 0.38) & (~h4_bull) & m15_red & session,
         1.8, 2.5, False),

        ("2. Pro-Trend Sweep + Option 4 Split Entry (50% Mkt + 50% Lmt @ -0.5 ATR)",
         l_sw & (p_sm1 >= 0.38) & h4_bull & m15_green & session,
         s_sw & (p_sm1 >= 0.38) & (~h4_bull) & m15_red & session,
         1.8, 2.5, True),

        ("3. Volatility Squeeze Sweep (atr_ratio < 0.90) + H4 Tide + M15 Turn",
         l_sw & (p_sm1 >= 0.38) & (atr_ratio < 0.90) & h4_bull & m15_green & session,
         s_sw & (p_sm1 >= 0.38) & (atr_ratio < 0.90) & (~h4_bull) & m15_red & session,
         1.8, 2.5, False),

        ("4. Oil Tailwind Concordance + Pro-Trend Sweep + M15 Turn",
         l_sw & (p_sm1 >= 0.38) & h4_bull & (oil_tw >= 0.0) & m15_green & session,
         s_sw & (p_sm1 >= 0.38) & (~h4_bull) & (oil_tw >= 0.001) & m15_red & session,
         1.8, 2.5, False),

        ("5. Deep H1 Pullback Dip (Bull-Bull-Bear BUY) targeting 2.5 ATR",
         d1_bull & h4_bull & (~h1_bull) & m15_green & (oil_tw >= 0.0) & session,
         (~d1_bull) & (~h4_bull) & h1_bull & m15_red & (oil_tw >= 0.001) & session,
         1.8, 2.5, False),

        ("6. Deep H1 Pullback Dip + Option 4 Split Entry (-0.5 ATR Limit)",
         d1_bull & h4_bull & (~h1_bull) & m15_green & (oil_tw >= 0.0) & session,
         (~d1_bull) & (~h4_bull) & h1_bull & m15_red & (oil_tw >= 0.001) & session,
         1.8, 2.5, True),

        ("7. Master Sweep + Oil Tailwind + Option 4 Split Entry (SL 1.8x / TP 2.5x)",
         l_sw & (p_sm1 >= 0.38) & h4_bull & (oil_tw >= 0.0) & m15_green & session,
         s_sw & (p_sm1 >= 0.38) & (~h4_bull) & (oil_tw >= 0.001) & m15_red & session,
         1.8, 2.5, True),
    ]

    records = []
    print("=" * 125)
    print("USD/CAD: TESTING CONCRETE IDEAS TO RELIABLY CAPTURE 2.5 ATR FROM 4+ ATR SWINGS")
    print("=" * 125)

    for name, l_sig, s_sig, sl_a, tp_a, is_sp in strategies:
        sig = np.zeros(n, dtype=int)
        sig[l_sig] = 1
        sig[s_sig] = -1

        # All data
        res_all = fast_simulate_split_and_mkt(opens, highs, lows, closes, atrs, sig, sl_mult=sl_a, tp_mult=tp_a, lmt_mult=0.5, max_hold_bars=32, is_split=is_sp)

        # OOS
        sub_oos = df[test_mask].copy().reset_index(drop=True)
        sig_oos = np.zeros(len(sub_oos), dtype=int)
        sig_oos[l_sig[test_mask]] = 1
        sig_oos[s_sig[test_mask]] = -1
        res_oos = fast_simulate_split_and_mkt(
            sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
            sig_oos, sl_mult=sl_a, tp_mult=tp_a, lmt_mult=0.5, max_hold_bars=32, is_split=is_sp
        )

        records.append({
            "Idea / Strategy Setup": name,
            "All Trades": res_all["trades"],
            "All Win Rate": f"{res_all['wr']}%",
            "All Profit Factor": res_all["pf"],
            "All Net Return": f"{res_all['net_r']:+.2f}R",
            "All Max DD": f"-{res_all['max_dd']}R",
            "OOS Trades": res_oos["trades"],
            "OOS Win Rate": f"{res_oos['wr']}%",
            "OOS Profit Factor": res_oos["pf"],
            "OOS Net Return": f"{res_oos['net_r']:+.2f}R",
            "OOS Max DD": f"-{res_oos['max_dd']}R",
            "Limit Fill Rate": f"{res_all['lmt_rate']}%" if is_sp else "N/A"
        })

    res_df = pd.DataFrame(records)
    print(res_df[["Idea / Strategy Setup", "All Trades", "All Win Rate", "All Profit Factor", "All Net Return", "All Max DD"]].to_string(index=False))
    print("\nOUT-OF-SAMPLE PERFORMANCE:")
    print(res_df[["Idea / Strategy Setup", "OOS Trades", "OOS Win Rate", "OOS Profit Factor", "OOS Net Return", "OOS Max DD", "Limit Fill Rate"]].to_string(index=False))

    res_df.to_csv(PROJECT_ROOT / "research" / "usdcad_2_5_atr_capture_results.csv", index=False)
    print(f"\nSaved results to: research/usdcad_2_5_atr_capture_results.csv")

if __name__ == "__main__":
    main()
