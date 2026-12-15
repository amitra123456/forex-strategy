"""
USD/CAD SM System: Entry Timing Delay Analysis (Idea 1 & Idea 2)
===============================================================
Evaluates:
- Idea 1: Pro-Trend Sweep + H4 Swing Tide + M15 Candle Turn (SL 14p / TP 17.5p [2.5 ATR])
- Idea 2: Pro-Trend Sweep + H4 Swing Tide + Oil Tailwind + M15 Candle Turn (SL 14p / TP 17.5p [2.5 ATR])

Entry Timing Variants:
1. Entry 1 candle after signal (Standard: bar i+1 open)
2. Entry 2 candles after signal (Delayed: wait 1 full M15 candle of follow-through, enter at bar i+2 open)
   * Runaway Guard: If price already hit TP during bar i+1, signal expired (do not chase).
   * Stop Guard: If price violated SL during bar i+1, invalid setup (vetoed).
3. Entry 3 candles after signal (Delayed 2 candles, enter at bar i+3 open)

Evaluated across:
- All Data (101,463 bars / 4.08 Years: 2022-2026)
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

def simulate_delayed_entry(
    opens, highs, lows, closes, atrs, signals,
    entry_delay=1, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32
):
    n = len(opens)
    trades = []
    i = 0

    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    rr_ratio = tp_pips / sl_pips

    while i < n - max_hold_bars - entry_delay - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + entry_delay

        # Reference price at signal bar i close
        ref_price = closes[i]

        # Inception boundary check during delay bars [i+1 to e_bar-1]
        # Check if price already ran away into TP or got stopped out before delayed entry
        premature_exit = False
        if entry_delay > 1:
            for d in range(i + 1, e_bar):
                dh = highs[d]
                dl = lows[d]
                if side == 1:
                    # If high reached 2.5 ATR above signal close, runaway -> expired
                    if (dh - ref_price) >= tp_dist:
                        premature_exit = True
                        break
                    # If low fell below SL from signal close, invalidated
                    if (ref_price - dl) >= sl_dist:
                        premature_exit = True
                        break
                else:
                    if (ref_price - dl) >= tp_dist:
                        premature_exit = True
                        break
                    if (dh - ref_price) >= sl_dist:
                        premature_exit = True
                        break

        if premature_exit:
            i += 1
            continue

        # Enter at open of e_bar
        p_open = opens[e_bar]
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
        exit_reason = "MAX_HOLD"

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= tp_p:
                    pnl_r = rr_ratio
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = rr_ratio
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - entry_p) if side == 1 else (entry_p - (final_c + SPREAD_VAL))
            pnl_r = diff / sl_dist

        trades.append({
            "net_r": pnl_r,
            "pips": pnl_r * sl_pips,
            "win": 1 if pnl_r > 0 else 0,
            "side": side,
            "exit_reason": exit_reason,
            "bars_held": exit_bar - e_bar
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "tp_hits": 0, "df": pd.DataFrame()}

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
    tp_hits = (tdf["exit_reason"] == "TP").sum()

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "tp_hits": tp_hits,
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

    l_sw = (df["is_long_sweep"] == 1).values
    s_sw = (df["is_short_sweep"] == 1).values
    p_sm1 = df["p_sm1"].values
    p_m3 = df["p_m3"].values
    p_h4 = df["p_h4"].values
    oil_tw = df["oil_tailwind"].values
    session = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])

    cur_c = df["close"].values
    cur_o = df["open"].values
    m15_green = (cur_c > cur_o)
    m15_red = (cur_c < cur_o)

    # Base Signals
    # Idea 1: Pro-Trend Sweep + H4 Swing Tide + M15 Candle Turn
    idea1_buy = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session
    idea1_sell = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session

    # Idea 2: Pro-Trend Sweep + H4 Swing Tide + Oil Tailwind + M15 Candle Turn
    idea2_buy = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & (oil_tw >= 0.0) & m15_green & session
    idea2_sell = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & (oil_tw >= 0.001) & m15_red & session

    runs = [
        # (Idea Name, Buy Sig, Sell Sig)
        ("Idea 1 (H4 Tide + M15 Turn)", idea1_buy, idea1_sell),
        ("Idea 2 (H4 Tide + Oil Tailwind + M15 Turn)", idea2_buy, idea2_sell),
    ]

    print("=" * 135)
    print("USD/CAD SM SYSTEM: ENTRY TIMING DELAY AUDIT (1 CANDLE vs 2 CANDLES vs 3 CANDLES AFTER SIGNAL)")
    print("Target: 2.5 ATR (17.5 pips) | Stop Loss: 14.0 pips (1:1.25 R:R) | Max Hold: 32 bars (8h)")
    print("=" * 135)

    all_records = []

    for idea_name, b_sig, s_sig in runs:
        sig = np.zeros(n, dtype=int)
        sig[b_sig] = 1
        sig[s_sig] = -1

        for delay in [1, 2, 3]:
            # All data
            res_all = simulate_delayed_entry(opens, highs, lows, closes, atrs, sig, entry_delay=delay, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)

            # In-Sample
            sub_is = df[train_mask].copy().reset_index(drop=True)
            sig_is = np.zeros(len(sub_is), dtype=int)
            sig_is[b_sig[train_mask]] = 1
            sig_is[s_sig[train_mask]] = -1
            res_is = simulate_delayed_entry(
                sub_is["open"].values, sub_is["high"].values, sub_is["low"].values, sub_is["close"].values, sub_is["atr_15"].values,
                sig_is, entry_delay=delay, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32
            )

            # Out-of-Sample
            sub_oos = df[test_mask].copy().reset_index(drop=True)
            sig_oos = np.zeros(len(sub_oos), dtype=int)
            sig_oos[b_sig[test_mask]] = 1
            sig_oos[s_sig[test_mask]] = -1
            res_oos = simulate_delayed_entry(
                sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
                sig_oos, entry_delay=delay, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32
            )

            all_records.append({
                "Strategy": idea_name,
                "Entry Timing": f"{delay} candle{'s' if delay > 1 else ''} after signal (bar i+{delay})",
                "All Trades": res_all["trades"],
                "All Win Rate": f"{res_all['wr']}%",
                "All PF": res_all["pf"],
                "All Net R": f"{res_all['net_r']:+.2f}R",
                "All Net Pips": f"{res_all['net_pips']:+.1f}p",
                "All Max DD": f"-{res_all['max_dd']}R",
                "TP Fill Rate": f"{res_all['tp_hits']}/{res_all['trades']} ({res_all['tp_hits']/res_all['trades']*100:.1f}%)" if res_all["trades"] > 0 else "0%",
                "IS WR / PF": f"{res_is['wr']}% / {res_is['pf']}",
                "IS Net R": f"{res_is['net_r']:+.2f}R",
                "OOS Trades": res_oos["trades"],
                "OOS Win Rate": f"{res_oos['wr']}%",
                "OOS PF": res_oos["pf"],
                "OOS Net R": f"{res_oos['net_r']:+.2f}R",
                "OOS Max DD": f"-{res_oos['max_dd']}R"
            })

    res_df = pd.DataFrame(all_records)
    print("\nOVERALL PERFORMANCE ACROSS ALL DATA (101,463 BARS / 4.08 YEARS):")
    print(res_df[["Strategy", "Entry Timing", "All Trades", "All Win Rate", "All PF", "All Net R", "All Net Pips", "All Max DD", "TP Fill Rate"]].to_string(index=False))

    print("\nIN-SAMPLE (2.85Y) VS OUT-OF-SAMPLE (1.22Y) PERFORMANCE:")
    print(res_df[["Strategy", "Entry Timing", "IS WR / PF", "IS Net R", "OOS Trades", "OOS Win Rate", "OOS PF", "OOS Net R", "OOS Max DD"]].to_string(index=False))

    res_df.to_csv(PROJECT_ROOT / "research" / "usdcad_sm_delay_entry_audit.csv", index=False)
    print(f"\nSaved timing delay audit to: research/usdcad_sm_delay_entry_audit.csv")

if __name__ == "__main__":
    main()
