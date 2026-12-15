"""
Comprehensive Backtest: USD/CAD M1/M3 Core Intraday Engine Dynamic ATR Geometries
=================================================================================
Target Geometries Tested (Fixed SL: 2.0x ATR):
- TP: 2.2x ATR (1:1.10 R:R)
- TP: 2.4x ATR (1:1.20 R:R)
- TP: 2.6x ATR (1:1.30 R:R)
- TP: 2.8x ATR (1:1.40 R:R)
- TP: 3.0x ATR (1:1.50 R:R - Baseline)

Execution Modes:
1. Standard M1/M3 (H4 Trend Overlay + Oil Tailwind Gate)
2. MTF M1/M3 (D1 Macro Trend + H4 Swing Overlay + Oil Tailwind Gate)
3. Production Defense Mode (50% Midpoint Harvest + 5m Rolling Alpha Exit)

Outputs separated Long and Short statistics, Win Rates, Profit Factors, Net R, Net Pips, Max Drawdown.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_engine(
    df_subset, sl_mult=2.0, tp_mult=2.4, max_hold_bars=16,
    enable_midpoint=False, midpoint_pct=0.50,
    enable_alpha_exit=False, alpha_flip_thr=0.48, grace_bars=1,
    long_thr=0.53, short_thr=0.47, m3_thr=0.48,
    enable_d1_filter=False
):
    n = len(df_subset)
    opens = df_subset["open"].values
    highs = df_subset["high"].values
    lows = df_subset["low"].values
    closes = df_subset["close"].values
    atrs = df_subset["atr_15"].values
    hours = df_subset["hour"].values
    deadzones = df_subset["is_ny_deadzone_18utc"].values
    blackouts = df_subset["is_blackout"].values

    p_m1 = df_subset["p_m1"].values
    p_m3 = df_subset["p_m3"].values
    p_h4 = df_subset["p_h4"].values
    p_d1 = df_subset["p_d1"].values
    oil_tw = df_subset["oil_tailwind"].values

    session_mask = (hours >= 12) & (hours < 18) & (~deadzones) & (~blackouts)

    # Base conditions
    long_m1 = (p_m1 >= long_thr)
    short_m1 = (p_m1 <= short_thr)
    m3_pass = (p_m3 >= m3_thr)
    oil_pass = (oil_tw >= 0.0)

    # Trend overlays
    h4_long = (p_h4 >= 0.50)
    h4_short = (p_h4 <= 0.50)

    if enable_d1_filter:
        d1_long = (p_d1 >= 0.50)
        d1_short = (p_d1 <= 0.50)
        raw_longs = session_mask & long_m1 & m3_pass & oil_pass & h4_long & d1_long
        raw_shorts = session_mask & short_m1 & m3_pass & oil_pass & h4_short & d1_short
    else:
        raw_longs = session_mask & long_m1 & m3_pass & oil_pass & h4_long
        raw_shorts = session_mask & short_m1 & m3_pass & oil_pass & h4_short

    signals = np.zeros(n, dtype=int)
    signals[raw_longs] = 1
    signals[raw_shorts] = -1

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

        midpoint_pips = midpoint_pct * tp_pips
        pnl_r = 0.0
        exit_bar = e_bar + max_hold_bars
        exit_reason = "MAX_HOLD"

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            cur_c = closes[b]
            bars_held = b - e_bar

            # 1. SL Check
            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break

            # 2. TP Check
            if side == 1:
                if cur_h >= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break

            # Floating profit check
            cur_gain_pips = ((cur_c - entry_p) * PIP_MULT) if side == 1 else ((entry_p - (cur_c + SPREAD_VAL)) * PIP_MULT)
            float_r = cur_gain_pips / sl_pips

            # 3. Midpoint Alpha Exit (50% TP harvest)
            if enable_midpoint and cur_gain_pips >= midpoint_pips:
                pnl_r = float_r
                exit_bar = b
                exit_reason = "MIDPOINT_TP"
                break

            # 4. 5m Rolling Alpha Exit
            if enable_alpha_exit and bars_held >= grace_bars:
                p_m1_now = p_m1[b]
                conviction_flipped = (side == 1 and p_m1_now <= alpha_flip_thr) or (side == -1 and p_m1_now >= (1.0 - alpha_flip_thr))
                if conviction_flipped and (float_r >= 0.0 or cur_gain_pips >= -5.0):
                    pnl_r = float_r
                    exit_bar = b
                    exit_reason = "ALPHA_FLIP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            if side == 1:
                diff = final_c - entry_p
            else:
                diff = entry_p - (final_c + SPREAD_VAL)
            pnl_r = diff / sl_dist

        trades.append({
            "net_r": pnl_r,
            "pips": pnl_r * sl_pips,
            "win": 1 if pnl_r > 0 else 0,
            "side": side,
            "exit_reason": exit_reason,
            "atr_pips": cur_atr * PIP_MULT,
            "sl_pips": sl_pips,
            "tp_pips": tp_pips
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "df": pd.DataFrame()}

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

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd,
        "df": tdf
    }

def calc_stats(sub_df):
    if len(sub_df) == 0:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0
    cnt = len(sub_df)
    w = sub_df[sub_df["net_r"] > 0]["net_r"].sum()
    l = abs(sub_df[sub_df["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(sub_df["win"].mean() * 100, 1)
    net_r = round(sub_df["net_r"].sum(), 2)
    net_pips = round(sub_df["pips"].sum(), 1)
    cum = sub_df["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    return cnt, wr, pf, net_r, net_pips, max_dd

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)
    train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)

    tp_targets = [2.2, 2.4, 2.6, 2.8, 3.0]
    sl_target = 2.0

    print("=" * 115)
    print("USD/CAD M1/M3 CORE INTRADAY ENGINE: 2.0 ATR STOP vs [2.2, 2.4, 2.6, 2.8, 3.0] ATR TP BACKTEST")
    print(f"Out-of-Sample Holdout: {len(test_df):,d} bars (1.22 Years, 2025-07-14 to 2026-10-02)")
    print("=" * 115)

    all_rows = []

    # 1. Test across configurations
    configs = [
        ("A. Pure SL/TP (H4 Trend Overlay)", False, False, False),
        ("B. Production Defenses (Midpoint 50% + 5m Alpha Exit)", True, True, False),
        ("C. MTF-Enhanced (D1 + H4 Trend Alignment)", False, False, True),
    ]

    for cfg_label, en_mid, en_alpha, en_d1 in configs:
        for tp in tp_targets:
            rr = tp / sl_target
            res = simulate_engine(
                test_df, sl_mult=sl_target, tp_mult=tp, max_hold_bars=16,
                enable_midpoint=en_mid, enable_alpha_exit=en_alpha, enable_d1_filter=en_d1
            )
            tdf = res["df"]
            longs = tdf[tdf["side"] == 1] if len(tdf) > 0 else pd.DataFrame()
            shorts = tdf[tdf["side"] == -1] if len(tdf) > 0 else pd.DataFrame()

            l_cnt, l_wr, l_pf, l_r, l_pips, l_dd = calc_stats(longs)
            s_cnt, s_wr, s_pf, s_r, s_pips, s_dd = calc_stats(shorts)

            all_rows.append({
                "Configuration": cfg_label,
                "TP ATR": f"{tp:.1f}x",
                "SL ATR": f"{sl_target:.1f}x",
                "R:R": f"1:{rr:.2f}",
                "Total Trades": res["trades"],
                "Total WR": f"{res['wr']}%",
                "Total PF": res["pf"],
                "Total Net R": f"{res['net_r']:+.2f}R",
                "Total Pips": f"{res['net_pips']:+.1f}p",
                "Max DD": f"-{res['max_dd_r']}R",
                "Long Trades": l_cnt,
                "Long WR": f"{l_wr}%",
                "Long PF": l_pf,
                "Long Net R": f"{l_r:+.2f}R",
                "Long Pips": f"{l_pips:+.1f}p",
                "Short Trades": s_cnt,
                "Short WR": f"{s_wr}%",
                "Short PF": s_pf,
                "Short Net R": f"{s_r:+.2f}R",
                "Short Pips": f"{s_pips:+.1f}p",
            })

    res_df = pd.DataFrame(all_rows)
    out_csv = PROJECT_ROOT / "research" / "usdcad_m1_m3_requested_atr_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved results to {out_csv}")

    pd.set_option("display.max_columns", 18)
    pd.set_option("display.width", 1000)
    print(res_df[["Configuration", "TP ATR", "R:R", "Total Trades", "Total WR", "Total PF", "Total Net R", "Total Pips", "Long Net R", "Short Net R"]].to_string())

if __name__ == "__main__":
    main()
