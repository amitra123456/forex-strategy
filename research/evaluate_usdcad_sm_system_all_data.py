"""
USD/CAD SM (Swing / Liquidity Sweep) System: Comprehensive Stats Across All Historical Data
==========================================================================================
Evaluates the SM system across all 101,463 bars (4.08 Years: Sept 2022 - Oct 2026):
1. Current Production/Config Baseline:
   - Signal: Liquidity Sweep (is_long_sweep / is_short_sweep)
   - Gate: SM1 Probability hurdle + M3 Confluence hurdle
   - Geometry: SL 18p / TP 36p (1:2 R:R) & Dynamic ATR
   - Session: Active trading hours (excluding Asian dead zone & major blackouts)
2. Partitioned Stats:
   - OVERALL ALL DATA (101,463 bars, 4.08 Years)
   - IN-SAMPLE (70,544 bars, 2.85 Years)
   - OUT-OF-SAMPLE HOLDOUT (30,439 bars, 1.22 Years)
3. Metrics:
   - Total Trades, Wins, Losses, Win Rate, Profit Factor, Net Return (R), Net Pips, Max Drawdown
   - Long vs Short breakdown
   - Average hold duration, Exit reasons (TP, SL, Max-Hold)
4. Parameter & Overlay Explorations:
   - Geometry Grid: Fixed Pips vs Dynamic ATR
   - SM1 Probability Thresholds (0.35, 0.38, 0.40, 0.42)
   - Macro/MTF Overlays (D1, H4, H1)
   - M15 Candle Turn Confirmation
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_simulate_sm_trades(
    opens, highs, lows, closes, atrs, signals,
    sl_mode="PIPS", sl_val=18.0, tp_val=36.0, max_hold_bars=32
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

        if sl_mode == "PIPS":
            sl_dist = sl_val / PIP_MULT
            tp_dist = tp_val / PIP_MULT
            sl_pips = sl_val
            tp_pips = tp_val
            rr_ratio = tp_val / sl_val
        else: # DYNAMIC_ATR
            sl_dist = sl_val * cur_atr
            tp_dist = tp_val * cur_atr
            sl_pips = sl_dist * PIP_MULT
            tp_pips = tp_dist * PIP_MULT
            rr_ratio = tp_val / sl_val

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
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print("=" * 115)
    print("USD/CAD SM (SWING LIQUIDITY SWEEP) SYSTEM: FULL HISTORICAL STATS AUDIT")
    print(f"Total Dataset: {len(df):,d} bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")
    print("=" * 115)

    # Subsets
    train_mask = (df["split_set"] == "TRAIN_70")
    test_mask = (df["split_set"] == "TEST_30")

    # Base conditions
    session_allowed = (~df["is_asia"]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])
    
    # Baseline signals from dual_config / optimize_usdcad_ecosystem:
    # Liquidity Sweep + P(SM1) >= 0.38 + P(M3) >= 0.45
    sm1_thr = 0.38
    m3_thr = 0.45

    base_buy = (df["is_long_sweep"] == 1) & (df["p_sm1"] >= sm1_thr) & (df["p_m3"] >= m3_thr) & session_allowed
    base_sell = (df["is_short_sweep"] == 1) & (df["p_sm1"] >= sm1_thr) & (df["p_m3"] >= m3_thr) & session_allowed

    # 1. EVALUATE BASELINE CONFIGURATION ACROSS SPLITS
    print("\n" + "=" * 115)
    print("1. CURRENT PRODUCTION BASELINE STATS (SL 18p / TP 36p, Max Hold 32b, SM1 >= 0.38, M3 >= 0.45)")
    print("=" * 115)

    splits = [
        ("ALL DATA (4.08 Years, 101,463 bars)", np.ones(len(df), dtype=bool)),
        ("IN-SAMPLE (2.85 Years, 70,544 bars)", train_mask),
        ("OUT-OF-SAMPLE (1.22 Years, 30,439 bars)", test_mask)
    ]

    baseline_stats = []
    for s_name, s_mask in splits:
        sub_df = df[s_mask].copy().reset_index(drop=True)
        opens = sub_df["open"].values
        highs = sub_df["high"].values
        lows = sub_df["low"].values
        closes = sub_df["close"].values
        atrs = sub_df["atr_15"].values

        sig = np.zeros(len(sub_df), dtype=int)
        sig[base_buy[s_mask].values] = 1
        sig[base_sell[s_mask].values] = -1

        res = fast_simulate_sm_trades(opens, highs, lows, closes, atrs, sig, sl_mode="PIPS", sl_val=18.0, tp_val=36.0, max_hold_bars=32)
        tdf = res["df"]

        l_cnt = len(tdf[tdf["side"] == 1]) if len(tdf) > 0 else 0
        s_cnt = len(tdf[tdf["side"] == -1]) if len(tdf) > 0 else 0
        l_wr = round(tdf[tdf["side"] == 1]["win"].mean() * 100, 1) if l_cnt > 0 else 0.0
        s_wr = round(tdf[tdf["side"] == -1]["win"].mean() * 100, 1) if s_cnt > 0 else 0.0
        
        tp_exits = (tdf["exit_reason"] == "TP").sum() if len(tdf) > 0 else 0
        sl_exits = (tdf["exit_reason"] == "SL").sum() if len(tdf) > 0 else 0
        mh_exits = (tdf["exit_reason"] == "MAX_HOLD").sum() if len(tdf) > 0 else 0
        avg_bars = round(tdf["bars_held"].mean(), 1) if len(tdf) > 0 else 0.0

        baseline_stats.append({
            "Horizon / Split": s_name,
            "Total Trades": res["trades"],
            "Win Rate": f"{res['wr']}%",
            "Profit Factor": res["pf"],
            "Net Return": f"{res['net_r']:+.2f}R",
            "Net Pips": f"{res['net_pips']:+.1f}p",
            "Max DD": f"-{res['max_dd']}R",
            "Longs (Tr/WR)": f"{l_cnt} ({l_wr}%)",
            "Shorts (Tr/WR)": f"{s_cnt} ({s_wr}%)",
            "Exit Breakdown (TP/SL/MH)": f"{tp_exits} / {sl_exits} / {mh_exits}",
            "Avg Hold": f"{avg_bars}b ({avg_bars*15/60:.1f}h)"
        })

    b_df = pd.DataFrame(baseline_stats)
    print(b_df[["Horizon / Split", "Total Trades", "Win Rate", "Profit Factor", "Net Return", "Net Pips", "Max DD", "Longs (Tr/WR)", "Shorts (Tr/WR)"]].to_string(index=False))
    print("\nExit Execution Detail:")
    print(b_df[["Horizon / Split", "Total Trades", "Exit Breakdown (TP/SL/MH)", "Avg Hold"]].to_string(index=False))

    # 2. EXPLORE GEOMETRIES ACROSS ALL DATA
    print("\n" + "=" * 115)
    print("2. GEOMETRY & TARGET MODE COMPARISON OVER ALL DATA (101,463 BARS)")
    print("=" * 115)

    geometries = [
        # (Label, Mode, SL, TP, Hold)
        ("Fixed Pips: SL 15p / TP 30p (1:2.0 R:R)", "PIPS", 15.0, 30.0, 32),
        ("Fixed Pips: SL 18p / TP 36p (1:2.0 R:R) [Current]", "PIPS", 18.0, 36.0, 32),
        ("Fixed Pips: SL 20p / TP 40p (1:2.0 R:R)", "PIPS", 20.0, 40.0, 32),
        ("Fixed Pips: SL 18p / TP 45p (1:2.5 R:R)", "PIPS", 18.0, 45.0, 32),
        ("Fixed Pips: SL 20p / TP 50p (1:2.5 R:R)", "PIPS", 20.0, 50.0, 40),
        ("Dynamic ATR: SL 1.5x / TP 3.0x (1:2.0 R:R)", "ATR", 1.5, 3.0, 32),
        ("Dynamic ATR: SL 2.0x / TP 4.0x (1:2.0 R:R)", "ATR", 2.0, 4.0, 32),
        ("Dynamic ATR: SL 2.0x / TP 5.0x (1:2.5 R:R)", "ATR", 2.0, 5.0, 40),
        ("Dynamic ATR: SL 1.5x / TP 3.75x (1:2.5 R:R)", "ATR", 1.5, 3.75, 36),
    ]

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values

    sig_all = np.zeros(len(df), dtype=int)
    sig_all[base_buy.values] = 1
    sig_all[base_sell.values] = -1

    geo_records = []
    for g_label, g_mode, g_sl, g_tp, g_hold in geometries:
        res = fast_simulate_sm_trades(opens, highs, lows, closes, atrs, sig_all, sl_mode=g_mode, sl_val=g_sl, tp_val=g_tp, max_hold_bars=g_hold)
        
        # Also run OOS only
        sub_oos = df[test_mask].copy().reset_index(drop=True)
        sig_oos = np.zeros(len(sub_oos), dtype=int)
        sig_oos[base_buy[test_mask].values] = 1
        sig_oos[base_sell[test_mask].values] = -1
        res_oos = fast_simulate_sm_trades(
            sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
            sig_oos, sl_mode=g_mode, sl_val=g_sl, tp_val=g_tp, max_hold_bars=g_hold
        )

        geo_records.append({
            "Geometry Variant": g_label,
            "All Trades": res["trades"],
            "All WR": f"{res['wr']}%",
            "All PF": res["pf"],
            "All Net R": f"{res['net_r']:+.2f}R",
            "All Pips": f"{res['net_pips']:+.1f}p",
            "All Max DD": f"-{res['max_dd']}R",
            "OOS WR": f"{res_oos['wr']}%",
            "OOS PF": res_oos["pf"],
            "OOS Net R": f"{res_oos['net_r']:+.2f}R"
        })

    geo_df = pd.DataFrame(geo_records)
    print(geo_df.to_string(index=False))

    # 3. EXPLORE CONFLUENCE GATES & MTF FILTERS ACROSS ALL DATA
    print("\n" + "=" * 115)
    print("3. SM1 HURDLE & CONFLUENCE GATES AUDIT OVER ALL DATA")
    print("=" * 115)

    d1_bull = (df["p_d1"] >= 0.50).values
    h4_bull = (df["p_h4"] >= 0.50).values
    h1_bull = (df["p_h1"] >= 0.50).values

    # M15 Turns
    prev_c = df["close"].shift(1).values
    cur_c = df["close"].values
    prev_o = df["open"].shift(1).values
    cur_o = df["open"].values
    m15_green = (cur_c > cur_o)
    m15_red = (cur_c < cur_o)

    l_sw = (df["is_long_sweep"] == 1).values
    s_sw = (df["is_short_sweep"] == 1).values
    p_sm1 = df["p_sm1"].values
    p_m3 = df["p_m3"].values
    oil_tw = df["oil_tailwind"].values

    filter_tests = [
        ("A. Baseline (SM1 >= 0.38, M3 >= 0.45)",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed,
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed),

        ("B. Higher SM1 Hurdle (SM1 >= 0.40, M3 >= 0.45)",
         l_sw & (p_sm1 >= 0.40) & (p_m3 >= 0.45) & session_allowed,
         s_sw & (p_sm1 >= 0.40) & (p_m3 >= 0.45) & session_allowed),

        ("C. High Conviction SM1 (SM1 >= 0.42, M3 >= 0.45)",
         l_sw & (p_sm1 >= 0.42) & (p_m3 >= 0.45) & session_allowed,
         s_sw & (p_sm1 >= 0.42) & (p_m3 >= 0.45) & session_allowed),

        ("D. Baseline + D1 Macro Anchor (D1 Bull for BUY / Bear for SELL)",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & d1_bull,
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & (~d1_bull)),

        ("E. Baseline + H4 Swing Tide (H4 Bull for BUY / Bear for SELL)",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & h4_bull,
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & (~h4_bull)),

        ("F. Baseline + Dual MTF (D1 + H4 Aligned)",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & d1_bull & h4_bull,
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & (~d1_bull) & (~h4_bull)),

        ("G. Baseline + M15 Candle Turn (Green for BUY / Red for SELL)",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & m15_green,
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & m15_red),

        ("H. Baseline + Oil Tailwind Gate (tailwind >= 0)",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & (oil_tw >= 0.0),
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & (oil_tw >= 0.001)),

        ("I. Master SM1: H4 Swing Tide + Oil Tailwind + M15 Candle Turn",
         l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & h4_bull & (oil_tw >= 0.0) & m15_green,
         s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & session_allowed & (~h4_bull) & (oil_tw >= 0.001) & m15_red),
    ]

    filt_records = []
    for f_label, f_buy, f_sell in filter_tests:
        sig_f = np.zeros(len(df), dtype=int)
        sig_f[f_buy.values] = 1
        sig_f[f_sell.values] = -1
        res = fast_simulate_sm_trades(opens, highs, lows, closes, atrs, sig_f, sl_mode="PIPS", sl_val=18.0, tp_val=36.0, max_hold_bars=32)

        # OOS only
        sub_oos = df[test_mask].copy().reset_index(drop=True)
        sig_oos = np.zeros(len(sub_oos), dtype=int)
        sig_oos[f_buy[test_mask].values] = 1
        sig_oos[f_sell[test_mask].values] = -1
        res_oos = fast_simulate_sm_trades(
            sub_oos["open"].values, sub_oos["high"].values, sub_oos["low"].values, sub_oos["close"].values, sub_oos["atr_15"].values,
            sig_oos, sl_mode="PIPS", sl_val=18.0, tp_val=36.0, max_hold_bars=32
        )

        filt_records.append({
            "Filter Setup": f_label,
            "All Trades": res["trades"],
            "All WR": f"{res['wr']}%",
            "All PF": res["pf"],
            "All Net R": f"{res['net_r']:+.2f}R",
            "All Pips": f"{res['net_pips']:+.1f}p",
            "All Max DD": f"-{res['max_dd']}R",
            "OOS Trades": res_oos["trades"],
            "OOS WR": f"{res_oos['wr']}%",
            "OOS PF": res_oos["pf"],
            "OOS Net R": f"{res_oos['net_r']:+.2f}R"
        })

    filt_df = pd.DataFrame(filt_records)
    print(filt_df.to_string(index=False))

    out_csv = PROJECT_ROOT / "research" / "usdcad_sm_system_all_data_audit.csv"
    filt_df.to_csv(out_csv, index=False)
    print(f"\nSaved SM audit to: {out_csv}")

if __name__ == "__main__":
    main()
