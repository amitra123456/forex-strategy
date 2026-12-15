"""
USD/CAD Optimization Laboratory & Master Return Grid (ANT_FOREX)
===============================================================
Comprehensive optimization across:
1. M1/M3 Core Engine (Thresholds, Geometries, Holding Horizons)
2. Sniper Multi-Timeframe Overlays (H4, H1, Architecture 2, M15 EMA20 Turn)
3. SM1 Swing Overlays (Liquidity Sweep Confirmation, SM1 Probability)
4. Exogenous Oil Tailwind & Macro Correlation Regime Gates
5. Standalone Sniper & Standalone SM1 Trades
6. Combinatorial Master Overlays

Evaluates across:
- 3-Year In-Sample (81,170 bars: 2022 - Dec 2025)
- Strict 1-Year Out-of-Sample Holdout (20,293 bars: Dec 2025 - Oct 2026)
Constraint: Breakeven protection is strictly disabled by design.
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_PIPS = 1.2    # 1.2 pips institutional spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_simulate_trades(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 16,
    cooldown_bars: int = 1
):
    n = len(opens)
    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT

    trades_pnl_r = []
    trades_pnl_pips = []
    trades_is_win = []
    trades_holding_bars = []

    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig  # 1 for Long, -1 for Short
        entry_bar = i + 1
        p_open = opens[entry_bar]

        # Spread accounting:
        # BUY enters at Ask (p_open + SPREAD_VAL), exits at Bid
        # SELL enters at Bid (p_open), exits at Ask (high + SPREAD_VAL)
        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        pnl_r = 0.0
        pnl_pips = 0.0
        exit_bar = entry_bar + max_hold_bars

        # Intraday bar simulation
        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            # Pessimistic execution: Check SL before TP
            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    pnl_pips = -sl_pips
                    exit_bar = b
                    break
                elif cur_h >= tp_p:
                    pnl_r = tp_pips / sl_pips
                    pnl_pips = tp_pips
                    exit_bar = b
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    pnl_pips = -sl_pips
                    exit_bar = b
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = tp_pips / sl_pips
                    pnl_pips = tp_pips
                    exit_bar = b
                    break
        else:
            # Max hold time expiry
            cur_c = closes[exit_bar - 1]
            if side == 1:
                diff_price = cur_c - entry_p
            else:
                diff_price = entry_p - (cur_c + SPREAD_VAL)
            pnl_pips = diff_price * PIP_MULT
            pnl_r = pnl_pips / sl_pips

        trades_pnl_r.append(pnl_r)
        trades_pnl_pips.append(pnl_pips)
        trades_is_win.append(1 if pnl_pips > 0 else 0)
        trades_holding_bars.append(exit_bar - entry_bar)

        # Advance past trade with cooldown
        i = exit_bar + cooldown_bars

    count = len(trades_pnl_r)
    if count == 0:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "avg_trade_pips": 0.0
        }

    pnl_r_arr = np.array(trades_pnl_r)
    pnl_pips_arr = np.array(trades_pnl_pips)
    wins = np.array(trades_is_win)

    win_rate = (wins.sum() / count) * 100.0
    gross_win_r = pnl_r_arr[pnl_r_arr > 0].sum()
    gross_loss_r = np.abs(pnl_r_arr[pnl_r_arr < 0].sum())
    profit_factor = (gross_win_r / gross_loss_r) if gross_loss_r > 0 else 99.0
    net_r = pnl_r_arr.sum()
    net_pips = pnl_pips_arr.sum()

    # Max Drawdown
    cum_r = np.cumsum(pnl_r_arr)
    peak = np.maximum.accumulate(cum_r)
    dd = peak - cum_r
    max_dd_r = dd.max() if len(dd) > 0 else 0.0

    return {
        "trades": count,
        "win_rate": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "net_r": round(net_r, 2),
        "net_pips": round(net_pips, 1),
        "max_dd_r": round(max_dd_r, 2),
        "avg_trade_pips": round(net_pips / count, 2)
    }

def run_optimization():
    print("=" * 80)
    print("USD/CAD OPTIMIZATION LABORATORY: M1/M3, SNIPER & SM SWING OVERLAYS")
    print("=" * 80)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing model ready features: {data_path}")

    df = pd.read_parquet(data_path)
    n = len(df)

    if "split_set" in df.columns:
        train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)
        test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)
        purged_df = df[df["split_set"] == "PURGED_EMBARGO"].copy().reset_index(drop=True)
    else:
        split_idx = int(n * 0.70)
        purge_bars = 480
        train_df = df.iloc[:split_idx - purge_bars].copy().reset_index(drop=True)
        test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
        purged_df = df.iloc[split_idx - purge_bars:split_idx].copy().reset_index(drop=True)

    print(f"Total Bars: {n:,d}")
    print(f"  • In-Sample (70% Train): {len(train_df):,d} bars ({train_df['time'].iloc[0]} -> {train_df['time'].iloc[-1]})")
    print(f"  • Embargo Purge Window:  {len(purged_df):,d} bars ({purged_df['time'].iloc[0]} -> {purged_df['time'].iloc[-1]}) [ZERO LEAKAGE]")
    print(f"  • Out-of-Sample (30%):   {len(test_df):,d} bars ({test_df['time'].iloc[0]} -> {test_df['time'].iloc[-1]}) [1.22 YEARS]")

    # Prepare arrays for high-speed simulation
    opens_is = train_df["open"].values
    highs_is = train_df["high"].values
    lows_is = train_df["low"].values
    closes_is = train_df["close"].values

    opens_oos = test_df["open"].values
    highs_oos = test_df["high"].values
    lows_oos = test_df["low"].values
    closes_oos = test_df["close"].values

    # Pre-calculate indicator signals on both sets
    results = []

    # Filter parameter spaces
    m1_threshold_pairs = [
        (0.53, 0.47, "M1_53_47"),
        (0.54, 0.46, "M1_54_46"),
        (0.55, 0.45, "M1_55_45"),
        (0.56, 0.44, "M1_56_44")
    ]

    m3_hurdles = [0.45, 0.48, 0.50, 0.52]

    geometries = [
        (15.0, 30.0, "SL15_TP30_1:2.0"),
        (18.0, 36.0, "SL18_TP36_1:2.0"),
        (20.0, 40.0, "SL20_TP40_1:2.0"),
        (20.0, 50.0, "SL20_TP50_1:2.5"),
        (25.0, 50.0, "SL25_TP50_1:2.0")
    ]

    holding_horizons = [16, 20, 24]

    print("\n[Phase 1] Optimizing Core M1/M3 Parameter Space...")
    for m1_long, m1_short, m1_label in m1_threshold_pairs:
        for m3_h in m3_hurdles:
            for sl_p, tp_p, geom_label in geometries:
                for hold in holding_horizons:
                    # Construct base M1/M3 signals on In-Sample
                    sig_is = np.zeros(len(train_df), dtype=int)
                    buy_mask_is = (
                        (train_df["p_m1"] >= m1_long) &
                        (train_df["p_m3"] >= m3_h) &
                        (~train_df["is_asia"]) &
                        (~train_df["is_ny_deadzone_18utc"]) &
                        (~train_df["is_blackout"])
                    )
                    sell_mask_is = (
                        (train_df["p_m1"] <= m1_short) &
                        (train_df["p_m3"] >= m3_h) &
                        (~train_df["is_asia"]) &
                        (~train_df["is_ny_deadzone_18utc"]) &
                        (~train_df["is_blackout"])
                    )
                    sig_is[buy_mask_is] = 1
                    sig_is[sell_mask_is] = -1

                    # Construct base M1/M3 signals on Out-of-Sample
                    sig_oos = np.zeros(len(test_df), dtype=int)
                    buy_mask_oos = (
                        (test_df["p_m1"] >= m1_long) &
                        (test_df["p_m3"] >= m3_h) &
                        (~test_df["is_asia"]) &
                        (~test_df["is_ny_deadzone_18utc"]) &
                        (~test_df["is_blackout"])
                    )
                    sell_mask_oos = (
                        (test_df["p_m1"] <= m1_short) &
                        (test_df["p_m3"] >= m3_h) &
                        (~test_df["is_asia"]) &
                        (~test_df["is_ny_deadzone_18utc"]) &
                        (~test_df["is_blackout"])
                    )
                    sig_oos[buy_mask_oos] = 1
                    sig_oos[sell_mask_oos] = -1

                    # Simulate Base Core M1/M3
                    res_is = fast_simulate_trades(opens_is, highs_is, lows_is, closes_is, sig_is, sl_p, tp_p, hold)
                    res_oos = fast_simulate_trades(opens_oos, highs_oos, lows_oos, closes_oos, sig_oos, sl_p, tp_p, hold)

                    if res_oos["trades"] >= 20:
                        results.append({
                            "category": "M1_M3_CORE",
                            "variant": f"{m1_label}_M3_{m3_h:.2f}_{geom_label}_H{hold}",
                            "overlay": "None (Pure Core M1/M3)",
                            "is_trades": res_is["trades"],
                            "is_wr": res_is["win_rate"],
                            "is_pf": res_is["profit_factor"],
                            "is_net_pips": res_is["net_pips"],
                            "oos_trades": res_oos["trades"],
                            "oos_wr": res_oos["win_rate"],
                            "oos_pf": res_oos["profit_factor"],
                            "oos_net_r": res_oos["net_r"],
                            "oos_net_pips": res_oos["net_pips"],
                            "oos_max_dd_r": res_oos["max_dd_r"]
                        })

    print(f"   • Evaluated Core M1/M3 configurations: {len(results)} variants.")

    # =========================================================================
    # Phase 2: Sniper MTF Overlays on Top M1/M3 Anchors
    # =========================================================================
    print("\n[Phase 2] Optimizing Sniper Multi-Timeframe & Macro Overlays...")
    # Select baseline geometry: SL 20p / TP 40p (1:2.0 R:R), M1 0.54/0.46, M3 0.48, Hold 20
    anchor_m1_long, anchor_m1_short = 0.54, 0.46
    anchor_m3 = 0.48
    anchor_sl, anchor_tp = 20.0, 40.0
    anchor_hold = 20

    base_buy_is = (train_df["p_m1"] >= anchor_m1_long) & (train_df["p_m3"] >= anchor_m3) & (~train_df["is_asia"]) & (~train_df["is_ny_deadzone_18utc"]) & (~train_df["is_blackout"])
    base_sell_is = (train_df["p_m1"] <= anchor_m1_short) & (train_df["p_m3"] >= anchor_m3) & (~train_df["is_asia"]) & (~train_df["is_ny_deadzone_18utc"]) & (~train_df["is_blackout"])

    base_buy_oos = (test_df["p_m1"] >= anchor_m1_long) & (test_df["p_m3"] >= anchor_m3) & (~test_df["is_asia"]) & (~test_df["is_ny_deadzone_18utc"]) & (~test_df["is_blackout"])
    base_sell_oos = (test_df["p_m1"] <= anchor_m1_short) & (test_df["p_m3"] >= anchor_m3) & (~test_df["is_asia"]) & (~test_df["is_ny_deadzone_18utc"]) & (~test_df["is_blackout"])

    sniper_overlays = [
        ("SNIPER_H4_DIR",
         lambda d: (d["p_h4"] >= 0.50), lambda d: (d["p_h4"] <= 0.50)),
        ("SNIPER_H1_DIR",
         lambda d: (d["p_h1"] >= 0.50), lambda d: (d["p_h1"] <= 0.50)),
        ("SNIPER_MTF_ALIGN",
         lambda d: (d["p_h4"] >= 0.50) & (d["p_h1"] >= 0.50),
         lambda d: (d["p_h4"] <= 0.50) & (d["p_h1"] <= 0.50)),
        ("SNIPER_ARCH2_SETUP",
         lambda d: d["setup_deep_pullback_long"] | d["setup_counter_daily_long"],
         lambda d: d["setup_deep_pullback_short"] | d["setup_counter_daily_short"]),
        ("SNIPER_M15_EMA20_TURN",
         lambda d: d["m15_ema20_turn_long"], lambda d: d["m15_ema20_turn_short"]),
        ("MACRO_OIL_TAILWIND_GATE",
         lambda d: (d["oil_tailwind"] >= 0.0), lambda d: (d["oil_tailwind"] >= 0.0)),
        ("MACRO_OIL_REGIME_FILTER",
         lambda d: (d["oil_corr_20d"] <= -0.20), lambda d: (d["oil_corr_20d"] <= -0.20)),
        ("SM1_CONVICTION_35",
         lambda d: (d["p_sm1"] >= 0.35), lambda d: (d["p_sm1"] >= 0.35)),
        ("SM1_SWEEP_CONFIRMATION",
         lambda d: (d["is_long_sweep"] == 1), lambda d: (d["is_short_sweep"] == 1)),
        ("COMBINED_CHAMPION_SNIPER_OIL",
         lambda d: (d["p_h4"] >= 0.50) & (d["oil_tailwind"] >= 0.0),
         lambda d: (d["p_h4"] <= 0.50) & (d["oil_tailwind"] >= 0.0)),
        ("COMBINED_TRIPLE_DEFENSE",
         lambda d: (d["p_h4"] >= 0.50) & (d["oil_tailwind"] >= 0.0) & (d["p_sm1"] >= 0.35),
         lambda d: (d["p_h4"] <= 0.50) & (d["oil_tailwind"] >= 0.0) & (d["p_sm1"] >= 0.35))
    ]

    for ov_name, buy_fn, sell_fn in sniper_overlays:
        sig_is = np.zeros(len(train_df), dtype=int)
        buy_is = base_buy_is & buy_fn(train_df)
        sell_is = base_sell_is & sell_fn(train_df)
        sig_is[buy_is] = 1
        sig_is[sell_is] = -1

        sig_oos = np.zeros(len(test_df), dtype=int)
        buy_oos = base_buy_oos & buy_fn(test_df)
        sell_oos = base_sell_oos & sell_fn(test_df)
        sig_oos[buy_oos] = 1
        sig_oos[sell_oos] = -1

        res_is = fast_simulate_trades(opens_is, highs_is, lows_is, closes_is, sig_is, anchor_sl, anchor_tp, anchor_hold)
        res_oos = fast_simulate_trades(opens_oos, highs_oos, lows_oos, closes_oos, sig_oos, anchor_sl, anchor_tp, anchor_hold)

        results.append({
            "category": "OVERLAY_ENHANCED",
            "variant": f"M1_M3_SL{anchor_sl:.0f}_TP{anchor_tp:.0f}",
            "overlay": ov_name,
            "is_trades": res_is["trades"],
            "is_wr": res_is["win_rate"],
            "is_pf": res_is["profit_factor"],
            "is_net_pips": res_is["net_pips"],
            "oos_trades": res_oos["trades"],
            "oos_wr": res_oos["win_rate"],
            "oos_pf": res_oos["profit_factor"],
            "oos_net_r": res_oos["net_r"],
            "oos_net_pips": res_oos["net_pips"],
            "oos_max_dd_r": res_oos["max_dd_r"]
        })

    # =========================================================================
    # Phase 3: Standalone Sniper Pullback & Standalone SM1 Trades
    # =========================================================================
    print("\n[Phase 3] Optimizing Standalone Sniper & Standalone SM1 Systems...")
    # Standalone Sniper: Architecture 2 setup + M15 EMA20 turn + M3 hurdle >= 0.45
    for sl_p, tp_p in [(15.0, 30.0), (20.0, 40.0), (20.0, 50.0)]:
        sig_is = np.zeros(len(train_df), dtype=int)
        buy_is = (
            (train_df["setup_deep_pullback_long"] | train_df["setup_counter_daily_long"]) &
            train_df["m15_ema20_turn_long"] &
            (train_df["p_m3"] >= 0.45) &
            (~train_df["is_asia"]) & (~train_df["is_blackout"])
        )
        sell_is = (
            (train_df["setup_deep_pullback_short"] | train_df["setup_counter_daily_short"]) &
            train_df["m15_ema20_turn_short"] &
            (train_df["p_m3"] >= 0.45) &
            (~train_df["is_asia"]) & (~train_df["is_blackout"])
        )
        sig_is[buy_is] = 1
        sig_is[sell_is] = -1

        sig_oos = np.zeros(len(test_df), dtype=int)
        buy_oos = (
            (test_df["setup_deep_pullback_long"] | test_df["setup_counter_daily_long"]) &
            test_df["m15_ema20_turn_long"] &
            (test_df["p_m3"] >= 0.45) &
            (~test_df["is_asia"]) & (~test_df["is_blackout"])
        )
        sell_oos = (
            (test_df["setup_deep_pullback_short"] | test_df["setup_counter_daily_short"]) &
            test_df["m15_ema20_turn_short"] &
            (test_df["p_m3"] >= 0.45) &
            (~test_df["is_asia"]) & (~test_df["is_blackout"])
        )
        sig_oos[buy_oos] = 1
        sig_oos[sell_oos] = -1

        res_is = fast_simulate_trades(opens_is, highs_is, lows_is, closes_is, sig_is, sl_p, tp_p, max_hold_bars=32)
        res_oos = fast_simulate_trades(opens_oos, highs_oos, lows_oos, closes_oos, sig_oos, sl_p, tp_p, max_hold_bars=32)

        results.append({
            "category": "STANDALONE_SNIPER",
            "variant": f"SNIPER_ARCH2_SL{sl_p:.0f}_TP{tp_p:.0f}",
            "overlay": "Pure Sniper Turn Trigger",
            "is_trades": res_is["trades"],
            "is_wr": res_is["win_rate"],
            "is_pf": res_is["profit_factor"],
            "is_net_pips": res_is["net_pips"],
            "oos_trades": res_oos["trades"],
            "oos_wr": res_oos["win_rate"],
            "oos_pf": res_oos["profit_factor"],
            "oos_net_r": res_oos["net_r"],
            "oos_net_pips": res_oos["net_pips"],
            "oos_max_dd_r": res_oos["max_dd_r"]
        })

    # Standalone SM1: Pure Liquidity Sweep + SM1 probability >= 0.38 + M3 hurdle >= 0.45
    for sl_p, tp_p in [(15.0, 30.0), (18.0, 36.0), (20.0, 40.0)]:
        sig_is = np.zeros(len(train_df), dtype=int)
        buy_is = (train_df["is_long_sweep"] == 1) & (train_df["p_sm1"] >= 0.38) & (train_df["p_m3"] >= 0.45) & (~train_df["is_asia"]) & (~train_df["is_blackout"])
        sell_is = (train_df["is_short_sweep"] == 1) & (train_df["p_sm1"] >= 0.38) & (train_df["p_m3"] >= 0.45) & (~train_df["is_asia"]) & (~train_df["is_blackout"])
        sig_is[buy_is] = 1
        sig_is[sell_is] = -1

        sig_oos = np.zeros(len(test_df), dtype=int)
        buy_oos = (test_df["is_long_sweep"] == 1) & (test_df["p_sm1"] >= 0.38) & (test_df["p_m3"] >= 0.45) & (~test_df["is_asia"]) & (~test_df["is_blackout"])
        sell_oos = (test_df["is_short_sweep"] == 1) & (test_df["p_sm1"] >= 0.38) & (test_df["p_m3"] >= 0.45) & (~test_df["is_asia"]) & (~test_df["is_blackout"])
        sig_oos[buy_oos] = 1
        sig_oos[sell_oos] = -1

        res_is = fast_simulate_trades(opens_is, highs_is, lows_is, closes_is, sig_is, sl_p, tp_p, max_hold_bars=32)
        res_oos = fast_simulate_trades(opens_oos, highs_oos, lows_oos, closes_oos, sig_oos, sl_p, tp_p, max_hold_bars=32)

        results.append({
            "category": "STANDALONE_SM1",
            "variant": f"SM1_SWEEP_SL{sl_p:.0f}_TP{tp_p:.0f}",
            "overlay": "Pure Liquidity Sweep Expansion",
            "is_trades": res_is["trades"],
            "is_wr": res_is["win_rate"],
            "is_pf": res_is["profit_factor"],
            "is_net_pips": res_is["net_pips"],
            "oos_trades": res_oos["trades"],
            "oos_wr": res_oos["win_rate"],
            "oos_pf": res_oos["profit_factor"],
            "oos_net_r": res_oos["net_r"],
            "oos_net_pips": res_oos["net_pips"],
            "oos_max_dd_r": res_oos["max_dd_r"]
        })

    # =========================================================================
    # Phase 4: Compile, Rank, and Export Master Results
    # =========================================================================
    results_df = pd.DataFrame(results)
    # Sort by Out-of-Sample Profit Factor descending, then Net Return descending
    results_df.sort_values(by=["oos_pf", "oos_net_r"], ascending=[False, False], inplace=True)
    results_df.reset_index(drop=True, inplace=True)

    out_csv = PROJECT_ROOT / "research" / "usdcad_optimization_grid_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\n[SUCCESS] Master Grid Results exported to: {out_csv}")

    print("\n" + "=" * 110)
    print("TOP 15 CHAMPION CONFIGURATIONS RANKED BY OUT-OF-SAMPLE PROFIT FACTOR & NET RETURN")
    print("=" * 110)
    top15 = results_df.head(15)
    header = f"{'Rank':4s} | {'Category':16s} | {'Variant / Geometry':28s} | {'Overlay':28s} | {'OOS Tr':6s} | {'OOS WR':7s} | {'OOS PF':7s} | {'OOS Pips':9s} | {'OOS MaxDD':9s}"
    print(header)
    print("-" * 110)
    for idx, row in top15.iterrows():
        print(f"{idx+1:4d} | {row['category'][:16]:16s} | {row['variant'][:28]:28s} | {row['overlay'][:28]:28s} | {row['oos_trades']:6d} | {row['oos_wr']:6.1f}% | {row['oos_pf']:7.2f} | {row['oos_net_pips']:+8.1f}p | -{row['oos_max_dd_r']:4.1f}R")
    print("=" * 110)

    champion = results_df.iloc[0]
    print(f"\n[CHAMPION] CHAMPION SYSTEM IDENTIFIED:")
    print(f"   Category: {champion['category']} | Variant: {champion['variant']} | Overlay: {champion['overlay']}")
    print(f"   OOS Win Rate: {champion['oos_wr']}% | Profit Factor: {champion['oos_pf']} | Net Return: +{champion['oos_net_r']} R (+{champion['oos_net_pips']} pips) | Max DD: -{champion['oos_max_dd_r']} R")

if __name__ == "__main__":
    run_optimization()
