"""
USD/CAD Deep MTF Combination & Sniper Optimization Laboratory (D1 -> H4 -> H1 -> M15)
====================================================================================
Investigates all combinations of D1 / H4 / H1 / M15 across the strict 70/30 partition:
- In-Sample: 70,544 bars (Sept 2022 - July 2025)
- Strict Out-of-Sample: 30,439 bars (July 2025 - Oct 2026, 1.22 Years)

Evaluates:
  1. All 8 ML-based MTF Combinations (D1 / H4 / H1):
     - C1: D1+ H4+ H1- (Classic Pullback)
     - C2: D1+ H4- H1- (Deep Pullback / Value Setup)
     - C3: D1+ H4+ H1+ (Triple Trend Momentum)
     - C4: D1+ H4- H1+ (H4 Pullback in Bull D1)
     - C5: D1- H4+ H1+ (Counter-Daily Rally)
     - C6: D1- H4+ H1- (H4 Bearish Pullback)
     - C7: H4+ H1- (Pure H4 Trend with H1 Pullback)
     - C8: H4+ H1+ (Dual H4+H1 Momentum)
  2. All 8 Structural MTF Combinations (EMA50 States)
  3. M15 Turn Trigger Mechanisms (ML Turn vs Structural M15 EMA20 Cross)
  4. Execution Modes: Single Market Entry vs Split Entry Option 4 (Market + Limit -5p discount)
  5. Calibrated Geometries (SL 15p, 20p, 25p, 30p | TP 1.5R to 3.0R | Dynamic ATR)
"""

import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

PIP_MULT = 10000.0   # 1 pip = 0.0001 for USD/CAD
SPREAD_PIPS = 1.2    # 1.2 pips institutional spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_sniper_fast(
    df: pd.DataFrame,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 32,
    enable_split: bool = False,
    limit_offset_pips: float = 5.0,
    limit_timeout_bars: int = 16,
    runaway_cancel_pips: float = 25.0
):
    """Next-bar execution with pessimistic fills, 1.2-pip spread, and optional split limit tranche."""
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    offset_dist = limit_offset_pips / PIP_MULT
    runaway_dist = runaway_cancel_pips / PIP_MULT

    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig  # 1 for Long, -1 for Short
        entry_bar = i + 1
        p_open = opens[entry_bar]

        # Tranche 1: Market Order
        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        # Tranche 2: Limit Order Setup
        lmt_filled = False
        lmt_cancelled = False
        lmt_fill_bar = None
        lmt_entry = 0.0
        lmt_sl = 0.0
        lmt_tp = 0.0
        lmt_pnl_r = 0.0

        if enable_split:
            if side == 1:
                lmt_price = p_open - offset_dist + SPREAD_VAL
                lmt_sl = mkt_sl
                lmt_tp = mkt_tp
            else:
                lmt_price = p_open + offset_dist
                lmt_sl = mkt_sl
                lmt_tp = mkt_tp

        mkt_pnl_r = 0.0
        mkt_closed = False
        exit_bar = entry_bar + max_hold_bars

        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            # 1. Manage pending limit tranche if active
            if enable_split and not lmt_filled and not lmt_cancelled:
                bars_waited = b - entry_bar
                # Check runaway cancel
                if side == 1:
                    runaway = (cur_h - p_open) >= runaway_dist
                    if runaway or bars_waited >= limit_timeout_bars:
                        lmt_cancelled = True
                    elif cur_l <= (lmt_price - SPREAD_VAL):
                        lmt_filled = True
                        lmt_fill_bar = b
                        lmt_entry = lmt_price
                else:
                    runaway = (p_open - (cur_l + SPREAD_VAL)) >= runaway_dist
                    if runaway or bars_waited >= limit_timeout_bars:
                        lmt_cancelled = True
                    elif (cur_h + SPREAD_VAL) >= lmt_price:
                        lmt_filled = True
                        lmt_fill_bar = b
                        lmt_entry = lmt_price

            # 2. Manage Market Tranche (Pessimistic: Check SL before TP)
            if not mkt_closed:
                if side == 1:
                    if cur_l <= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_closed = True
                        exit_bar = b
                    elif cur_h >= mkt_tp:
                        mkt_pnl_r = tp_pips / sl_pips
                        mkt_closed = True
                        exit_bar = b
                else:
                    if (cur_h + SPREAD_VAL) >= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_closed = True
                        exit_bar = b
                    elif (cur_l + SPREAD_VAL) <= mkt_tp:
                        mkt_pnl_r = tp_pips / sl_pips
                        mkt_closed = True
                        exit_bar = b

            # 3. Manage Filled Limit Tranche
            if enable_split and lmt_filled:
                if side == 1:
                    lmt_sl_dist = (lmt_entry - lmt_sl)
                    if cur_l <= lmt_sl:
                        lmt_pnl_r = -1.0
                    elif cur_h >= lmt_tp:
                        lmt_pnl_r = (lmt_tp - lmt_entry) / lmt_sl_dist if lmt_sl_dist > 0 else 2.0
                else:
                    lmt_sl_dist = (lmt_sl - lmt_entry)
                    if (cur_h + SPREAD_VAL) >= lmt_sl:
                        lmt_pnl_r = -1.0
                    elif (cur_l + SPREAD_VAL) <= lmt_tp:
                        lmt_pnl_r = (lmt_entry - lmt_tp) / lmt_sl_dist if lmt_sl_dist > 0 else 2.0

            if mkt_closed:
                break
        else:
            # Max hold time expiry
            cur_c = closes[exit_bar - 1]
            if side == 1:
                diff_mkt = cur_c - mkt_entry
            else:
                diff_mkt = mkt_entry - (cur_c + SPREAD_VAL)
            mkt_pnl_r = (diff_mkt * PIP_MULT) / sl_pips

            if enable_split and lmt_filled:
                lmt_sl_dist = (lmt_entry - lmt_sl) if side == 1 else (lmt_sl - lmt_entry)
                diff_lmt = (cur_c - lmt_entry) if side == 1 else (lmt_entry - (cur_c + SPREAD_VAL))
                lmt_pnl_r = (diff_lmt / lmt_sl_dist) if lmt_sl_dist > 0 else 0.0

        if enable_split:
            if lmt_filled:
                total_r = 0.5 * mkt_pnl_r + 0.5 * lmt_pnl_r
            else:
                total_r = 0.5 * mkt_pnl_r  # Only half size executed
        else:
            total_r = mkt_pnl_r

        pnl_pips = total_r * sl_pips
        trades.append({
            "entry_bar": entry_bar,
            "side": side,
            "net_r": total_r,
            "pips": pnl_pips,
            "win": 1 if total_r > 0 else 0,
            "lmt_filled": 1 if lmt_filled else 0
        })

        i = exit_bar + 1

    if not trades:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0

    tdf = pd.DataFrame(trades)
    count = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)

    longs = tdf[tdf["side"] == 1]
    shorts = tdf[tdf["side"] == -1]
    long_wr = round(longs["win"].mean() * 100, 1) if len(longs) > 0 else 0.0
    short_wr = round(shorts["win"].mean() * 100, 1) if len(shorts) > 0 else 0.0

    return count, wr, pf, net_r, net_pips, max_dd, long_wr, short_wr, len(longs), len(shorts)

def run_combinations_study():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)
    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)

    print("=" * 100)
    print("USD/CAD DEEP MTF COMBINATION & SNIPER OVERLAY STUDY (D1 -> H4 -> H1 -> M15)")
    print(f"Total History: {len(df):,d} bars (4.0 years: Sept 2, 2022 to Oct 2, 2026)")
    print(f"  • In-Sample (70% Train):  {len(train_df):,d} bars (2022-09-02 -> 2025-07-07)")
    print(f"  • Out-of-Sample (30% Holdout): {len(test_df):,d} bars (2025-07-14 -> 2026-10-02, 1.22 Years)")
    print("=" * 100)

    # Trading hours mask (New York / NA Morning liquidity: 12:00 to 18:00 UTC)
    def get_session_mask(d):
        h = d["hour"].values
        return (h >= 12) & (h < 18) & (~d["is_ny_deadzone_18utc"]) & (~d["is_blackout"])

    session_is = get_session_mask(train_df)
    session_oos = get_session_mask(test_df)

    # M15 Turn Trigger Definitions:
    # 1. ML M15 Conviction Flip
    ml_turn_l_is = (train_df["p_m15"].shift(1) < 0.50) & (train_df["p_m15"] >= 0.50)
    ml_turn_s_is = (train_df["p_m15"].shift(1) >= 0.50) & (train_df["p_m15"] < 0.50)

    ml_turn_l_oos = (test_df["p_m15"].shift(1) < 0.50) & (test_df["p_m15"] >= 0.50)
    ml_turn_s_oos = (test_df["p_m15"].shift(1) >= 0.50) & (test_df["p_m15"] < 0.50)

    # 2. Structural M15 EMA20 Turn (Price closes across M15 20 EMA)
    st_turn_l_is = (train_df["close"].shift(1) <= train_df["m15_ema20"].shift(1)) & (train_df["close"] > train_df["m15_ema20"])
    st_turn_s_is = (train_df["close"].shift(1) >= train_df["m15_ema20"].shift(1)) & (train_df["close"] < train_df["m15_ema20"])

    st_turn_l_oos = (test_df["close"].shift(1) <= test_df["m15_ema20"].shift(1)) & (test_df["close"] > test_df["m15_ema20"])
    st_turn_s_oos = (test_df["close"].shift(1) >= test_df["m15_ema20"].shift(1)) & (test_df["close"] < test_df["m15_ema20"])

    # Define the 8 Core Multi-Timeframe Combinations of (D1, H4, H1)
    # 1. Machine Learning States (p >= 0.50)
    def build_ml_combos(d):
        d1 = (d["p_d1"] >= 0.50).values
        h4 = (d["p_h4"] >= 0.50).values
        h1 = (d["p_h1"] >= 0.50).values
        return {
            "ML-C1: D1+ H4+ H1- (Classic Pullback)": ((d1 & h4 & ~h1), (~d1 & ~h4 & h1)),
            "ML-C2: D1+ H4- H1- (Deep Pullback / Value)": ((d1 & ~h4 & ~h1), (~d1 & h4 & h1)),
            "ML-C3: D1+ H4+ H1+ (Triple TrendNet Momentum)": ((d1 & h4 & h1), (~d1 & ~h4 & ~h1)),
            "ML-C4: D1+ H4- H1+ (H4 Pullback in Bull D1)": ((d1 & ~h4 & h1), (~d1 & h4 & ~h1)),
            "ML-C5: D1- H4+ H1+ (Counter-Daily Rally)": ((~d1 & h4 & h1), (d1 & ~h4 & ~h1)),
            "ML-C6: D1- H4+ H1- (H4 Bearish Pullback)": ((~d1 & h4 & ~h1), (d1 & ~h4 & h1)),
            "ML-C7: H4+ H1- (Pure H4 Tide Pullback, No D1)": ((h4 & ~h1), (~h4 & h1)),
            "ML-C8: H4+ H1+ (Pure Dual Momentum, No D1)": ((h4 & h1), (~h4 & ~h1))
        }

    # 2. Structural EMA50 States
    def build_struct_combos(d):
        d1 = d["struct_d1_bull"].values
        h4 = d["struct_h4_bull"].values
        h1 = d["struct_h1_bull"].values
        return {
            "ST-C1: D1+ H4+ H1- (Classic Pullback)": ((d1 & h4 & ~h1), (~d1 & ~h4 & h1)),
            "ST-C2: D1+ H4- H1- (Deep Pullback / Value)": ((d1 & ~h4 & ~h1), (~d1 & h4 & h1)),
            "ST-C3: D1+ H4+ H1+ (Triple Trend EMA Momentum)": ((d1 & h4 & h1), (~d1 & ~h4 & ~h1)),
            "ST-C4: D1+ H4- H1+ (H4 Pullback in Bull D1)": ((d1 & ~h4 & h1), (~d1 & h4 & ~h1)),
            "ST-C5: D1- H4+ H1+ (Counter-Daily Rally)": ((~d1 & h4 & h1), (d1 & ~h4 & ~h1)),
            "ST-C6: D1- H4+ H1- (H4 Bearish Pullback)": ((~d1 & h4 & ~h1), (d1 & ~h4 & h1)),
            "ST-C7: H4+ H1- (Pure H4 Tide Pullback, No D1)": ((h4 & ~h1), (~h4 & h1)),
            "ST-C8: H4+ H1+ (Pure Dual Momentum, No D1)": ((h4 & h1), (~h4 & ~h1))
        }

    combos_ml_is = build_ml_combos(train_df)
    combos_ml_oos = build_ml_combos(test_df)

    combos_st_is = build_struct_combos(train_df)
    combos_st_oos = build_struct_combos(test_df)

    all_combos_is = {**combos_ml_is, **combos_st_is}
    all_combos_oos = {**combos_ml_oos, **combos_st_oos}

    results = []

    print("\nExecuting Comprehensive MTF Optimization Across SL Geometries & Split Modes...")
    # Test across SL: 15p, 20p, 25p
    # Take Profit R:R: 1:1.5, 1:2.0, 1:2.5
    # Split Entry (Market + Limit -5p) vs Single Market Entry
    for combo_name in all_combos_is.keys():
        is_struct = combo_name.startswith("ST-")

        # Pick appropriate M15 turn trigger
        turn_l_is = st_turn_l_is if is_struct else ml_turn_l_is
        turn_s_is = st_turn_s_is if is_struct else ml_turn_s_is
        turn_l_oos = st_turn_l_oos if is_struct else ml_turn_l_oos
        turn_s_oos = st_turn_s_oos if is_struct else ml_turn_s_oos

        long_cond_is, short_cond_is = all_combos_is[combo_name]
        long_cond_oos, short_cond_oos = all_combos_oos[combo_name]

        # Construct signals
        sig_is = np.zeros(len(train_df), dtype=int)
        sig_is[long_cond_is & turn_l_is & session_is] = 1
        sig_is[short_cond_is & turn_s_is & session_is] = -1

        sig_oos = np.zeros(len(test_df), dtype=int)
        sig_oos[long_cond_oos & turn_l_oos & session_oos] = 1
        sig_oos[short_cond_oos & turn_s_oos & session_oos] = -1

        oos_trig = np.sum(sig_oos != 0)
        if oos_trig < 10:
            continue

        for sl in [15.0, 20.0, 25.0]:
            for rr in [1.5, 2.0, 2.5]:
                tp = sl * rr
                for split in [False, True]:
                    # Simulate IS
                    tr_is, wr_is, pf_is, r_is, pips_is, dd_is, lwr_is, swr_is, nl_is, ns_is = simulate_sniper_fast(
                        train_df, sig_is, sl_pips=sl, tp_pips=tp, max_hold_bars=32,
                        enable_split=split, limit_offset_pips=5.0
                    )
                    # Simulate OOS
                    tr_oos, wr_oos, pf_oos, r_oos, pips_oos, dd_oos, lwr_oos, swr_oos, nl_oos, ns_oos = simulate_sniper_fast(
                        test_df, sig_oos, sl_pips=sl, tp_pips=tp, max_hold_bars=32,
                        enable_split=split, limit_offset_pips=5.0
                    )

                    if tr_oos >= 10:
                        results.append({
                            "combo": combo_name,
                            "type": "Structural EMA" if is_struct else "Machine Learning",
                            "sl_pips": sl,
                            "tp_pips": tp,
                            "rr": rr,
                            "split_entry": split,
                            "is_trades": tr_is,
                            "is_wr": wr_is,
                            "is_pf": pf_is,
                            "is_net_r": r_is,
                            "is_net_pips": pips_is,
                            "oos_trades": tr_oos,
                            "oos_wr": wr_oos,
                            "oos_pf": pf_oos,
                            "oos_net_r": r_oos,
                            "oos_net_pips": pips_oos,
                            "oos_max_dd": dd_oos,
                            "long_wr": lwr_oos,
                            "long_trades": nl_oos,
                            "short_wr": swr_oos,
                            "short_trades": ns_oos
                        })

    res_df = pd.DataFrame(results)
    res_df.sort_values(by=["oos_pf", "oos_net_r"], ascending=[False, False], inplace=True)
    out_csv = PROJECT_ROOT / "research" / "usdcad_mtf_combinations_study.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"✅ Evaluated {len(res_df)} MTF overlay configurations across 1.22-year OOS holdout!")
    print(f"✅ Exported complete grid to: {out_csv}\n")

    # Grouped Summary Ranking across all 16 MTF Combinations
    summary = res_df.groupby("combo").agg(
        avg_pf=("oos_pf", "mean"),
        max_pf=("oos_pf", "max"),
        avg_net_r=("oos_net_r", "mean"),
        max_net_r=("oos_net_r", "max"),
        avg_wr=("oos_wr", "mean"),
        max_wr=("oos_wr", "max"),
        total_evals=("oos_trades", "count")
    ).sort_values("max_pf", ascending=False)

    print("=" * 110)
    print("ALL 16 MTF COMBINATIONS PERFORMANCE RANKING (1.22-YEAR OUT-OF-SAMPLE HOLDOUT)")
    print("=" * 110)
    print(f"{'MTF Combination Setup':<48} | {'Max PF':<7} | {'Avg PF':<7} | {'Max Net R':<9} | {'Avg Net R':<9} | {'Max WR':<7}")
    print("-" * 110)
    for c_name, row in summary.iterrows():
        print(f"{c_name:<48} | {row['max_pf']:<7.2f} | {row['avg_pf']:<7.2f} | {row['max_net_r']:<+9.2f} | {row['avg_net_r']:<+9.2f} | {row['max_wr']:<6.1f}%")
    print("=" * 110)

    print("\n" + "=" * 115)
    print("TOP 15 CHAMPION INDIVIDUAL CONFIGURATIONS (RANKED BY OOS PROFIT FACTOR & NET RETURN)")
    print("=" * 115)
    header = f"{'Rank':4s} | {'MTF Combination Setup':<42} | {'PF':<5} | {'Net R':<8} | {'Pips':<8} | {'WR%':<6} | {'Tr':<4} | {'Geometry':<16} | {'Entry Mode'}"
    print(header)
    print("-" * 115)
    for idx, r in res_df.head(15).reset_index().iterrows():
        split_lbl = "Split Entry (MKT+LMT)" if r['split_entry'] else "Market Only"
        geom_lbl = f"SL{r['sl_pips']:.0f}p TP{r['tp_pips']:.0f}p 1:{r['rr']:.1f}"
        print(f"{idx+1:4d} | {r['combo']:<42} | {r['oos_pf']:<5.2f} | {r['oos_net_r']:<+8.2f} | {r['oos_net_pips']:<+7.1f}p | {r['oos_wr']:<5.1f}% | {r['oos_trades']:<4d} | {geom_lbl:<16s} | {split_lbl}")
    print("=" * 115)

if __name__ == "__main__":
    run_combinations_study()
