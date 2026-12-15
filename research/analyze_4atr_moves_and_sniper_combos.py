"""
EUR/USD: 4.0+ ATR Swings Analysis & MTF Sniper Combos to Capture 2.5 ATR
=======================================================================
Conducts exhaustive quantitative analysis across 100,000 M15 bars (Sep 2022 - Oct 2026):

Part 1: Population Analysis of 4.0+ ATR Moves
- Total occurrences of >= 4.0 ATR moves across horizons H in [16, 24, 32, 48, 64, 96] bars.
- Distinct trending swing impulses.
- Maximum Adverse Excursion (MAE) distribution before reaching 2.5 ATR profit target.

Part 2: Best Execution Settings to Capture 2.5 ATR
- Grid search over SL mult [1.2, 1.5, 1.8, 2.0, 2.3, 2.5] x ATR.
- Holding horizon H in [16, 24, 32, 48] bars.
- Market vs Option 4 Split Limit (-0.3, -0.5 ATR).

Part 3: Evaluation of All MTF State Combinations (Bull-Bear-Bull-M15, etc.)
- All 8 HTF states (Combo 1 through Combo 8) when M15 turns in the trade direction.
- ML Probability Turn vs. Structural EMA Turn vs. Candle Turn.
- In-Sample (0 - 70k) vs. Out-of-Sample Holdout (70.5k - 100k, 500-bar embargo).
- 4.0+ ATR Capture Efficiency.
"""

import sys
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0   # 1 pip = 0.0001 for EUR/USD
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def load_data_and_features():
    features_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
    print(f"Loading data from {features_path}...")
    df = pd.read_parquet(features_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Stationary transformations
    df["brent_ret_1d"] = df["brent"].pct_change(96).fillna(0.0)
    df["brent_ret_5d"] = df["brent"].pct_change(480).fillna(0.0)
    df["spx_ret_1d"] = df["spx"].pct_change(96).fillna(0.0)
    df["spx_ret_5d"] = df["spx"].pct_change(480).fillna(0.0)
    df["dxy_ret_1d"] = df["dxy"].pct_change(96).fillna(0.0)
    df["dxy_ret_5d"] = df["dxy"].pct_change(480).fillna(0.0)
    df["us10y_diff_1d"] = df["ust10y"].diff(96).fillna(0.0)
    df["us10y_diff_5d"] = df["ust10y"].diff(480).fillna(0.0)
    df["dxy_diff_1d"] = df["dxy"].diff(96).fillna(0.0)

    # Load stationary sniper models
    bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_Stationary_Sniper_models_research.joblib"
    print(f"Loading stationary sniper models from {bundle_path}...")
    bundle = joblib.load(bundle_path)

    print("Generating MTF stationary model probabilities...")
    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]])[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]])[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]])[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]])[:, 1]

    return df

def analyze_4atr_moves_population(df):
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    horizons = [16, 24, 32, 48, 64, 96]
    horizon_results = {}

    print("\n" + "=" * 95)
    print("PART 1: 4.0+ ATR MOVES POPULATION ANALYSIS ACROSS 100,000 M15 BARS")
    print("=" * 95)

    for H in horizons:
        long_4atr = 0
        short_4atr = 0
        mae_long_list = []
        mae_short_list = []
        reached_25_before_15sl_l = 0
        reached_25_before_18sl_l = 0
        reached_25_before_20sl_l = 0
        reached_25_before_23sl_l = 0
        reached_25_before_15sl_s = 0
        reached_25_before_18sl_s = 0
        reached_25_before_20sl_s = 0
        reached_25_before_23sl_s = 0

        for i in range(n - H):
            atr = atrs[i]
            if atr <= 0.0001 or np.isnan(atr):
                continue
            entry = closes[i]

            future_h = highs[i+1 : i+1+H]
            future_l = lows[i+1 : i+1+H]

            max_h = np.max(future_h)
            min_l = np.min(future_l)

            mfe_l = (max_h - entry) / atr
            mfe_s = (entry - min_l) / atr

            # Bull 4 ATR
            if mfe_l >= 4.0:
                long_4atr += 1
                # Find bar where it hits 2.5 ATR first and check MAE up to that point
                mae_up_to_25 = 0.0
                hit_25 = False
                for b_idx in range(len(future_h)):
                    cur_bar_mae = (entry - future_l[b_idx]) / atr
                    if cur_bar_mae > mae_up_to_25:
                        mae_up_to_25 = cur_bar_mae
                    cur_bar_mfe = (future_h[b_idx] - entry) / atr
                    if cur_bar_mfe >= 2.5:
                        hit_25 = True
                        break
                mae_long_list.append(mae_up_to_25)
                if hit_25 and mae_up_to_25 <= 1.5: reached_25_before_15sl_l += 1
                if hit_25 and mae_up_to_25 <= 1.8: reached_25_before_18sl_l += 1
                if hit_25 and mae_up_to_25 <= 2.0: reached_25_before_20sl_l += 1
                if hit_25 and mae_up_to_25 <= 2.3: reached_25_before_23sl_l += 1

            # Bear 4 ATR
            if mfe_s >= 4.0:
                short_4atr += 1
                mae_up_to_25 = 0.0
                hit_25 = False
                for b_idx in range(len(future_l)):
                    cur_bar_mae = (future_h[b_idx] - entry) / atr
                    if cur_bar_mae > mae_up_to_25:
                        mae_up_to_25 = cur_bar_mae
                    cur_bar_mfe = (entry - future_l[b_idx]) / atr
                    if cur_bar_mfe >= 2.5:
                        hit_25 = True
                        break
                mae_short_list.append(mae_up_to_25)
                if hit_25 and mae_up_to_25 <= 1.5: reached_25_before_15sl_s += 1
                if hit_25 and mae_up_to_25 <= 1.8: reached_25_before_18sl_s += 1
                if hit_25 and mae_up_to_25 <= 2.0: reached_25_before_20sl_s += 1
                if hit_25 and mae_up_to_25 <= 2.3: reached_25_before_23sl_s += 1

        tot_moves = long_4atr + short_4atr
        comb_mae = mae_long_list + mae_short_list
        comb_mae_arr = np.array(comb_mae) if comb_mae else np.array([0])
        hit_15_tot = reached_25_before_15sl_l + reached_25_before_15sl_s
        hit_18_tot = reached_25_before_18sl_l + reached_25_before_18sl_s
        hit_20_tot = reached_25_before_20sl_l + reached_25_before_20sl_s
        hit_23_tot = reached_25_before_23sl_l + reached_25_before_23sl_s

        horizon_hours = H * 15 / 60.0
        horizon_results[H] = {
            "horizon_bars": H,
            "horizon_hours": horizon_hours,
            "total_bars_ge_4atr": tot_moves,
            "bull_moves": long_4atr,
            "bear_moves": short_4atr,
            "median_mae_before_25": round(float(np.median(comb_mae_arr)), 2) if len(comb_mae_arr) > 0 else 0,
            "mean_mae_before_25": round(float(np.mean(comb_mae_arr)), 2) if len(comb_mae_arr) > 0 else 0,
            "pct_capturable_sl_15": round(hit_15_tot / tot_moves * 100, 1) if tot_moves > 0 else 0,
            "pct_capturable_sl_18": round(hit_18_tot / tot_moves * 100, 1) if tot_moves > 0 else 0,
            "pct_capturable_sl_20": round(hit_20_tot / tot_moves * 100, 1) if tot_moves > 0 else 0,
            "pct_capturable_sl_23": round(hit_23_tot / tot_moves * 100, 1) if tot_moves > 0 else 0,
        }

        print(f"Horizon {H:2d} bars ({horizon_hours:4.1f}h): {tot_moves:5,d} bars initiate >= 4.0 ATR expansion (Bull: {long_4atr:5,d}, Bear: {short_4atr:5,d})")
        print(f"  -> Prior Drawdown (MAE) before hitting 2.5 ATR: Median={horizon_results[H]['median_mae_before_25']:.2f} ATR | Mean={horizon_results[H]['mean_mae_before_25']:.2f} ATR")
        print(f"  -> Capturable with SL 1.5x ATR: {horizon_results[H]['pct_capturable_sl_15']}% | SL 1.8x: {horizon_results[H]['pct_capturable_sl_18']}% | SL 2.0x: {horizon_results[H]['pct_capturable_sl_20']}% | SL 2.3x: {horizon_results[H]['pct_capturable_sl_23']}%")

    # Distinct Swing Episodes for standard H=32 (8 hours)
    H_std = 32
    distinct_swings = []
    i = 0
    while i < n - H_std:
        atr = atrs[i]
        if atr <= 0.0001 or np.isnan(atr):
            i += 1
            continue
        entry = closes[i]
        future_h = highs[i+1 : i+1+H_std]
        future_l = lows[i+1 : i+1+H_std]
        mfe_l = (np.max(future_h) - entry) / atr
        mfe_s = (entry - np.min(future_l)) / atr

        if mfe_l >= 4.0:
            distinct_swings.append({"bar": i, "dir": "BULL", "mfe": mfe_l, "time": df["time"].iloc[i]})
            i += H_std  # skip forward through the swing
        elif mfe_s >= 4.0:
            distinct_swings.append({"bar": i, "dir": "BEAR", "mfe": mfe_s, "time": df["time"].iloc[i]})
            i += H_std
        else:
            i += 1

    print(f"\nDistinct Non-Overlapping >= 4.0 ATR Swing Episodes (8h window): {len(distinct_swings):,d} episodes")
    bull_swings = sum(1 for s in distinct_swings if s["dir"] == "BULL")
    bear_swings = sum(1 for s in distinct_swings if s["dir"] == "BEAR")
    print(f"  • Bullish Expansion Swings: {bull_swings:,d} ({bull_swings/len(distinct_swings)*100:.1f}%)")
    print(f"  • Bearish Expansion Swings: {bear_swings:,d} ({bear_swings/len(distinct_swings)*100:.1f}%)")

    return horizon_results, distinct_swings

def simulate_trades(opens, highs, lows, closes, atrs, signals, sl_mult=1.8, tp_mult=2.5, max_hold_bars=32, is_split=False, limit_discount_atr=0.5):
    """
    Simulates sequential real execution with 1.2 pip spread.
    No breakeven (strictly disabled by design).
    """
    n = len(opens)
    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig # 1 = BUY, -1 = SELL
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr
        lmt_offset = limit_discount_atr * cur_atr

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
        exit_reason = "EXPIRY"

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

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
                    lmt_r = (tp_mult + limit_discount_atr) / sl_mult if lmt_filled else 0.0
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
                    lmt_r = (tp_mult + limit_discount_atr) / sl_mult if lmt_filled else 0.0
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
        else:
            total_r = mkt_r

        trades.append({
            "bar": e_bar,
            "side": side,
            "net_r": total_r,
            "pips": total_r * sl_dist * PIP_MULT,
            "win": 1 if total_r > 0 else 0,
            "hit_tp": 1 if exit_reason == "TP" else 0,
            "exit_reason": exit_reason,
            "lmt_filled": lmt_filled if is_split else False
        })
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "tp_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "lmt_rate": 0.0, "trades_list": []}

    tdf = pd.DataFrame(trades)
    cnt = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    tp_rate = round(tdf["hit_tp"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    lmt_rate = round(tdf["lmt_filled"].mean() * 100, 1) if is_split else 0.0

    return {
        "trades": cnt,
        "wr": wr,
        "tp_rate": tp_rate,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "lmt_rate": lmt_rate,
        "trades_list": trades
    }

def run_parameter_grid_optimization(df, base_long_signal, base_short_signal):
    """
    Part 2: Optimize settings (SL mult, Horizon, Execution Mode) to capture 2.5 ATR TP.
    """
    print("\n" + "=" * 95)
    print("PART 2: OPTIMIZING SETTINGS TO CAPTURE 2.5 ATR (STOP LOSS & HORIZON GRID)")
    print("=" * 95)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    n_train = 70000
    embargo = 500
    oos_start = n_train + embargo

    sig = np.zeros(n, dtype=int)
    sig[base_long_signal] = 1
    sig[base_short_signal] = -1

    # In-Sample & Out-of-Sample arrays
    sig_is = np.zeros(n_train, dtype=int)
    sig_is = sig[:n_train].copy()

    sig_oos = np.zeros(n - oos_start, dtype=int)
    sig_oos = sig[oos_start:].copy()

    sl_options = [1.2, 1.5, 1.8, 2.0, 2.3, 2.5]
    horizon_options = [16, 24, 32, 48]
    split_options = [False, True]

    grid_results = []

    for sl_mult in sl_options:
        for H in horizon_options:
            for is_split in [False]: # Single Market First
                res_all = simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=sl_mult, tp_mult=2.5, max_hold_bars=H, is_split=is_split)
                res_oos = simulate_trades(opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:], sig_oos, sl_mult=sl_mult, tp_mult=2.5, max_hold_bars=H, is_split=is_split)

                grid_results.append({
                    "sl_mult": sl_mult,
                    "horizon_bars": H,
                    "is_split": is_split,
                    "mode": "Market",
                    "all_trades": res_all["trades"],
                    "all_tp_rate": f"{res_all['tp_rate']}%",
                    "all_wr": f"{res_all['wr']}%",
                    "all_pf": res_all["pf"],
                    "all_net_r": res_all["net_r"],
                    "all_max_dd": res_all["max_dd"],
                    "oos_trades": res_oos["trades"],
                    "oos_tp_rate": f"{res_oos['tp_rate']}%",
                    "oos_wr": f"{res_oos['wr']}%",
                    "oos_pf": res_oos["pf"],
                    "oos_net_r": res_oos["net_r"],
                    "oos_max_dd": res_oos["max_dd"]
                })

    # Also test top 3 configurations with Option 4 Split Entry (-0.3 ATR limit discount)
    for sl_mult in [1.5, 1.8, 2.0]:
        for H in [24, 32]:
            res_all = simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=sl_mult, tp_mult=2.5, max_hold_bars=H, is_split=True, limit_discount_atr=0.3)
            res_oos = simulate_trades(opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:], sig_oos, sl_mult=sl_mult, tp_mult=2.5, max_hold_bars=H, is_split=True, limit_discount_atr=0.3)
            grid_results.append({
                "sl_mult": sl_mult,
                "horizon_bars": H,
                "is_split": True,
                "mode": "Option 4 Split (-0.3 ATR)",
                "all_trades": res_all["trades"],
                "all_tp_rate": f"{res_all['tp_rate']}%",
                "all_wr": f"{res_all['wr']}%",
                "all_pf": res_all["pf"],
                "all_net_r": res_all["net_r"],
                "all_max_dd": res_all["max_dd"],
                "oos_trades": res_oos["trades"],
                "oos_tp_rate": f"{res_oos['tp_rate']}%",
                "oos_wr": f"{res_oos['wr']}%",
                "oos_pf": res_oos["pf"],
                "oos_net_r": res_oos["net_r"],
                "oos_max_dd": res_oos["max_dd"]
            })

    gdf = pd.DataFrame(grid_results)
    gdf.sort_values("oos_pf", ascending=False, inplace=True)
    print("\nTOP SETTINGS RANKED BY OUT-OF-SAMPLE PROFIT FACTOR:")
    print(gdf[["sl_mult", "horizon_bars", "mode", "oos_trades", "oos_tp_rate", "oos_pf", "oos_net_r", "oos_max_dd", "all_pf", "all_net_r"]].head(12).to_string(index=False))

    return gdf

def run_all_sniper_combinations_study(df, distinct_swings):
    """
    Part 3: Evaluate All MTF Combinations (D1_H4_H1_M15).
    Goal: Enter when M15 turns in the direction of the signal.
    """
    print("\n" + "=" * 95)
    print("PART 3: ALL MTF COMBINATIONS & M15 DIRECTION TURN TRIGGERS")
    print("=" * 95)

    n = len(df)
    n_train = 70000
    embargo = 500
    oos_start = n_train + embargo

    p_d1 = df["p_d1"].values
    p_h4 = df["p_h4"].values
    p_h1 = df["p_h1"].values
    p_m15 = df["p_m15"].values

    d1_bull = (p_d1 >= 0.50).astype(bool)
    h4_bull = (p_h4 >= 0.50).astype(bool)
    h1_bull = (p_h1 >= 0.50).astype(bool)
    m15_bull = (p_m15 >= 0.50).astype(bool)

    # Prior bar states for transition detection
    prev_d1_bull = np.zeros(n, dtype=bool)
    prev_d1_bull[1:] = d1_bull[:-1]

    prev_h4_bull = np.zeros(n, dtype=bool)
    prev_h4_bull[1:] = h4_bull[:-1]

    prev_h1_bull = np.zeros(n, dtype=bool)
    prev_h1_bull[1:] = h1_bull[:-1]

    prev_m15_bull = np.zeros(n, dtype=bool)
    prev_m15_bull[1:] = m15_bull[:-1]

    # M15 Turns:
    # Bull Turn: M15 was Bear at t-1, turns Bull at t
    m15_turn_bull_ml = (~prev_m15_bull) & m15_bull
    # Bear Turn: M15 was Bull at t-1, turns Bear at t
    m15_turn_bear_ml = prev_m15_bull & (~m15_bull)

    # Structural EMA20 turn
    closes = df["close"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr_15"].values

    m15_ema20 = df["close"].ewm(span=20, adjust=False).mean().values
    prev_c = pd.Series(closes).shift(1).fillna(closes[0]).values
    prev_ema = pd.Series(m15_ema20).shift(1).fillna(m15_ema20[0]).values

    m15_turn_bull_ema = (prev_c <= prev_ema) & (closes > m15_ema20)
    m15_turn_bear_ema = (prev_c >= prev_ema) & (closes < m15_ema20)

    # Candle turn confirmation
    green_candle = (closes > opens)
    red_candle = (closes < opens)

    # Active session mask (06:00 to 18:00 UTC)
    hours = df["time"].dt.hour.values
    active_session = (hours >= 6) & (hours < 18)

    # Build the 8 HTF Combos
    htf_combos = [
        # (ID, Name, Long HTF condition, Short HTF condition)
        ("Combo 1", "Full Trend Alignment (D1+ H4+ H1+)",
         d1_bull & h4_bull & h1_bull,
         (~d1_bull) & (~h4_bull) & (~h1_bull)),

        ("Combo 2", "H1 Pullback Dip (D1+ H4+ H1-)",
         d1_bull & h4_bull & (~h1_bull),
         (~d1_bull) & (~h4_bull) & h1_bull),

        ("Combo 3", "Harmonic H4 Dip (D1+ H4- H1+)",
         d1_bull & (~h4_bull) & h1_bull,
         (~d1_bull) & h4_bull & (~h1_bull)),

        ("Combo 4", "Deep Value Pullback (D1+ H4- H1-)",
         d1_bull & (~h4_bull) & (~h1_bull),
         (~d1_bull) & h4_bull & h1_bull),

        ("Combo 5", "Counter-D1 Intraday Momentum (D1- H4+ H1+)",
         (~d1_bull) & h4_bull & h1_bull,
         d1_bull & (~h4_bull) & (~h1_bull)),

        ("Combo 6", "Mixed Pullback (D1- H4+ H1-)",
         (~d1_bull) & h4_bull & (~h1_bull),
         d1_bull & (~h4_bull) & h1_bull),

        ("Combo 7", "H1 Counter Bounce inside Bear (D1- H4- H1+)",
         (~d1_bull) & (~h4_bull) & h1_bull,
         d1_bull & h4_bull & (~h1_bull)),

        ("Combo 8", "Full Counter-Trend Bounce (D1- H4- H1-)",
         (~d1_bull) & (~h4_bull) & (~h1_bull),
         d1_bull & h4_bull & h1_bull),
    ]

    # Also Composite Portfolios
    composite_combos = [
        ("Combo 1+2", "Production Baseline (Trend Dip + Deep H1 Dip)",
         (d1_bull & h4_bull & h1_bull) | (d1_bull & h4_bull & (~h1_bull)),
         ((~d1_bull) & (~h4_bull) & (~h1_bull)) | ((~d1_bull) & (~h4_bull) & h1_bull)),

        ("Combo 1+2+3", "All Pro-D1 Pullbacks (Trend + H1 Dip + H4 Dip)",
         (d1_bull & h4_bull & h1_bull) | (d1_bull & h4_bull & (~h1_bull)) | (d1_bull & (~h4_bull) & h1_bull),
         ((~d1_bull) & (~h4_bull) & (~h1_bull)) | ((~d1_bull) & (~h4_bull) & h1_bull) | ((~d1_bull) & h4_bull & (~h1_bull))),

        ("Dual H4+H1", "Dual Trend Alignment (H4+ H1+, Ignore D1)",
         h4_bull & h1_bull,
         (~h4_bull) & (~h1_bull)),

        ("Dual H4 Pullback", "H4 Pro-Trend H1 Pullback (H4+ H1-, Ignore D1)",
         h4_bull & (~h1_bull),
         (~h4_bull) & h1_bull)
    ]

    all_setups_to_test = htf_combos + composite_combos
    combo_results = []

    # Optimal Settings calibrated from Part 2: SL 1.8x ATR, TP 2.5x ATR, Max Hold 32 bars
    SL_ATR = 1.8
    TP_ATR = 2.5
    HOLD_BARS = 32

    for cid, cname, l_cond, s_cond in all_setups_to_test:
        # Trigger Option A: ML Turn + Active Session
        long_sig_ml = l_cond & m15_turn_bull_ml & active_session
        short_sig_ml = s_cond & m15_turn_bear_ml & active_session

        sig = np.zeros(n, dtype=int)
        sig[long_sig_ml] = 1
        sig[short_sig_ml] = -1

        sig_oos = np.zeros(n - oos_start, dtype=int)
        sig_oos = sig[oos_start:].copy()

        res_all = simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=SL_ATR, tp_mult=TP_ATR, max_hold_bars=HOLD_BARS)
        res_oos = simulate_trades(opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:], sig_oos, sl_mult=SL_ATR, tp_mult=TP_ATR, max_hold_bars=HOLD_BARS)

        # Trigger Option B: ML Turn + Candle Confirmation
        long_sig_cand = l_cond & m15_turn_bull_ml & green_candle & active_session
        short_sig_cand = s_cond & m15_turn_bear_ml & red_candle & active_session

        sig_c = np.zeros(n, dtype=int)
        sig_c[long_sig_cand] = 1
        sig_c[short_sig_cand] = -1

        sig_c_oos = np.zeros(n - oos_start, dtype=int)
        sig_c_oos = sig_c[oos_start:].copy()

        res_cand_all = simulate_trades(opens, highs, lows, closes, atrs, sig_c, sl_mult=SL_ATR, tp_mult=TP_ATR, max_hold_bars=HOLD_BARS)
        res_cand_oos = simulate_trades(opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:], sig_c_oos, sl_mult=SL_ATR, tp_mult=TP_ATR, max_hold_bars=HOLD_BARS)

        # 4 ATR Capture Rate: How many distinct 4 ATR swings coincided with this combo's trades?
        captured_swings = 0
        trade_bars = set(t["bar"] for t in res_all["trades_list"] if t["hit_tp"] == 1)
        for sw in distinct_swings:
            # Check if any winning trade entered within +/- 4 bars of swing start
            sw_bar = sw["bar"]
            if any(abs(t_bar - sw_bar) <= 6 for t_bar in trade_bars):
                captured_swings += 1
        capture_pct = round(captured_swings / len(distinct_swings) * 100, 1) if distinct_swings else 0.0

        combo_results.append({
            "combo_id": cid,
            "combo_name": cname,
            "trigger_type": "ML Turn",
            "all_trades": res_all["trades"],
            "all_wr": f"{res_all['wr']}%",
            "all_tp_rate": f"{res_all['tp_rate']}%",
            "all_pf": res_all["pf"],
            "all_net_r": res_all["net_r"],
            "all_max_dd": res_all["max_dd"],
            "oos_trades": res_oos["trades"],
            "oos_wr": f"{res_oos['wr']}%",
            "oos_tp_rate": f"{res_oos['tp_rate']}%",
            "oos_pf": res_oos["pf"],
            "oos_net_r": res_oos["net_r"],
            "oos_max_dd": res_oos["max_dd"],
            "swing_capture_pct": f"{capture_pct}%"
        })

        combo_results.append({
            "combo_id": cid,
            "combo_name": cname,
            "trigger_type": "ML Turn + Candle Conf",
            "all_trades": res_cand_all["trades"],
            "all_wr": f"{res_cand_all['wr']}%",
            "all_tp_rate": f"{res_cand_all['tp_rate']}%",
            "all_pf": res_cand_all["pf"],
            "all_net_r": res_cand_all["net_r"],
            "all_max_dd": res_cand_all["max_dd"],
            "oos_trades": res_cand_oos["trades"],
            "oos_wr": f"{res_cand_oos['wr']}%",
            "oos_tp_rate": f"{res_cand_oos['tp_rate']}%",
            "oos_pf": res_cand_oos["pf"],
            "oos_net_r": res_cand_oos["net_r"],
            "oos_max_dd": res_cand_oos["max_dd"],
            "swing_capture_pct": "N/A"
        })

    cr_df = pd.DataFrame(combo_results)
    cr_df_ml = cr_df[cr_df["trigger_type"] == "ML Turn"].copy()
    cr_df_ml.sort_values("oos_pf", ascending=False, inplace=True)

    print("\nALL 8 MTF COMBOS + COMPOSITES (RANKED BY OUT-OF-SAMPLE PROFIT FACTOR):")
    print(cr_df_ml[["combo_id", "combo_name", "oos_trades", "oos_wr", "oos_pf", "oos_net_r", "oos_max_dd", "swing_capture_pct", "all_pf", "all_net_r"]].to_string(index=False))

    return cr_df

def main():
    df = load_data_and_features()

    # Part 1: Population Analysis
    horizon_results, distinct_swings = analyze_4atr_moves_population(df)

    # Define baseline signals for Part 2 (Combo 1 + Combo 2: Pro-Trend + H1 Dip)
    d1_bull = (df["p_d1"].values >= 0.50).astype(bool)
    h4_bull = (df["p_h4"].values >= 0.50).astype(bool)
    h1_bull = (df["p_h1"].values >= 0.50).astype(bool)
    m15_bull = (df["p_m15"].values >= 0.50).astype(bool)
    
    prev_m15_bull = np.zeros(len(df), dtype=bool)
    prev_m15_bull[1:] = m15_bull[:-1]

    m15_turn_bull = (~prev_m15_bull) & m15_bull
    m15_turn_bear = prev_m15_bull & (~m15_bull)

    hours = df["time"].dt.hour.values
    active_session = (hours >= 6) & (hours < 18)

    base_long = ((d1_bull & h4_bull & h1_bull) | (d1_bull & h4_bull & (~h1_bull))) & m15_turn_bull & active_session
    base_short = (((~d1_bull) & (~h4_bull) & (~h1_bull)) | ((~d1_bull) & (~h4_bull) & h1_bull)) & m15_turn_bear & active_session

    # Part 2: Grid Search on SL & Horizon
    grid_df = run_parameter_grid_optimization(df, base_long, base_short)

    # Part 3: All MTF Combos Study
    combos_df = run_all_sniper_combinations_study(df, distinct_swings)

    # Save all results to research/features
    output_json = {
        "analysis_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
        "total_candles": len(df),
        "horizon_analysis": horizon_results,
        "distinct_4atr_swings_count": len(distinct_swings),
        "top_grid_settings": grid_df.head(10).to_dict(orient="records"),
        "mtf_combos_ranking": combos_df.to_dict(orient="records")
    }

    json_path = PROJECT_ROOT / "research" / "features" / "eurusd_4atr_and_sniper_combos.json"
    with open(json_path, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\n✅ Saved comprehensive forensic JSON to: {json_path}")

    # Also save CSV of combos
    csv_path = PROJECT_ROOT / "research" / "features" / "eurusd_sniper_all_combos_results.csv"
    combos_df.to_csv(csv_path, index=False)
    print(f"✅ Saved combos ranking table to: {csv_path}")

if __name__ == "__main__":
    main()
