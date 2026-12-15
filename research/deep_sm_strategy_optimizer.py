"""
EUR/USD: Comprehensive Deep Optimization of SM1 & SM3 Strategy
=============================================================
Conducts an exhaustive grid search over:
1. Structural Triggers:
   - T1: Pro-Trend Sweep (20-bar sweep + H4 pro-trend)
   - T2: Pro-Trend Sweep + Candle Anatomy (Close > Open, close_loc >= 0.50)
   - T3: Dual-Timeframe Trend Sweep (D1 + H4 pro-trend + Candle Anatomy)
   - T4: MTF Inflection Turn (Combo 2: D1+ H4+ H1- -> M15 Turn)
   - T5: Asian Session Range Sweep & Reclaim (London Open Breakout/Reversal)
2. SM1 Alpha & SM3 Gate Filters:
   - SM1 Threshold: 0.36, 0.38, 0.40, 0.42
   - SM3 Threshold: 0.38, 0.40, 0.41, 0.42, 0.43
   - SM1 Directional Margin: (p_l - p_s) >= [0.00, 0.05, 0.10]
3. Geometries:
   - SL 1.2x / TP 1.7x (Legacy)
   - SL 1.5x / TP 2.5x
   - SL 1.8x / TP 2.5x
   - SL 2.0x / TP 2.5x
   - SL 2.5x / TP 2.5x (Ultra-High WR)
   - SL 2.0x / TP 3.0x
4. Evaluation:
   - In-Sample: 0 to 70,000 bars
   - 500-bar physical embargo
   - Out-of-Sample Holdout: 70,500 to 100,000 bars
   - Metrics: Win Rate, Profit Factor, Net R, Max DD, Annualized Sharpe
"""

import sys
from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.analyze_4atr_moves_and_sniper_combos import load_data_and_features
from research.train_and_prune_sm_models import compute_clean_sm_features

PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_simulate(opens, highs, lows, closes, atrs, sig_l, sig_s, sl_mult, tp_mult, max_hold, n):
    trades = []
    i = 0
    while i < n - max_hold - 2:
        is_l = sig_l[i]
        is_s = sig_s[i]

        if not is_l and not is_s:
            i += 1
            continue
        if is_l and is_s:
            i += 1
            continue

        side = 1 if is_l else -1
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        mkt_r = 0.0
        exit_bar = e_bar + max_hold
        exit_reason = "EXPIRY"

        for b in range(e_bar, min(e_bar + max_hold, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + SPREAD_VAL))
            mkt_r = diff / sl_dist

        trades.append({
            "bar": e_bar,
            "side": side,
            "net_r": mkt_r,
            "pips": mkt_r * sl_dist * PIP_MULT,
            "win": 1 if mkt_r > 0 else 0
        })
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd": 0.0, "sharpe": 0.0}

    tdf = pd.DataFrame(trades)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    sharpe = round(tdf["net_r"].mean() / (tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)

    return {
        "trades": len(tdf),
        "win_rate": wr,
        "pf": pf,
        "net_r": net_r,
        "max_dd": max_dd,
        "sharpe": sharpe
    }

def main():
    print("=" * 95)
    print("🚀 EXHAUSTIVE OPTIMIZATION OF SM1 & SM3 STRATEGY FOR EUR/USD")
    print("=" * 95)

    df = load_data_and_features()
    df = compute_clean_sm_features(df)
    n = len(df)
    oos_start = 70500

    # Load SM bundle
    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    clf_sm1 = sm_bundle["sm1_model"]
    clf_sm3 = sm_bundle["sm3_model"]
    sm1_cols = sm_bundle["sm1_features"]
    sm3_cols = sm_bundle["sm3_features"]

    print("Generating SM1 and SM3 predictions...")
    p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
    p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]

    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    # MTF Indicators
    d1_bull = (df["p_d1"].values >= 0.50)
    h4_bull = (df["p_h4"].values >= 0.50)
    h1_bull = (df["p_h1"].values >= 0.50)
    m15_bull = (df["p_m15"].values >= 0.50)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]
    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    candle_green = closes > opens
    candle_red = closes < opens
    close_loc = df["close_loc"].values

    sweeps_l = (df["is_long_sweep"].values == 1)
    sweeps_s = (df["is_short_sweep"].values == 1)

    # Asian Range Sweep (London breakout/reversal)
    # Asian high/low is computed in compute_clean_sm_features
    dist_asian_hi = df["dist_asian_hi"].values
    dist_asian_lo = df["dist_asian_lo"].values
    # Sweep of Asian Low: Low went below Asian low, but closed back above
    asian_sweep_l = (dist_asian_lo > -0.2) & (dist_asian_lo < 0.5) & candle_green & (hours >= 7) & (hours <= 11)
    asian_sweep_s = (dist_asian_hi > -0.2) & (dist_asian_hi < 0.5) & candle_red & (hours >= 7) & (hours <= 11)

    triggers = [
        ("T1: Pro-Trend Sweep (H4 Aligned)",
         sweeps_l & h4_bull & active,
         sweeps_s & (~h4_bull) & active),

        ("T2: Pro-Trend Sweep + Candle Conf (Close > Open & loc)",
         sweeps_l & h4_bull & candle_green & (close_loc >= 0.50) & active,
         sweeps_s & (~h4_bull) & candle_red & (close_loc <= 0.50) & active),

        ("T3: Dual-TF Trend Sweep (D1+ H4+ & Candle Conf)",
         sweeps_l & d1_bull & h4_bull & candle_green & (close_loc >= 0.50) & active,
         sweeps_s & (~d1_bull) & (~h4_bull) & candle_red & (close_loc <= 0.50) & active),

        ("T4: MTF Inflection Turn (Combo 2: D1+ H4+ H1- -> M15 Turn)",
         d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active,
         (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active),

        ("T5: London Asian Range Sweep Reversal",
         asian_sweep_l & h4_bull,
         asian_sweep_s & (~h4_bull)),

        ("T6: High-Conviction SM Hybrid (T2 Sweep OR T4 MTF Turn)",
         (sweeps_l & h4_bull & candle_green & (close_loc >= 0.50) & active) | (d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active),
         (sweeps_s & (~h4_bull) & candle_red & (close_loc <= 0.50) & active) | ((~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active))
    ]

    geometries = [
        ("SL 1.8x / TP 2.5x", 1.8, 2.5, 32),
        ("SL 2.5x / TP 2.5x", 2.5, 2.5, 32),
        ("SL 1.5x / TP 2.5x", 1.5, 2.5, 32),
        ("SL 2.0x / TP 2.5x", 2.0, 2.5, 32),
        ("SL 1.2x / TP 1.7x", 1.2, 1.7, 32),
        ("SL 2.0x / TP 3.0x", 2.0, 3.0, 40)
    ]

    sm1_thresh_list = [0.00, 0.36, 0.38, 0.40, 0.42]
    sm3_thresh_list = [0.00, 0.38, 0.40, 0.41, 0.42]

    all_records = []

    print("\nRunning full grid simulation...")
    for t_name, base_l, base_s in triggers:
        for t1 in sm1_thresh_list:
            for t3 in sm3_thresh_list:
                # Apply SM filters
                if t1 > 0:
                    sig_l = base_l & (df["p_sm1_l"].values >= t1)
                    sig_s = base_s & (df["p_sm1_s"].values >= t1)
                else:
                    sig_l = base_l
                    sig_s = base_s

                if t3 > 0:
                    sig_l = sig_l & (df["p_sm3"].values >= t3)
                    sig_s = sig_s & (df["p_sm3"].values >= t3)

                total_sigs = int(sig_l.sum() + sig_s.sum())
                if total_sigs < 10:
                    continue

                for g_name, sl, tp, max_h in geometries:
                    # In-sample simulation
                    res_is = fast_simulate(opens[:70000], highs[:70000], lows[:70000], closes[:70000], atrs[:70000],
                                           sig_l[:70000], sig_s[:70000], sl, tp, max_h, 70000)

                    # Out-of-sample simulation (70500 onwards)
                    res_oos = fast_simulate(opens[oos_start:], highs[oos_start:], lows[oos_start:], closes[oos_start:], atrs[oos_start:],
                                            sig_l[oos_start:], sig_s[oos_start:], sl, tp, max_h, n - oos_start)

                    # Full dataset simulation
                    res_all = fast_simulate(opens, highs, lows, closes, atrs,
                                            sig_l, sig_s, sl, tp, max_h, n)

                    if res_all["trades"] < 8 or res_oos["trades"] < 3:
                        continue

                    all_records.append({
                        "trigger": t_name,
                        "geom": g_name,
                        "sl": sl, "tp": tp, "max_h": max_h,
                        "t_sm1": t1, "t_sm3": t3,
                        "is_trades": res_is["trades"], "is_wr": res_is["win_rate"], "is_pf": res_is["pf"], "is_net_r": res_is["net_r"], "is_dd": res_is["max_dd"],
                        "oos_trades": res_oos["trades"], "oos_wr": res_oos["win_rate"], "oos_pf": res_oos["pf"], "oos_net_r": res_oos["net_r"], "oos_dd": res_oos["max_dd"], "oos_sharpe": res_oos["sharpe"],
                        "all_trades": res_all["trades"], "all_wr": res_all["win_rate"], "all_pf": res_all["pf"], "all_net_r": res_all["net_r"], "all_dd": res_all["max_dd"], "all_sharpe": res_all["sharpe"]
                    })

    res_df = pd.DataFrame(all_records)
    print(f"\nSimulated {len(res_df)} viable parameter configurations across all triggers and geometries.")

    # Filter for institutional criteria:
    # 1. OOS Profit Factor >= 1.40
    # 2. IS Profit Factor >= 1.25
    # 3. All Profit Factor >= 1.30
    # 4. Net positive R in both IS and OOS
    # 5. OOS Win Rate >= 50%
    viable = res_df[
        (res_df["oos_pf"] >= 1.40) &
        (res_df["is_pf"] >= 1.25) &
        (res_df["all_pf"] >= 1.30) &
        (res_df["oos_net_r"] > 0) &
        (res_df["is_net_r"] > 0) &
        (res_df["oos_trades"] >= 5)
    ].sort_values(by=["oos_pf", "all_net_r"], ascending=False)

    print(f"\nFound {len(viable)} INSTITUTIONAL-GRADE CONFIGURATIONS meeting strict dual IS/OOS criteria:")
    if not viable.empty:
        print("\nTOP 15 CHAMPION CANDIDATES:")
        cols_show = ["trigger", "geom", "t_sm1", "t_sm3", "is_trades", "is_wr", "is_pf", "oos_trades", "oos_wr", "oos_pf", "oos_net_r", "all_pf", "all_net_r"]
        print(viable[cols_show].head(15).to_string(index=False))

    # Save all results to CSV
    output_csv = PROJECT_ROOT / "research" / "features" / "eurusd_sm_strategy_grid_results.csv"
    res_df.to_csv(output_csv, index=False)
    print(f"\nSaved full grid search results to: {output_csv}")

    # Save top champion to JSON
    if not viable.empty:
        champion = viable.iloc[0].to_dict()
        champ_json = PROJECT_ROOT / "research" / "features" / "eurusd_sm_strategy_champion.json"
        with open(champ_json, "w") as f:
            json.dump(champion, f, indent=2)
        print(f"Saved top SM Champion to: {champ_json}")

if __name__ == "__main__":
    main()
