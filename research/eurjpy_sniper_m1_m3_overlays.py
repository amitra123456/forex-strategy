"""
EUR/JPY SNIPER LAB: M1/M3 OVERLAY EXPERIMENTATION
=================================================
Systematic grid search across all 8 Bull/Bear Sniper combinations (C1 - C8)
and 3 entry timings (T0, T+1, T+2) overlaid with Model 1 and Model 3 filters.

Target Goal: Identify all selections that achieve Profit Factor (PF) > 1.75 
across both In-Sample and Out-of-Sample periods.

Parameters:
  - Stop-Loss:     2.0 x ATR14 (dynamic M15)
  - Take-Profit:   2.8 x ATR14 (dynamic M15)
  - Breakeven:     STRICTLY DISABLED
  - Spread:        1.2 pips
  - Trigger:       M15 turn in trade direction
  - In-Sample:     Up to May 24, 2025
  - Out-of-Sample: June 01, 2025 to Oct 02, 2026 (7-day physical air-gap)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from research.retrain_all_eurjpy_zero_leakage import build_airtight_mtf_dataset, IS_SPLIT_DATE

PIP_MULT = 100.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def fast_simulate_sniper(
    df: pd.DataFrame,
    signals: np.ndarray,
    entry_delay_bars: int = 0,
    sl_atr_mult: float = 2.0,
    tp_atr_mult: float = 2.8,
    max_hold_bars: int = 16
):
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values

    trades = []
    i = 0
    while i < n - max_hold_bars - entry_delay_bars - 3:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + 1 + entry_delay_bars
        if e_bar >= n - max_hold_bars:
            break

        p_open = opens[e_bar]
        cur_atr = atrs[e_bar]
        sl_dist = sl_atr_mult * cur_atr
        tp_dist = tp_atr_mult * cur_atr

        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        exit_bar = e_bar + max_hold_bars
        exit_p = closes[exit_bar]
        hit_tp = False
        hit_sl = False

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]

            # SL checked before TP (pessimistic)
            if side == 1:
                if cur_l <= sl_p:
                    exit_p = sl_p; exit_bar = b; hit_sl = True; break
                elif cur_h >= tp_p:
                    exit_p = tp_p; exit_bar = b; hit_tp = True; break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    exit_p = sl_p; exit_bar = b; hit_sl = True; break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    exit_p = tp_p; exit_bar = b; hit_tp = True; break

        if not (hit_tp or hit_sl):
            exit_p = closes[exit_bar - 1]

        if side == 1:
            net_pips = (exit_p - entry_p) * PIP_MULT
        else:
            net_pips = (entry_p - (exit_p + SPREAD_VAL)) * PIP_MULT

        r_mult = net_pips / (sl_dist * PIP_MULT)
        trades.append({
            "entry_time": times[e_bar],
            "exit_time": times[exit_bar],
            "side": "BUY" if side == 1 else "SELL",
            "net_pips": round(net_pips, 2),
            "r_mult": round(r_mult, 3),
            "win": 1 if net_pips > 0 else 0,
            "exit_reason": "TAKE_PROFIT" if hit_tp else ("STOP_LOSS" if hit_sl else "EXPIRY")
        })
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_pips": 0.0, "total_r": 0.0, "max_dd_pips": 0.0, "long_wr": 0.0, "short_wr": 0.0}

    tdf = pd.DataFrame(trades)
    n_tr = len(tdf)
    gw = tdf[tdf["net_pips"] > 0]["net_pips"].sum()
    gl = abs(tdf[tdf["net_pips"] < 0]["net_pips"].sum())
    pf = round(gw / (gl + 1e-9), 2)
    wr = round(tdf["win"].mean() * 100, 1)
    net_pips = round(tdf["net_pips"].sum(), 1)
    tot_r = round(tdf["r_mult"].sum(), 2)

    cum = tdf["net_pips"].cumsum()
    max_dd_pips = round(float((cum.cummax() - cum).max()), 1)

    longs = tdf[tdf["side"] == "BUY"]
    shorts = tdf[tdf["side"] == "SELL"]
    l_wr = round(longs["win"].mean() * 100, 1) if len(longs) > 0 else 0.0
    s_wr = round(shorts["win"].mean() * 100, 1) if len(shorts) > 0 else 0.0

    return {
        "trades": n_tr, "wr": wr, "pf": pf, "net_pips": net_pips,
        "total_r": tot_r, "max_dd_pips": max_dd_pips, "long_wr": l_wr, "short_wr": s_wr
    }

def run_overlay_experiment():
    print("=" * 85)
    print("EUR/JPY SNIPER LAB: SYSTEMATIC M1 / M3 OVERLAY SEARCH (PF > 1.75 TARGET)")
    print("=" * 85)

    df, m1_feat_cols = build_airtight_mtf_dataset()

    print("\nLoading models and generating signals & probability surfaces...")
    # Load MTF bundle
    bundle_path = PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib"
    bundle = joblib.load(bundle_path)
    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    # Load M1 model
    m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    # Load M3 model
    m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURJPY_M3.joblib")
    m3_model = m3_bundle["model"]
    m3_cols = m3_bundle["feature_cols"]
    base_m3_cols = [c for c in m3_cols if c != "trade_direction"]

    df_bull = df[base_m3_cols].copy(); df_bull["trade_direction"] = 1.0
    df["p_m3_bull"] = m3_model.predict(df_bull[m3_cols].values)

    df_bear = df[base_m3_cols].copy(); df_bear["trade_direction"] = -1.0
    df["p_m3_bear"] = m3_model.predict(df_bear[m3_cols].values)

    # MTF Trend States
    d1_ml = df["p_d1"] >= 0.50
    h4_ml = df["p_h4"] >= 0.50
    h1_ml = df["p_h1"] >= 0.50

    # M15 Turn Trigger (ML probability flip)
    ml_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    ml_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # 8 Canonical ML Combos
    combos = {
        "C1: Bu-Bu-Br (Classic Pullback)": ((d1_ml & h4_ml & ~h1_ml), (~d1_ml & ~h4_ml & h1_ml)),
        "C2: Bu-Br-Br (Deep Pullback)": ((d1_ml & ~h4_ml & ~h1_ml), (~d1_ml & h4_ml & h1_ml)),
        "C3: Bu-Bu-Bu (Triple Momentum)": ((d1_ml & h4_ml & h1_ml), (~d1_ml & ~h4_ml & ~h1_ml)),
        "C4: Bu-Br-Bu (H4 Dip, H1 Wave Bull)": ((d1_ml & ~h4_ml & h1_ml), (~d1_ml & h4_ml & ~h1_ml)),
        "C5: Br-Bu-Bu (Counter-Daily Rally)": ((~d1_ml & h4_ml & h1_ml), (d1_ml & ~h4_ml & ~h1_ml)),
        "C6: Br-Bu-Br (Counter-Daily Dip)": ((~d1_ml & h4_ml & ~h1_ml), (d1_ml & ~h4_ml & h1_ml)),
        "C7: H4-Bu H1-Br (2TF Pullback)": ((h4_ml & ~h1_ml), (~h4_ml & h1_ml)),
        "C8: H4-Bu H1-Bu (2TF Momentum)": ((h4_ml & h1_ml), (~h4_ml & ~h1_ml)),
    }

    # Overlay Configurations to test
    # (name, m1_bull, m1_bear, m3_thr)
    overlay_configs = [
        ("None (Raw Sniper)", None, None, None),
        # M1 only
        ("M1_52/48", 0.52, 0.48, None),
        ("M1_54/46", 0.54, 0.46, None),
        ("M1_56/44", 0.56, 0.44, None),
        ("M1_58/42", 0.58, 0.42, None),
        ("M1_60/40", 0.60, 0.40, None),
        ("M1_62/38", 0.62, 0.38, None),
        # M3 only
        ("M3_0.48", None, None, 0.48),
        ("M3_0.50", None, None, 0.50),
        ("M3_0.52", None, None, 0.52),
        ("M3_0.54", None, None, 0.54),
        # Dual Overlays M1 + M3
        ("M1_52/48 + M3_0.50", 0.52, 0.48, 0.50),
        ("M1_54/46 + M3_0.50", 0.54, 0.46, 0.50),
        ("M1_55/45 + M3_0.50", 0.55, 0.45, 0.50),
        ("M1_56/44 + M3_0.50", 0.56, 0.44, 0.50),
        ("M1_58/42 + M3_0.50", 0.58, 0.42, 0.50),
        ("M1_60/40 + M3_0.50", 0.60, 0.40, 0.50),
        ("M1_54/46 + M3_0.52", 0.54, 0.46, 0.52),
        ("M1_56/44 + M3_0.52", 0.56, 0.44, 0.52),
        ("M1_58/42 + M3_0.52", 0.58, 0.42, 0.52),
        ("M1_60/40 + M3_0.52", 0.60, 0.40, 0.52),
        ("M1_62/38 + M3_0.50", 0.62, 0.38, 0.50),
        ("M1_62/38 + M3_0.52", 0.62, 0.38, 0.52),
    ]

    timings = [
        (0, "T0 (Immediate)"),
        (1, "T+1 (1 Candle Delay)"),
        (2, "T+2 (2 Candle Delay)"),
    ]

    results = []

    print("\nRunning grid simulations across all combos, timings, and overlays...")
    for combo_name, (long_ctx, short_ctx) in combos.items():
        base_long = long_ctx & ml_turn_long
        base_short = short_ctx & ml_turn_short

        for delay_val, delay_name in timings:
            for ov_name, m1_bu, m1_be, m3_th in overlay_configs:
                # Apply overlays
                cond_l = base_long.copy()
                cond_s = base_short.copy()

                if m1_bu is not None and m1_be is not None:
                    cond_l &= (df["p_m1"] >= m1_bu)
                    cond_s &= (df["p_m1"] <= m1_be)

                if m3_th is not None:
                    cond_l &= (df["p_m3_bull"] >= m3_th)
                    cond_s &= (df["p_m3_bear"] >= m3_th)

                sig = np.zeros(len(df), dtype=int)
                sig[cond_l.values] = 1
                sig[cond_s.values] = -1

                total_raw_signals = int(np.sum(sig != 0))
                if total_raw_signals == 0:
                    continue

                # In-Sample slice
                sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
                res_is = fast_simulate_sniper(df, sig_is, entry_delay_bars=delay_val, sl_atr_mult=2.0, tp_atr_mult=2.8, max_hold_bars=16)

                # Out-of-Sample slice
                sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
                res_oos = fast_simulate_sniper(df, sig_oos, entry_delay_bars=delay_val, sl_atr_mult=2.0, tp_atr_mult=2.8, max_hold_bars=16)

                # Full 4-Year
                res_full = fast_simulate_sniper(df, sig, entry_delay_bars=delay_val, sl_atr_mult=2.0, tp_atr_mult=2.8, max_hold_bars=16)

                results.append({
                    "combo": combo_name,
                    "timing": delay_name,
                    "overlay": ov_name,
                    "is_tr": res_is["trades"],
                    "is_wr": res_is["wr"],
                    "is_pf": res_is["pf"],
                    "is_pips": res_is["net_pips"],
                    "is_r": res_is["total_r"],
                    "oos_tr": res_oos["trades"],
                    "oos_wr": res_oos["wr"],
                    "oos_pf": res_oos["pf"],
                    "oos_pips": res_oos["net_pips"],
                    "oos_r": res_oos["total_r"],
                    "full_tr": res_full["trades"],
                    "full_wr": res_full["wr"],
                    "full_pf": res_full["pf"],
                    "full_pips": res_full["net_pips"],
                    "full_r": res_full["total_r"],
                    "max_dd": res_full["max_dd_pips"],
                    "long_wr": res_full["long_wr"],
                    "short_wr": res_full["short_wr"],
                })

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_sniper_m1_m3_overlay_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nAll simulations complete ({len(res_df)} runs). Results saved to:\n  {out_csv}")

    # Filter for selections with PF > 1.75
    # Criteria: Both IS PF > 1.75 and OOS PF > 1.75 with minimum trade threshold (e.g. OOS >= 15 trades)
    p_high = res_df[(res_df["is_pf"] > 1.75) & (res_df["oos_pf"] > 1.75) & (res_df["oos_tr"] >= 15)].sort_values(by="oos_pf", ascending=False)
    print("\n" + "=" * 90)
    print(f"SELECTIONS ACHIEVING BOTH IS PF > 1.75 AND OOS PF > 1.75 (MIN OOS TRADES >= 15): {len(p_high)}")
    print("=" * 90)
    if len(p_high) > 0:
        for _, row in p_high.iterrows():
            print(f"[{row['combo']}] | {row['timing']} | Overlay: {row['overlay']}")
            print(f"   IS:   {row['is_tr']} tr | {row['is_wr']}% WR | PF {row['is_pf']} | {row['is_pips']:+.1f}p | {row['is_r']:+.1f}R")
            print(f"   OOS:  {row['oos_tr']} tr | {row['oos_wr']}% WR | PF {row['oos_pf']} | {row['oos_pips']:+.1f}p | {row['oos_r']:+.1f}R")
            print(f"   Full: {row['full_tr']} tr | {row['full_wr']}% WR | PF {row['full_pf']} | {row['full_pips']:+.1f}p | {row['full_r']:+.1f}R | MaxDD {row['max_dd']:.1f}p\n")
    else:
        print("No configurations with OOS >= 15 trades met both IS > 1.75 and OOS > 1.75 simultaneously. Inspecting near-misses and relaxing trade threshold...")

    # Also check OOS PF > 1.75 overall
    oos_high = res_df[(res_df["oos_pf"] > 1.75) & (res_df["oos_tr"] >= 10)].sort_values(by="oos_pf", ascending=False)
    print("\n" + "=" * 90)
    print(f"SELECTIONS WITH OOS PF > 1.75 (MIN OOS TRADES >= 10): {len(oos_high)}")
    print("=" * 90)
    for _, row in oos_high.head(15).iterrows():
        print(f"[{row['combo']}] | {row['timing']} | Overlay: {row['overlay']}")
        print(f"   IS:   {row['is_tr']} tr | {row['is_wr']}% WR | PF {row['is_pf']} | {row['is_pips']:+.1f}p")
        print(f"   OOS:  {row['oos_tr']} tr | {row['oos_wr']}% WR | PF {row['oos_pf']} | {row['oos_pips']:+.1f}p")
        print(f"   Full: {row['full_tr']} tr | {row['full_wr']}% WR | PF {row['full_pf']} | {row['full_pips']:+.1f}p | {row['full_r']:+.1f}R\n")

if __name__ == "__main__":
    run_overlay_experiment()
