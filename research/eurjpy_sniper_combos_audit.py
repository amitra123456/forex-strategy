"""
EUR/JPY SNIPER SYSTEM: COMPREHENSIVE BULL/BEAR COMBOS & ENTRY TIMING AUDIT
==========================================================================
Parameters:
  - Stop-Loss:     2.0 x ATR14
  - Take-Profit:   2.8 x ATR14
  - Breakeven:     STRICTLY DISABLED
  - Spread:        1.2 pips
  - Entry Trigger: Strictly when M15 turns in the direction of the trade
  - Entry Timings: T0 (Immediate), T+1 (1 Candle Delay), T+2 (2 Candle Delay)
  - Partitions:    In-Sample (to May 2025) vs Out-of-Sample (Jun 2025 - Oct 2026) vs Full 4Y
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
    """
    Simulates trades with dynamic ATR targets and entry delay:
      - entry_delay_bars = 0: T0 entry (immediate at open of next candle i+1)
      - entry_delay_bars = 1: T+1 entry (open of candle i+2)
      - entry_delay_bars = 2: T+2 entry (open of candle i+3)
    """
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values

    trades = []
    i = 0
    # ensure room for delay + holding period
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

            # Pessimistic execution: SL checked before TP
            if side == 1:
                if cur_l <= sl_p:
                    exit_p = sl_p
                    exit_bar = b
                    hit_sl = True
                    break
                elif cur_h >= tp_p:
                    exit_p = tp_p
                    exit_bar = b
                    hit_tp = True
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    exit_p = sl_p
                    exit_bar = b
                    hit_sl = True
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
                    exit_p = tp_p
                    exit_bar = b
                    hit_tp = True
                    break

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
        # advance past the trade exit to prevent overlapping contamination
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_pips": 0.0, "total_r": 0.0, "max_dd_pips": 0.0, "long_wr": 0.0, "short_wr": 0.0, "trades_df": pd.DataFrame()}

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
        "trades": n_tr,
        "wr": wr,
        "pf": pf,
        "net_pips": net_pips,
        "total_r": tot_r,
        "max_dd_pips": max_dd_pips,
        "long_wr": l_wr,
        "short_wr": s_wr,
        "trades_df": tdf
    }

def run_sniper_combos_audit():
    print("=" * 85)
    print("EUR/JPY SNIPER LAB: AUDITING ALL BULL/BEAR COMBOS WITH 2.8 ATR TP & 2.0 ATR SL")
    print("=" * 85)

    df, m1_feat_cols = build_airtight_mtf_dataset()

    # Load retrained zero-leakage MTF bundle
    bundle_path = PROJECT_ROOT / "models" / "live" / "EURJPY_MTF_models.joblib"
    bundle = joblib.load(bundle_path)

    print("\nGenerating Multi-Timeframe Predictions...")
    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    # ML Trend States: True = Bullish, False = Bearish
    d1_ml = df["p_d1"] >= 0.50
    h4_ml = df["p_h4"] >= 0.50
    h1_ml = df["p_h1"] >= 0.50

    # Structural Trend States: True = Bullish (Price > EMA50)
    d1_st = df["close"] > df["d1_ema50"]
    h4_st = df["close"] > df["h4_ema50"]
    h1_st = df["close"] > df["h1_ema50"]

    # M15 Turn Trigger:
    # 1. ML Flip: M15 probability flips across 0.50 into trade direction
    ml_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    ml_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # 2. Structural Turn: Prior M15 candle was counter-trend, current candle closes in trade direction crossing EMA20
    st_turn_long = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"]) & (df["close"] > df["open"])
    st_turn_short = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"]) & (df["close"] < df["open"])

    # Define all 8 Combos for ML Contexts
    combos_ml = {
        "C1: Bu-Bu-Br (Classic Pullback)": (
            (d1_ml & h4_ml & ~h1_ml),              # Long: D1+ H4+ H1-
            (~d1_ml & ~h4_ml & h1_ml),             # Short: D1- H4- H1+
        ),
        "C2: Bu-Br-Br (Deep Pullback)": (
            (d1_ml & ~h4_ml & ~h1_ml),             # Long: D1+ H4- H1-
            (~d1_ml & h4_ml & h1_ml),              # Short: D1- H4+ H1+
        ),
        "C3: Bu-Bu-Bu (Triple Trend Momentum)": (
            (d1_ml & h4_ml & h1_ml),               # Long: D1+ H4+ H1+
            (~d1_ml & ~h4_ml & ~h1_ml),            # Short: D1- H4- H1-
        ),
        "C4: Bu-Br-Bu (H4 Dip, H1 Wave Bull)": (
            (d1_ml & ~h4_ml & h1_ml),              # Long: D1+ H4- H1+
            (~d1_ml & h4_ml & ~h1_ml),             # Short: D1- H4+ H1-
        ),
        "C5: Br-Bu-Bu (Counter-Daily Rally)": (
            (~d1_ml & h4_ml & h1_ml),              # Long: D1- H4+ H1+
            (d1_ml & ~h4_ml & ~h1_ml),             # Short: D1+ H4- H1-
        ),
        "C6: Br-Bu-Br (Counter-Daily Dip)": (
            (~d1_ml & h4_ml & ~h1_ml),             # Long: D1- H4+ H1-
            (d1_ml & ~h4_ml & h1_ml),              # Short: D1+ H4- H1+
        ),
        "C7: H4-Bu H1-Br (No D1, 2TF Pullback)": (
            (h4_ml & ~h1_ml),                      # Long: H4+ H1-
            (~h4_ml & h1_ml),                      # Short: H4- H1+
        ),
        "C8: H4-Bu H1-Bu (No D1, 2TF Momentum)": (
            (h4_ml & h1_ml),                       # Long: H4+ H1+
            (~h4_ml & ~h1_ml),                     # Short: H4- H1-
        ),
    }

    # Define Structural EMA Combos
    combos_st = {
        "ST-C1: Bu-Bu-Br (Structural Classic)": (
            (d1_st & h4_st & ~h1_st),
            (~d1_st & ~h4_st & h1_st),
        ),
        "ST-C2: Bu-Br-Br (Structural Deep)": (
            (d1_st & ~h4_st & ~h1_st),
            (~d1_st & h4_st & h1_st),
        ),
        "ST-C3: Bu-Bu-Bu (Structural Triple)": (
            (d1_st & h4_st & h1_st),
            (~d1_st & ~h4_st & ~h1_st),
        ),
        "ST-C7: H4-Bu H1-Br (Structural 2TF Pullback)": (
            (h4_st & ~h1_st),
            (~h4_st & h1_st),
        ),
        "ST-C8: H4-Bu H1-Bu (Structural 2TF Momentum)": (
            (h4_st & h1_st),
            (~h4_st & ~h1_st),
        ),
    }

    all_combos = {**combos_ml, **combos_st}

    delays = [
        (0, "T0 (Immediate)"),
        (1, "T+1 (1 Candle Delay)"),
        (2, "T+2 (2 Candle Delay)")
    ]

    all_results = []

    print("\nSimulating all combinations across T0, T+1, and T+2 candle entries (SL=2.0x ATR, TP=2.8x ATR)...")

    for combo_name, (long_ctx, short_ctx) in all_combos.items():
        # Select turn trigger: Structural trigger for structural combos, ML trigger for ML combos
        is_struct = combo_name.startswith("ST-")
        t_long = st_turn_long if is_struct else ml_turn_long
        t_short = st_turn_short if is_struct else ml_turn_short

        sig = np.zeros(len(df), dtype=int)
        sig[(long_ctx & t_long).values] = 1
        sig[(short_ctx & t_short).values] = -1

        for delay_val, delay_label in delays:
            # In-Sample slice
            sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
            res_is = fast_simulate_sniper(df, sig_is, entry_delay_bars=delay_val, sl_atr_mult=2.0, tp_atr_mult=2.8, max_hold_bars=16)

            # Out-of-Sample slice
            sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
            res_oos = fast_simulate_sniper(df, sig_oos, entry_delay_bars=delay_val, sl_atr_mult=2.0, tp_atr_mult=2.8, max_hold_bars=16)

            # Full 4-Year
            res_full = fast_simulate_sniper(df, sig, entry_delay_bars=delay_val, sl_atr_mult=2.0, tp_atr_mult=2.8, max_hold_bars=16)

            all_results.append({
                "combo": combo_name,
                "timing": delay_label,
                "delay": delay_val,
                "is_tr": res_is["trades"],
                "is_wr": res_is["wr"],
                "is_pf": res_is["pf"],
                "is_pips": res_is["net_pips"],
                "oos_tr": res_oos["trades"],
                "oos_wr": res_oos["wr"],
                "oos_pf": res_oos["pf"],
                "oos_pips": res_oos["net_pips"],
                "full_tr": res_full["trades"],
                "full_wr": res_full["wr"],
                "full_pf": res_full["pf"],
                "full_pips": res_full["net_pips"],
                "full_r": res_full["total_r"],
                "max_dd": res_full["max_dd_pips"],
                "long_wr": res_full["long_wr"],
                "short_wr": res_full["short_wr"],
            })

    results_df = pd.DataFrame(all_results)
    
    # Save results to CSV for persistent artifact documentation
    out_csv = PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_sniper_combos_t0_t1_t2_audit.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\nSaved complete results matrix to: {out_csv}")

    # Display Top Performing Combinations by Timing
    for d_val, d_label in delays:
        sub = results_df[results_df["delay"] == d_val].copy()
        sub.sort_values(by=["oos_pf", "full_pf"], ascending=False, inplace=True)
        print("\n" + "=" * 95)
        print(f"RANKINGS FOR {d_label.upper()} ENTRY (TP=2.8 ATR, SL=2.0 ATR)")
        print("=" * 95)
        disp_cols = ["combo", "is_tr", "is_wr", "is_pf", "is_pips", "oos_tr", "oos_wr", "oos_pf", "oos_pips", "full_tr", "full_wr", "full_pf", "full_pips", "full_r"]
        print(sub[disp_cols].to_string(index=False))

    # Timing Comparison Matrix across the Top Combos
    print("\n" + "=" * 95)
    print("TIMING COMPARISON: T0 vs T+1 vs T+2 FOR TOP PERFORMERS")
    print("=" * 95)
    top_combos = ["C3: Bu-Bu-Bu (Triple Trend Momentum)", "C8: H4-Bu H1-Bu (No D1, 2TF Momentum)", "C4: Bu-Br-Bu (H4 Dip, H1 Wave Bull)", "C1: Bu-Bu-Br (Classic Pullback)"]
    sub_top = results_df[results_df["combo"].isin(top_combos)].copy()
    disp_cols_time = ["combo", "timing", "oos_tr", "oos_wr", "oos_pf", "oos_pips", "full_tr", "full_wr", "full_pf", "full_pips", "full_r", "max_dd"]
    print(sub_top.sort_values(by=["combo", "delay"])[disp_cols_time].to_string(index=False))

if __name__ == "__main__":
    run_sniper_combos_audit()
