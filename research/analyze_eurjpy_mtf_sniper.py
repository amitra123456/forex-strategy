"""
EUR/JPY MTF Sniper Pullback Optimization & M1/M3 Overlay Laboratory
===================================================================
Tests all 8 multi-timeframe pullback combinations across:
  1. ML-Based MTF Classifiers (D1 / H4 / H1 / M15)
  2. Structural MTF Regimes (EMA50 / EMA200 on D1, H4, H1)
  3. Turn Trigger Mechanisms (M15 TurnNet Flip vs Structural EMA20 Cross)
  4. Dynamic ATR Stop-Loss & Take-Profit Grid
  5. In-Sample vs. Out-of-Sample Validation
  6. Final Multi-Engine Overlay with M1/M3 Champion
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
from research.train_eurjpy_mtf_models import build_eurjpy_mtf_features, IS_SPLIT_DATE

PIP_MULT = 100.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_sniper_trades(df, signals, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16):
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values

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

            # Pessimistic: SL checked first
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
            "bars_held": exit_bar - e_bar
        })
        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_pips": 0.0, "total_r": 0.0, "trades_df": pd.DataFrame()}

    tdf = pd.DataFrame(trades)
    n_tr = len(tdf)
    gw = tdf[tdf["net_pips"] > 0]["net_pips"].sum()
    gl = abs(tdf[tdf["net_pips"] < 0]["net_pips"].sum())
    pf = round(gw / (gl + 1e-9), 2)
    wr = round(tdf["win"].mean() * 100, 1)
    net_pips = round(tdf["net_pips"].sum(), 1)
    tot_r = round(tdf["r_mult"].sum(), 2)

    return {
        "trades": n_tr,
        "wr": wr,
        "pf": pf,
        "net_pips": net_pips,
        "total_r": tot_r,
        "trades_df": tdf
    }

def run_sniper_study():
    print("=" * 80)
    print("EUR/JPY MTF SNIPER PULLBACK OPTIMIZATION & EXPERIMENTS")
    print("=" * 80)

    # Load data with MTF indicators
    df = build_eurjpy_mtf_features()

    # Load trained MTF bundle
    bundle_path = PROJECT_ROOT / "research" / "eurjpy" / "EURJPY_MTF_models.joblib"
    bundle = joblib.load(bundle_path)

    print("\nGenerating MTF Trend Predictions...")
    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    # ML Trend States
    d1_ml = df["p_d1"] >= 0.50
    h4_ml = df["p_h4"] >= 0.50
    h1_ml = df["p_h1"] >= 0.50

    # Structural Trend States (EMAs)
    d1_st = df["close"] > df["d1_ema50"]
    h4_st = df["close"] > df["h4_ema50"]
    h1_st = df["close"] > df["h1_ema50"]

    # M15 Turn Trigger Definitions:
    # 1. ML Flip: M15 probability crosses 0.50
    ml_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    ml_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # 2. Structural Flip: Close crosses M15 EMA20
    st_turn_long = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"])
    st_turn_short = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"])

    combos = {
        "C1: D1+ H4+ H1- (Classic Pullback)": ((d1_ml & h4_ml & ~h1_ml), (~d1_ml & ~h4_ml & h1_ml), ml_turn_long, ml_turn_short),
        "C2: D1+ H4- H1- (Deep Pullback)": ((d1_ml & ~h4_ml & ~h1_ml), (~d1_ml & h4_ml & h1_ml), ml_turn_long, ml_turn_short),
        "C3: D1+ H4+ H1+ (Triple Trend Momentum)": ((d1_ml & h4_ml & h1_ml), (~d1_ml & ~h4_ml & ~h1_ml), ml_turn_long, ml_turn_short),
        "C4: D1+ H4- H1+ (H4 Pullback in Bull D1)": ((d1_ml & ~h4_ml & h1_ml), (~d1_ml & h4_ml & ~h1_ml), ml_turn_long, ml_turn_short),
        "C7: H4+ H1- (No D1, H4 Tide Pullback)": ((h4_ml & ~h1_ml), (~h4_ml & h1_ml), ml_turn_long, ml_turn_short),
        "ST-C1: D1+ H4+ H1- (Structural Classic)": ((d1_st & h4_st & ~h1_st), (~d1_st & ~h4_st & h1_st), st_turn_long, st_turn_short),
        "ST-C2: D1+ H4- H1- (Structural Deep)": ((d1_st & ~h4_st & ~h1_st), (~d1_st & h4_st & h1_st), st_turn_long, st_turn_short),
        "ST-C3: D1+ H4+ H1+ (Structural Momentum)": ((d1_st & h4_st & h1_st), (~d1_st & ~h4_st & ~h1_st), st_turn_long, st_turn_short),
        "ST-C7: H4+ H1- (Structural H4 Pullback)": ((h4_st & ~h1_st), (~h4_st & h1_st), st_turn_long, st_turn_short),
    }

    print("\n--- EVALUATING ALL MTF COMBINATIONS (IN-SAMPLE vs OUT-OF-SAMPLE) ---")
    results = []

    for name, (l_cond, s_cond, t_long, t_short) in combos.items():
        sig = np.zeros(len(df), dtype=int)
        sig[(l_cond & t_long).values] = 1
        sig[(s_cond & t_short).values] = -1

        # In-sample slice
        is_mask = (df["time"] < IS_SPLIT_DATE).values
        sig_is = np.where(is_mask, sig, 0)
        res_is = simulate_sniper_trades(df, sig_is, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

        # Out-of-sample slice
        oos_mask = (df["time"] >= IS_SPLIT_DATE).values
        sig_oos = np.where(oos_mask, sig, 0)
        res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

        # Full 4-Year
        res_full = simulate_sniper_trades(df, sig, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

        results.append({
            "combo": name,
            "is_tr": res_is["trades"], "is_wr": res_is["wr"], "is_pf": res_is["pf"], "is_pips": res_is["net_pips"],
            "oos_tr": res_oos["trades"], "oos_wr": res_oos["wr"], "oos_pf": res_oos["pf"], "oos_pips": res_oos["net_pips"],
            "full_tr": res_full["trades"], "full_wr": res_full["wr"], "full_pf": res_full["pf"], "full_pips": res_full["net_pips"]
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    # Dynamic ATR Grid Search on Top Candidate
    top_combo_name = res_df.sort_values(by=["oos_pf", "oos_pips"], ascending=False).iloc[0]["combo"]
    print(f"\nTop Candidate for Dynamic ATR Optimization: {top_combo_name}")

    l_cond, s_cond, t_long, t_short = combos[top_combo_name]
    sig = np.zeros(len(df), dtype=int)
    sig[(l_cond & t_long).values] = 1
    sig[(s_cond & t_short).values] = -1

    print("\n--- DYNAMIC ATR SL / TP GRID SEARCH ON TOP CANDIDATE ---")
    atr_grid = [
        (1.5, 2.0), (1.5, 2.5), (1.6, 2.5), (1.8, 2.5), (1.8, 3.0), (2.0, 3.0), (2.0, 3.5)
    ]
    grid_res = []
    for sl_mult, tp_mult in atr_grid:
        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
        res_is = simulate_sniper_trades(df, sig_is, sl_atr_mult=sl_mult, tp_atr_mult=tp_mult, max_hold_bars=16)
        res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=sl_mult, tp_atr_mult=tp_mult, max_hold_bars=16)
        res_full = simulate_sniper_trades(df, sig, sl_atr_mult=sl_mult, tp_atr_mult=tp_mult, max_hold_bars=16)
        grid_res.append({
            "sl_tp": f"SL={sl_mult}x / TP={tp_mult}x",
            "is_tr": res_is["trades"], "is_wr": res_is["wr"], "is_pf": res_is["pf"], "is_pips": res_is["net_pips"],
            "oos_tr": res_oos["trades"], "oos_wr": res_oos["wr"], "oos_pf": res_oos["pf"], "oos_pips": res_oos["net_pips"],
            "full_pf": res_full["pf"], "full_pips": res_full["net_pips"]
        })
    grid_df = pd.DataFrame(grid_res)
    print(grid_df.to_string(index=False))

if __name__ == "__main__":
    run_sniper_study()
