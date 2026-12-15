"""
EUR/USD: Bull/Bear MTF Combo Overlay Study on Clean SM1/SM3 Strategy
===================================================================
Base Strategy:
- Raw Liquidity Sweeps
- SM1 Alpha >= 0.44
- SM3 Expansion Gate >= 0.44
- Geometry: SL 1.8x ATR / TP 2.5x ATR (Max Hold: 32 bars)

Evaluates overlaying the classic ANT_FOREX Bull/Bear Combos:
1. Static State Combos:
   - Combo 1 State: D1+ H4+ H1+ (Pro-Trend Alignment)
   - Combo 2 State: D1+ H4+ H1- (Deep H1 Pullback Dip)
   - Combo 3 State: D1- H4+ H1+ (H4 Trend Dip)
   - Combo 4 State: D1+ H4- H1+ (D1 Macro Relief Dip)
   - Combo 1+2 Union: D1+ H4+ (Dual-TF Trend Umbrella)
   - Combo 1+3 Union: H4+ H1+ (Intermediate Momentum Umbrella)
   - All 4 Combos Union: (Combo 1 | 2 | 3 | 4)
2. Transition Combos (with M15 Reversal Flip: prev_M15 -> cur_M15):
   - Combo 1 Transition: BULL_BULL_BULL_BEAR -> BULL
   - Combo 2 Transition: BULL_BULL_BEAR_BEAR -> BULL (Inflection Turn)
   - Combo 3 Transition: BEAR_BULL_BULL_BEAR -> BULL
   - Combo 4 Transition: BULL_BEAR_BULL_BEAR -> BULL
   - Combo 1+2 Transition Union

Evaluates across:
- 10-Year Out-of-Sample Holdout (Nov 2016 - Oct 2026, 244,584 bars)
- Recent 1-Year OOS (Oct 2025 - Oct 2026, 24,901 bars)
- Full 12.8-Year Dataset (315,084 bars)
- Both 24/5 Raw and London/NY Session Hours (06:00 - 18:00 UTC)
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

from research.train_and_prune_sm_models import compute_clean_sm_features

PIP_MULT = 10000.0
SPREAD_VAL = 1.2 / PIP_MULT

def fast_sim(opens, highs, lows, closes, atrs, times, sig_l, sig_s, sl_mult=1.8, tp_mult=2.5, max_hold=32, start_idx=70500, end_idx=None):
    n = len(opens)
    if end_idx is None: end_idx = n
    trades = []
    i = start_idx
    while i < end_idx - max_hold - 2:
        is_l, is_s = sig_l[i], sig_s[i]
        if not is_l and not is_s or (is_l and is_s):
            i += 1
            continue
        side = 1 if is_l else -1
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067
        sl_dist, tp_dist = sl_mult * cur_atr, tp_mult * cur_atr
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
        
        for b in range(e_bar, min(e_bar + max_hold, end_idx)):
            cur_h, cur_l = highs[b], lows[b]
            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_r = -1.0; exit_bar = b; break
                elif cur_h >= mkt_tp:
                    mkt_r = tp_mult / sl_mult; exit_bar = b; break
            else:
                if (cur_h + SPREAD_VAL) >= mkt_sl:
                    mkt_r = -1.0; exit_bar = b; break
                elif (cur_l + SPREAD_VAL) <= mkt_tp:
                    mkt_r = tp_mult / sl_mult; exit_bar = b; break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + SPREAD_VAL))
            mkt_r = diff / sl_dist
            
        trades.append(mkt_r)
        i = exit_bar + 1
        
    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd": 0.0}
    
    t_arr = np.array(trades)
    w = t_arr[t_arr > 0].sum()
    l = abs(t_arr[t_arr < 0].sum())
    pf = round(float(w / l), 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(float((t_arr > 0).mean() * 100), 1)
    net_r = round(float(t_arr.sum()), 2)
    cum = np.cumsum(t_arr)
    max_dd = round(float(abs(np.min(cum - np.maximum.accumulate(cum)))), 2)
    return {"trades": len(trades), "wr": wr, "pf": pf, "net_r": net_r, "max_dd": max_dd}

def main():
    print("=" * 95)
    print("🐂🐻 EUR/USD: BULL/BEAR MTF COMBO OVERLAY LABORATORY ON SM1/SM3")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
    print(f"Loading data from {data_path}...")
    df_raw = pd.read_parquet(data_path)
    df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True)
    df_raw.sort_values("time", inplace=True)
    df_raw.reset_index(drop=True, inplace=True)
    n = len(df_raw)

    print("Computing clean SM features...")
    df = compute_clean_sm_features(df_raw)

    print("Loading models...")
    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    mtf_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib")

    clf_sm1 = sm_bundle["sm1_model"]
    clf_sm3 = sm_bundle["sm3_model"]
    sm1_cols = sm_bundle["sm1_features"]
    sm3_cols = sm_bundle["sm3_features"]

    p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
    p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]
    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].values)[:, 1]
    p_m15 = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].values)[:, 1]

    d1_bull = p_d1 >= 0.50
    h4_bull = p_h4 >= 0.50
    h1_bull = p_h1 >= 0.50
    m15_bull = p_m15 >= 0.50

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]
    m15_turn_l = (~prev_m15) & m15_bull
    m15_turn_s = prev_m15 & (~m15_bull)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    active_session = (hours >= 6) & (hours < 18)

    # Base Signals: Clean SM1/SM3 (SM1 >= 0.44, SM3 >= 0.44, Raw Liquidity Sweeps)
    base_l = (df["is_long_sweep"].values == 1) & (df["p_sm1_l"].values >= 0.44) & (df["p_sm3"].values >= 0.44)
    base_s = (df["is_short_sweep"].values == 1) & (df["p_sm1_s"].values >= 0.44) & (df["p_sm3"].values >= 0.44)

    # =========================================================================
    # DEFINING THE BULL / BEAR COMBOS
    # =========================================================================
    # Combo 1 State: D1+ H4+ H1+ (Pro-Trend)
    c1_l = d1_bull & h4_bull & h1_bull
    c1_s = (~d1_bull) & (~h4_bull) & (~h1_bull)

    # Combo 2 State: D1+ H4+ H1- (Deep H1 Dip)
    c2_l = d1_bull & h4_bull & (~h1_bull)
    c2_s = (~d1_bull) & (~h4_bull) & h1_bull

    # Combo 3 State: D1- H4+ H1+ (H4 Trend Dip)
    c3_l = (~d1_bull) & h4_bull & h1_bull
    c3_s = d1_bull & (~h4_bull) & (~h1_bull)

    # Combo 4 State: D1+ H4- H1+ (D1 Macro Relief Dip)
    c4_l = d1_bull & (~h4_bull) & h1_bull
    c4_s = (~d1_bull) & h4_bull & (~h1_bull)

    # Combo Unions
    c1_c2_l = c1_l | c2_l   # Equivalent to D1 Bull + H4 Bull (Any H1)
    c1_c2_s = c1_s | c2_s
    c1_c3_l = c1_l | c3_l   # Equivalent to H4 Bull + H1 Bull (Any D1)
    c1_c3_s = c1_s | c3_s
    all4_l = c1_l | c2_l | c3_l | c4_l
    all4_s = c1_s | c2_s | c3_s | c4_s

    # Transition Combos (with M15 Turn)
    c1_turn_l = c1_l & m15_turn_l
    c1_turn_s = c1_s & m15_turn_s
    c2_turn_l = c2_l & m15_turn_l
    c2_turn_s = c2_s & m15_turn_s
    c3_turn_l = c3_l & m15_turn_l
    c3_turn_s = c3_s & m15_turn_s
    c4_turn_l = c4_l & m15_turn_l
    c4_turn_s = c4_s & m15_turn_s
    c1_c2_turn_l = (c1_l | c2_l) & m15_turn_l
    c1_c2_turn_s = (c1_s | c2_s) & m15_turn_s

    combos_catalogue = [
        ("00. Clean SM1/SM3 Baseline (No Combo Overlay)", np.ones(n, dtype=bool), np.ones(n, dtype=bool)),
        
        # Static MTF State Combos
        ("01. Combo 1 State (D1+ H4+ H1+ Pro-Trend)", c1_l, c1_s),
        ("02. Combo 2 State (D1+ H4+ H1- Deep H1 Dip)", c2_l, c2_s),
        ("03. Combo 3 State (D1- H4+ H1+ H4 Trend Dip)", c3_l, c3_s),
        ("04. Combo 4 State (D1+ H4- H1+ D1 Relief Dip)", c4_l, c4_s),
        ("05. Combo 1 + 2 Combined (D1+ H4+ Dual-TF Trend)", c1_c2_l, c1_c2_s),
        ("06. Combo 1 + 3 Combined (H4+ H1+ Pro-Momentum)", c1_c3_l, c1_c3_s),
        ("07. All 4 Pro-Regime Combos (C1 | C2 | C3 | C4)", all4_l, all4_s),

        # Transition Combos (Requiring M15 Reversal Turn)
        ("08. Combo 1 Transition (BULL_BULL_BULL_BEAR -> BULL)", c1_turn_l, c1_turn_s),
        ("09. Combo 2 Transition (BULL_BULL_BEAR_BEAR -> BULL)", c2_turn_l, c2_turn_s),
        ("10. Combo 3 Transition (BEAR_BULL_BULL_BEAR -> BULL)", c3_turn_l, c3_turn_s),
        ("11. Combo 4 Transition (BULL_BEAR_BULL_BEAR -> BULL)", c4_turn_l, c4_turn_s),
        ("12. Combo 1 + 2 Transition Union", c1_c2_turn_l, c1_c2_turn_s)
    ]

    oos_start = 70500
    idx_1y = n - 24901
    results = []

    print(f"\nSimulating {len(combos_catalogue)} Bull/Bear Combo overlays across 24/5 Raw and Session Hours...")

    for name, mask_l, mask_s in combos_catalogue:
        sig_l_raw = base_l & mask_l
        sig_s_raw = base_s & mask_s

        sig_l_sess = base_l & mask_l & active_session
        sig_s_sess = base_s & mask_s & active_session

        # 24/5 Raw
        res_raw_oos = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_raw, sig_s_raw, sl_mult=1.8, tp_mult=2.5, start_idx=oos_start, end_idx=n)
        res_raw_1y = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_raw, sig_s_raw, sl_mult=1.8, tp_mult=2.5, start_idx=idx_1y, end_idx=n)
        res_raw_all = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_raw, sig_s_raw, sl_mult=1.8, tp_mult=2.5, start_idx=0, end_idx=n)

        # Session Hours (06-18 UTC)
        res_sess_oos = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_sess, sig_s_sess, sl_mult=1.8, tp_mult=2.5, start_idx=oos_start, end_idx=n)
        res_sess_1y = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_sess, sig_s_sess, sl_mult=1.8, tp_mult=2.5, start_idx=idx_1y, end_idx=n)
        res_sess_all = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_sess, sig_s_sess, sl_mult=1.8, tp_mult=2.5, start_idx=0, end_idx=n)

        results.append({
            "Combo_Overlay": name,
            "Raw_OOS_Trades": res_raw_oos["trades"], "Raw_OOS_WR": res_raw_oos["wr"], "Raw_OOS_PF": res_raw_oos["pf"], "Raw_OOS_Net_R": res_raw_oos["net_r"], "Raw_OOS_DD": res_raw_oos["max_dd"],
            "Raw_1Y_PF": res_raw_1y["pf"], "Raw_1Y_Net_R": res_raw_1y["net_r"], "Raw_All_PF": res_raw_all["pf"], "Raw_All_Net_R": res_raw_all["net_r"],
            "Sess_OOS_Trades": res_sess_oos["trades"], "Sess_OOS_WR": res_sess_oos["wr"], "Sess_OOS_PF": res_sess_oos["pf"], "Sess_OOS_Net_R": res_sess_oos["net_r"], "Sess_OOS_DD": res_sess_oos["max_dd"],
            "Sess_1Y_PF": res_sess_1y["pf"], "Sess_1Y_Net_R": res_sess_1y["net_r"], "Sess_All_PF": res_sess_all["pf"], "Sess_All_Net_R": res_sess_all["net_r"]
        })

    res_df = pd.DataFrame(results)

    # Save CSV
    csv_path = PROJECT_ROOT / "research" / "features" / "eurusd_sm_bull_bear_combo_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"\n[SAVED] Full Combo Results saved to: {csv_path}")

    print("\n" + "=" * 95)
    print("BULL/BEAR COMBO OVERLAYS UNDER 24/5 RAW EXECUTION (SORTED BY OOS NET R):")
    print("=" * 95)
    cols_raw = ["Combo_Overlay", "Raw_OOS_Trades", "Raw_OOS_WR", "Raw_OOS_PF", "Raw_OOS_Net_R", "Raw_OOS_DD", "Raw_1Y_PF", "Raw_1Y_Net_R", "Raw_All_PF", "Raw_All_Net_R"]
    print(res_df.sort_values(by="Raw_OOS_Net_R", ascending=False)[cols_raw].to_string(index=False))

    print("\n" + "=" * 95)
    print("BULL/BEAR COMBO OVERLAYS UNDER LONDON/NY SESSION HOURS (SORTED BY OOS NET R):")
    print("=" * 95)
    cols_sess = ["Combo_Overlay", "Sess_OOS_Trades", "Sess_OOS_WR", "Sess_OOS_PF", "Sess_OOS_Net_R", "Sess_OOS_DD", "Sess_1Y_PF", "Sess_1Y_Net_R", "Sess_All_PF", "Sess_All_Net_R"]
    print(res_df.sort_values(by="Sess_OOS_Net_R", ascending=False)[cols_sess].to_string(index=False))

if __name__ == "__main__":
    main()
