"""
EUR/USD: 5-Layer Sniper MTF Overlay Laboratory on Clean SM1/SM3 Strategy
========================================================================
Base Strategy:
- Raw Liquidity Sweeps (20-bar rolling highs/lows)
- SM1 Alpha >= 0.44
- SM3 Expansion Gate >= 0.44
- Geometry: SL 1.8x ATR / TP 2.5x ATR (Max Hold: 32 bars)
- Zero candle anatomy overlays (clean entries at next open)

Objective:
Systematically evaluate overlaying the 5-Layer MTF Bull/Bear Model:
- Layer 1: W1 Macro Trend (w1_ret_4w >= 0)
- Layer 2: D1 TrendNet (p_d1 >= 0.50, strict >= 0.53)
- Layer 3: H4 Strong TrendNet (p_h4 >= 0.50, strict >= 0.53)
- Layer 4: H1 TrendNet (p_h1 >= 0.50)
- Layer 5: M15 Micro TrendNet (p_m15 >= 0.50)
- Confluences: Dual (D1+H4), Triple (D1+H4+H1), Quad, Full 5-Layer Master
- Sniper Setups: Continuation Elite, Deep Pullback Expansion, Symmetric Elite 4
- Layer Scores: >=1, >=2, >=3, >=4, ==5 of 5
- Anti-Adverse Shields: H4 Anti-Adverse, Dual D1+H4 Shield

Evaluates across:
1. 10-Year Out-of-Sample Holdout (Bars 70,500 to 315,084, Nov 2016 - Oct 2026)
2. Recent 1-Year OOS (Last 24,901 bars, Oct 2025 - Oct 2026)
3. Total 12.8-Year Full Dataset (315,084 bars)
4. Both 24/5 Raw and London/NY Session Hours (06:00 - 18:00 UTC)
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
    print("=" * 85)
    print("🎯 EUR/USD: 5-LAYER SNIPER MTF OVERLAY LABORATORY ON SM1/SM3")
    print("=" * 85)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
    print(f"Loading data from {data_path}...")
    df_raw = pd.read_parquet(data_path)
    df_raw["time"] = pd.to_datetime(df_raw["time"], utc=True)
    df_raw.sort_values("time", inplace=True)
    df_raw.reset_index(drop=True, inplace=True)
    n = len(df_raw)

    print("Computing clean SM features...")
    df = compute_clean_sm_features(df_raw)

    print("Loading SM1/SM3 and MTF models...")
    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    mtf_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib")

    clf_sm1 = sm_bundle["sm1_model"]
    clf_sm3 = sm_bundle["sm3_model"]
    sm1_cols = sm_bundle["sm1_features"]
    sm3_cols = sm_bundle["sm3_features"]

    print("Generating predictions...")
    p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
    p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]
    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].values)[:, 1]
    p_m15 = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].values)[:, 1]
    w1_ret = df["w1_ret_4w"].values if "w1_ret_4w" in df.columns else np.zeros(n)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    active_session = (hours >= 6) & (hours < 18)

    # Base Signals (Champion: SM1 >= 0.44, SM3 >= 0.44, Raw Liquidity Sweeps)
    base_l = (df["is_long_sweep"].values == 1) & (df["p_sm1_l"].values >= 0.44) & (df["p_sm3"].values >= 0.44)
    base_s = (df["is_short_sweep"].values == 1) & (df["p_sm1_s"].values >= 0.44) & (df["p_sm3"].values >= 0.44)

    # Construct the 5 Sniper Layers
    # Layer 1: W1 Macro Trend
    l1_l = w1_ret >= 0.0
    l1_s = w1_ret < 0.0

    # Layer 2: D1 TrendNet
    l2_l = p_d1 >= 0.50
    l2_s = p_d1 <= 0.50
    l2_str_l = p_d1 >= 0.53
    l2_str_s = p_d1 <= 0.47

    # Layer 3: H4 Strong TrendNet
    l3_l = p_h4 >= 0.50
    l3_s = p_h4 <= 0.50
    l3_str_l = p_h4 >= 0.53
    l3_str_s = p_h4 <= 0.47

    # Layer 4: H1 TrendNet
    l4_l = p_h1 >= 0.50
    l4_s = p_h1 <= 0.50

    # Layer 5: M15 Micro TrendNet
    l5_l = p_m15 >= 0.50
    l5_s = p_m15 <= 0.50

    # Anti-Adverse Shields
    h4_shield_l = p_h4 >= 0.40
    h4_shield_s = p_h4 <= 0.60
    d1_shield_l = p_d1 >= 0.40
    d1_shield_s = p_d1 <= 0.60
    dual_shield_l = h4_shield_l & d1_shield_l
    dual_shield_s = h4_shield_s & d1_shield_s

    # Layer Scores (0 to 5)
    layer_score_l = (l1_l.astype(int) + l2_l.astype(int) + l3_l.astype(int) + l4_l.astype(int) + l5_l.astype(int))
    layer_score_s = (l1_s.astype(int) + l2_s.astype(int) + l3_s.astype(int) + l4_s.astype(int) + l5_s.astype(int))

    # Sniper Structural Setups
    # 1. Continuation: D1 + H4 + H1 aligned
    sniper_cont_l = l2_l & l3_l & l4_l
    sniper_cont_s = l2_s & l3_s & l4_s

    # 2. Deep Pullback Expansion: D1 Bull, H4 Bull, H1 Bear (for Long dip buy)
    sniper_pull_l = l2_l & l3_l & (~l4_l)
    sniper_pull_s = l2_s & l3_s & (~l4_s)

    # 3. Symmetric Elite 4: Continuation OR Pullback
    sniper_elite_l = sniper_cont_l | sniper_pull_l
    sniper_elite_s = sniper_cont_s | sniper_pull_s

    # Overlay catalogue
    overlays = [
        ("00. Pure Clean Baseline (No Overlay)", np.ones(n, dtype=bool), np.ones(n, dtype=bool)),
        
        # Single Layers
        ("01. Layer 1 Only: W1 Macro Trend", l1_l, l1_s),
        ("02. Layer 2 Only: D1 TrendNet (>= 0.50)", l2_l, l2_s),
        ("03. Layer 2 Strict: D1 Conviction (>= 0.53)", l2_str_l, l2_str_s),
        ("04. Layer 3 Only: H4 Strong TrendNet (>= 0.50)", l3_l, l3_s),
        ("05. Layer 3 Strict: H4 Conviction (>= 0.53)", l3_str_l, l3_str_s),
        ("06. Layer 4 Only: H1 TrendNet (>= 0.50)", l4_l, l4_s),
        ("07. Layer 5 Only: M15 Micro TrendNet (>= 0.50)", l5_l, l5_s),

        # Multi-Layer Confluences
        ("08. Dual Confluence: D1 + H4 Aligned", l2_l & l3_l, l2_s & l3_s),
        ("09. Dual Strict: D1 + H4 Conviction (>= 0.53)", l2_str_l & l3_str_l, l2_str_s & l3_str_s),
        ("10. Triple Confluence: D1 + H4 + H1 Aligned", l2_l & l3_l & l4_l, l2_s & l3_s & l4_s),
        ("11. Quad Confluence: D1 + H4 + H1 + M15", l2_l & l3_l & l4_l & l5_l, l2_s & l3_s & l4_s & l5_s),
        ("12. Full 5-Layer Master Confluence (W1..M15)", layer_score_l == 5, layer_score_s == 5),

        # Sniper Setups
        ("13. Sniper Continuation Elite (D1+H4+H1)", sniper_cont_l, sniper_cont_s),
        ("14. Sniper Deep Pullback Expansion (D1+H4+H1_Dip)", sniper_pull_l, sniper_pull_s),
        ("15. Symmetric Elite 4 (Continuation + Pullback)", sniper_elite_l, sniper_elite_s),

        # Anti-Adverse Shields
        ("16. H4 Anti-Adverse Shield (Veto p_h4 < 0.40)", h4_shield_l, h4_shield_s),
        ("17. D1 Anti-Adverse Shield (Veto p_d1 < 0.40)", d1_shield_l, d1_shield_s),
        ("18. Dual D1+H4 Anti-Adverse Shield", dual_shield_l, dual_shield_s),

        # Layer Scores
        ("19. Layer Score >= 2 of 5 Layers", layer_score_l >= 2, layer_score_s >= 2),
        ("20. Layer Score >= 3 of 5 Layers", layer_score_l >= 3, layer_score_s >= 3),
        ("21. Layer Score >= 4 of 5 Layers", layer_score_l >= 4, layer_score_s >= 4),
        ("22. Layer Score == 5 of 5 Layers", layer_score_l == 5, layer_score_s == 5)
    ]

    oos_start = 70500
    idx_1y = n - 24901
    results = []

    print(f"\nSimulating {len(overlays)} overlays across 24/5 Raw and Session Hours...")

    for name, mask_l, mask_s in overlays:
        sig_l_raw = base_l & mask_l
        sig_s_raw = base_s & mask_s

        sig_l_sess = base_l & mask_l & active_session
        sig_s_sess = base_s & mask_s & active_session

        # 24/5 Raw execution
        res_raw_oos = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_raw, sig_s_raw, sl_mult=1.8, tp_mult=2.5, start_idx=oos_start, end_idx=n)
        res_raw_1y = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_raw, sig_s_raw, sl_mult=1.8, tp_mult=2.5, start_idx=idx_1y, end_idx=n)
        res_raw_all = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_raw, sig_s_raw, sl_mult=1.8, tp_mult=2.5, start_idx=0, end_idx=n)

        # Session Hours execution (06-18 UTC)
        res_sess_oos = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_sess, sig_s_sess, sl_mult=1.8, tp_mult=2.5, start_idx=oos_start, end_idx=n)
        res_sess_1y = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_sess, sig_s_sess, sl_mult=1.8, tp_mult=2.5, start_idx=idx_1y, end_idx=n)
        res_sess_all = fast_sim(opens, highs, lows, closes, atrs, times, sig_l_sess, sig_s_sess, sl_mult=1.8, tp_mult=2.5, start_idx=0, end_idx=n)

        results.append({
            "Overlay": name,
            "Raw_OOS_Trades": res_raw_oos["trades"], "Raw_OOS_WR": res_raw_oos["wr"], "Raw_OOS_PF": res_raw_oos["pf"], "Raw_OOS_Net_R": res_raw_oos["net_r"], "Raw_OOS_DD": res_raw_oos["max_dd"],
            "Raw_1Y_Trades": res_raw_1y["trades"], "Raw_1Y_PF": res_raw_1y["pf"], "Raw_1Y_Net_R": res_raw_1y["net_r"],
            "Raw_All_PF": res_raw_all["pf"], "Raw_All_Net_R": res_raw_all["net_r"],
            "Sess_OOS_Trades": res_sess_oos["trades"], "Sess_OOS_WR": res_sess_oos["wr"], "Sess_OOS_PF": res_sess_oos["pf"], "Sess_OOS_Net_R": res_sess_oos["net_r"], "Sess_OOS_DD": res_sess_oos["max_dd"],
            "Sess_1Y_Trades": res_sess_1y["trades"], "Sess_1Y_PF": res_sess_1y["pf"], "Sess_1Y_Net_R": res_sess_1y["net_r"],
            "Sess_All_PF": res_sess_all["pf"], "Sess_All_Net_R": res_sess_all["net_r"]
        })

    res_df = pd.DataFrame(results)

    # Save to CSV
    csv_path = PROJECT_ROOT / "research" / "features" / "eurusd_sm_5layer_sniper_overlay_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"\n[SAVED] Full 5-Layer Overlay results saved to: {csv_path}")

    print("\n" + "=" * 85)
    print("TOP 10 OVERLAYS BY 10-YEAR OUT-OF-SAMPLE PROFIT FACTOR (SESSION HOURS):")
    print("=" * 85)
    cols_sess = ["Overlay", "Sess_OOS_Trades", "Sess_OOS_WR", "Sess_OOS_PF", "Sess_OOS_Net_R", "Sess_OOS_DD", "Sess_1Y_PF", "Sess_1Y_Net_R", "Sess_All_PF", "Sess_All_Net_R"]
    print(res_df.sort_values(by="Sess_OOS_PF", ascending=False)[cols_sess].head(12).to_string(index=False))

    print("\n" + "=" * 85)
    print("TOP 10 OVERLAYS BY 10-YEAR OUT-OF-SAMPLE PROFIT FACTOR (24/5 RAW):")
    print("=" * 85)
    cols_raw = ["Overlay", "Raw_OOS_Trades", "Raw_OOS_WR", "Raw_OOS_PF", "Raw_OOS_Net_R", "Raw_OOS_DD", "Raw_1Y_PF", "Raw_1Y_Net_R", "Raw_All_PF", "Raw_All_Net_R"]
    print(res_df.sort_values(by="Raw_OOS_PF", ascending=False)[cols_raw].head(12).to_string(index=False))

if __name__ == "__main__":
    main()
