"""
USD/CAD Production Implementation Backtest:
Validating the MTF Pullback & M15 Candle Turn Enhancements
===========================================================
Tests the exact production implementation:
1. Baseline: 90-Day Decay Window Model (Raw)
2. Enhancement 1: Veto Triple-Trend Extension Chasing (Bull-Bull-Bull & Bear-Bear-Bear)
3. Enhancement 2: Prioritize Classic Pullbacks (Bull-Bull-Bear BUY / Bear-Bear-Bull SELL)
4. Enhancement 3: Enforce M15 Candle Direction Turn (Candle closed Green for BUY / Red for SELL)
5. Enhancement 4: Enforce M15 Candle Reversal Color Flip (Prior Red -> Current Green for BUY)
6. Combined Production Champion: H1 Pullback + M15 Candle In Direction Turn

Evaluated across:
- 1.22-Year Out-of-Sample Holdout (30,439 bars: July 2025 - Oct 2026)
- 2.85-Year In-Sample Dataset (70,544 bars: Sept 2022 - July 2025)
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
sys.path.append(str(PROJECT_ROOT))
from research.evaluate_m1_m3_with_mtf_overlay import fast_simulate_trades

def run_evaluation_suite(df_subset, split_label):
    # Load 90d window models
    m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M1.joblib")
    m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M3.joblib")
    mtf_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_MTF_models.joblib")

    clf_m1 = m1_bundle["model"]
    clf_m3 = m3_bundle["model"]
    clf_d1 = mtf_bundle["clf_d1"]
    clf_h4 = mtf_bundle["clf_h4"]
    clf_h1 = mtf_bundle["clf_h1"]

    m1_feats = m1_bundle["feature_cols"]
    m3_feats = m3_bundle["feature_cols"]
    d1_feats = mtf_bundle["d1_features"]
    h4_feats = mtf_bundle["h4_features"]
    h1_feats = mtf_bundle["h1_features"]

    # Filter to trading window: Hours 12, 13, 15, 16, 17 (New York Trading Windows)
    window_filter = df_subset["hour"].isin([12, 13, 15, 16, 17]) & (~df_subset["is_blackout"]) & (~df_subset["is_ny_deadzone_18utc"])
    eval_df = df_subset[window_filter].copy().reset_index(drop=True)

    # 1. M1 predictions
    p_m1 = clf_m1.predict_proba(eval_df[m1_feats].values)[:, 1]
    eval_df["p_m1"] = p_m1
    eval_df["m1_direction"] = np.where(p_m1 >= 0.50, 1, -1)
    eval_df["oil_tailwind"] = eval_df["m1_direction"] * (-eval_df["wti_ret_16b"])
    eval_df["gold_tailwind"] = eval_df["m1_direction"] * (-eval_df["gold_ret_16b"])
    eval_df["rate_spread_tailwind"] = eval_df["m1_direction"] * eval_df["us_ca_2y_chg_4b"]
    eval_df["usd_leg_tailwind"] = eval_df["m1_direction"] * eval_df["usd_ex_cad_ret_4b"]
    eval_df["driver_concordance"] = eval_df["m1_direction"] * eval_df["cad_vs_usd_driver"]
    eval_df["anti_chase_dist_ema20"] = -eval_df["m1_direction"] * eval_df["dist_m15_ema20_atr"]
    eval_df["anti_chase_dist_ema50"] = -eval_df["m1_direction"] * eval_df["dist_m15_ema50_atr"]

    # 2. M3 predictions
    p_m3 = clf_m3.predict_proba(eval_df[m3_feats].values)[:, 1]
    eval_df["p_m3"] = p_m3

    # 3. MTF TrendNet predictions
    p_d1 = clf_d1.predict_proba(eval_df[d1_feats].values)[:, 1]
    p_h4 = clf_h4.predict_proba(eval_df[h4_feats].values)[:, 1]
    p_h1 = clf_h1.predict_proba(eval_df[h1_feats].values)[:, 1]

    d1_bull = (p_d1 >= 0.50)
    h4_bull = (p_h4 >= 0.50)
    h1_bull = (p_h1 >= 0.50)

    # 4. M15 Candle Directions & Turns
    c_open = eval_df["open"].values
    c_close = eval_df["close"].values
    prev_open = eval_df["open"].shift(1).values
    prev_close = eval_df["close"].shift(1).values

    # Candle color in direction of trade
    m15_green = (c_close > c_open)
    m15_red = (c_close < c_open)

    # Reversal candle color flip
    m15_flip_green = (c_close > c_open) & (prev_close <= prev_open)
    m15_flip_red = (c_close < c_open) & (prev_close >= prev_open)

    # Base threshold signals
    long_thr = 0.54
    short_thr = 0.46
    m3_thr = 0.48
    oil_tw = eval_df["oil_tailwind"].values

    base_l = (p_m1 >= long_thr) & (p_m3 >= m3_thr) & (oil_tw >= 0.0)
    base_s = (p_m1 <= short_thr) & (p_m3 >= m3_thr) & (oil_tw >= 0.001)

    opens = eval_df["open"].values
    highs = eval_df["high"].values
    lows = eval_df["low"].values
    closes = eval_df["close"].values
    atrs = eval_df["atr_15"].values

    configurations = [
        ("1. Baseline: Raw 90d Decay Model (D1 + H4 TrendNet)",
         base_l & d1_bull & h4_bull,
         base_s & (~d1_bull) & (~h4_bull)),

        ("2. Enhancement 1: Veto Triple-Trend Chasing (Block Bull-Bull-Bull & Bear-Bear-Bear)",
         base_l & d1_bull & h4_bull & (~h1_bull),
         base_s & (~d1_bull) & (~h4_bull) & h1_bull),

        ("3. Enhancement 2: M15 Candle In Direction (Green for BUY / Red for SELL)",
         base_l & d1_bull & h4_bull & m15_green,
         base_s & (~d1_bull) & (~h4_bull) & m15_red),

        ("4. Enhancement 3: M15 Candle Color Flip (Red->Green BUY / Green->Red SELL)",
         base_l & d1_bull & h4_bull & m15_flip_green,
         base_s & (~d1_bull) & (~h4_bull) & m15_flip_red),

        ("5. 🏆 Champion Production: H1 Pullback + M15 Candle In Direction",
         base_l & d1_bull & h4_bull & (~h1_bull) & m15_green,
         base_s & (~d1_bull) & (~h4_bull) & h1_bull & m15_red),

        ("6. Production Strict: H1 Pullback + M15 Candle Color Flip",
         base_l & d1_bull & h4_bull & (~h1_bull) & m15_flip_green,
         base_s & (~d1_bull) & (~h4_bull) & h1_bull & m15_flip_red),
    ]

    records = []
    for label, l_sig, s_sig in configurations:
        sig = np.zeros(len(eval_df), dtype=int)
        sig[l_sig] = 1
        sig[s_sig] = -1

        res = fast_simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=2.0, tp_mult=2.8)
        records.append({
            "Dataset": split_label,
            "Strategy Setup": label,
            "Trades": res["trades"],
            "Win Rate": f"{res['wr']}%",
            "Profit Factor": res["pf"],
            "Net Return": f"{res['net_r']:+.2f}R",
            "Net Pips": f"{res['net_pips']:+.1f}p",
            "Max DD": f"-{res['max_dd']}R"
        })

    return pd.DataFrame(records)

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    test_df = df[df["split_set"] == "TEST_30"].copy()
    train_df = df[df["split_set"] == "TRAIN_70"].copy()

    print("=" * 115)
    print("RUNNING COMPREHENSIVE PRODUCTION VALIDATION BACKTEST ON USD/CAD")
    print("=" * 115)

    oos_res = run_evaluation_suite(test_df, "1.22Y Out-of-Sample Holdout")
    is_res = run_evaluation_suite(train_df, "2.85Y In-Sample Training Set")

    combined = pd.concat([oos_res, is_res], ignore_index=True)
    out_csv = PROJECT_ROOT / "research" / "production_mtf_turn_full_backtest_results.csv"
    combined.to_csv(out_csv, index=False)

    print("\n" + "=" * 115)
    print("1.22-YEAR OUT-OF-SAMPLE HOLDOUT RESULTS (30,439 BARS)")
    print("=" * 115)
    print(oos_res[["Strategy Setup", "Trades", "Win Rate", "Profit Factor", "Net Return", "Net Pips", "Max DD"]].to_string(index=False))

    print("\n" + "=" * 115)
    print("2.85-YEAR IN-SAMPLE TRAINING RESULTS (70,544 BARS)")
    print("=" * 115)
    print(is_res[["Strategy Setup", "Trades", "Win Rate", "Profit Factor", "Net Return", "Net Pips", "Max DD"]].to_string(index=False))

if __name__ == "__main__":
    main()
