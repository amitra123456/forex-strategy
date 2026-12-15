"""
USD/CAD 90-Day Decay Window-Only Model: Comprehensive MTF Pullback & M15 Turn Matrix
====================================================================================
Evaluates the New Window-Only 90d Decay Model under:
1. Raw Baseline (84 trades, 57.1% WR, 1.75 PF, +26.50 R)
2. M15 Candle Turn (Color reversal: Red -> Green for BUY, Green -> Red for SELL)
3. M15 Candle in Trade Direction (Candle is Green for BUY, Red for SELL)
4. M15 EMA 20 Turn Trigger (Price crossing EMA 20)
5. Multi-Timeframe Pullback Archetypes:
   - Classic Pullback: Bull-Bull-Bear -> Bull Turn / Bear-Bear-Bull -> Bear Turn
   - Deep Value Pullback: Bull-Bear-Bear -> Bull Turn / Bear-Bull-Bull -> Bear Turn
   - Master Combined Pullbacks (Classic + Deep Value)
   - Eliminating Triple Trend Chasing (Vetoing Bull-Bull-Bull and Bear-Bear-Bear)
"""

import joblib
import pandas as pd
import numpy as np
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from research.evaluate_m1_m3_with_mtf_overlay import fast_simulate_trades

df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet")
window_filter = df["hour"].isin([12, 13, 15, 16, 17]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])
test_df = df[(df["split_set"] == "TEST_30") & window_filter].copy().reset_index(drop=True)

m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M1.joblib")
m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M3.joblib")
clf_m1 = m1_bundle["model"]
clf_m3 = m3_bundle["model"]

p_test_m1 = clf_m1.predict_proba(test_df[m1_bundle["feature_cols"]].values)[:, 1]
te_m3 = test_df.copy()
te_m3["p_m1"] = p_test_m1
te_m3["m1_conviction"] = np.abs(te_m3["p_m1"] - 0.50)
te_m3["m1_direction"] = np.where(te_m3["p_m1"] >= 0.50, 1, -1)
te_m3["oil_tailwind"] = te_m3["m1_direction"] * (-te_m3["wti_ret_16b"])
te_m3["gold_tailwind"] = te_m3["m1_direction"] * (-te_m3["gold_ret_16b"])
te_m3["rate_spread_tailwind"] = te_m3["m1_direction"] * te_m3["us_ca_2y_chg_4b"]
te_m3["usd_leg_tailwind"] = te_m3["m1_direction"] * te_m3["usd_ex_cad_ret_4b"]
te_m3["driver_concordance"] = te_m3["m1_direction"] * te_m3["cad_vs_usd_driver"]
te_m3["anti_chase_dist_ema20"] = -te_m3["m1_direction"] * te_m3["dist_m15_ema20_atr"]
te_m3["anti_chase_dist_ema50"] = -te_m3["m1_direction"] * te_m3["dist_m15_ema50_atr"]

p_test_m3 = clf_m3.predict_proba(te_m3[m3_bundle["feature_cols"]].values)[:, 1]
oil_tw = te_m3["oil_tailwind"].values

opens = test_df["open"].values
highs = test_df["high"].values
lows = test_df["low"].values
closes = test_df["close"].values
atrs = test_df["atr_15"].values

# M15 Candle & Turn Triggers
prev_c = test_df["close"].shift(1).values
cur_c = test_df["close"].values
prev_o = test_df["open"].shift(1).values
cur_o = test_df["open"].values
prev_ema20 = test_df["m15_ema20"].shift(1).values
cur_ema20 = test_df["m15_ema20"].values

# 1. Reversal Candle Turn (Prior candle opposite, current candle turns in trade direction)
candle_turn_l = (cur_c > cur_o) & (prev_c <= prev_o)
candle_turn_s = (cur_c < cur_o) & (prev_c >= prev_o)

# 2. Candle In Trade Direction
candle_green = (cur_c > cur_o)
candle_red = (cur_c < cur_o)

# 3. EMA 20 Turn
ema20_turn_l = (prev_c <= prev_ema20) & (cur_c > cur_ema20)
ema20_turn_s = (prev_c >= prev_ema20) & (cur_c < cur_ema20)

d1_bull = (test_df["p_d1"] >= 0.50).values
h4_bull = (test_df["p_h4"] >= 0.50).values
h1_bull = (test_df["p_h1"] >= 0.50).values

# Base 90d model threshold criteria
base_long = (p_test_m1 >= 0.54) & (p_test_m3 >= 0.48) & (oil_tw >= 0.0)
base_short = (p_test_m1 <= 0.46) & (p_test_m3 >= 0.48) & (oil_tw >= 0.001)

tests = [
    ("1. Raw 90d Baseline (D1 + H4 TrendNet Alignment)",
     base_long & d1_bull & h4_bull,
     base_short & (~d1_bull) & (~h4_bull)),

    ("2. 90d Model + M15 Candle Turn (Red->Green BUY, Green->Red SELL)",
     base_long & d1_bull & h4_bull & candle_turn_l,
     base_short & (~d1_bull) & (~h4_bull) & candle_turn_s),

    ("3. 90d Model + M15 Candle in Direction (Green BUY, Red SELL)",
     base_long & d1_bull & h4_bull & candle_green,
     base_short & (~d1_bull) & (~h4_bull) & candle_red),

    ("4. 90d Model + M15 EMA20 Turn Trigger (Price crosses EMA20)",
     base_long & d1_bull & h4_bull & ema20_turn_l,
     base_short & (~d1_bull) & (~h4_bull) & ema20_turn_s),

    ("5. 90d Model + Classic H1 Pullback (Bull-Bull-Bear BUY / Bear-Bear-Bull SELL)",
     base_long & d1_bull & h4_bull & (~h1_bull),
     base_short & (~d1_bull) & (~h4_bull) & h1_bull),

    ("6. 90d Model + Classic Pullback + M15 Candle Turn (Color Flip)",
     base_long & d1_bull & h4_bull & (~h1_bull) & candle_turn_l,
     base_short & (~d1_bull) & (~h4_bull) & h1_bull & candle_turn_s),

    ("7. 90d Model + Classic Pullback + M15 Candle In Direction",
     base_long & d1_bull & h4_bull & (~h1_bull) & candle_green,
     base_short & (~d1_bull) & (~h4_bull) & h1_bull & candle_red),

    ("8. 90d Model + Classic Pullback + M15 EMA20 Turn",
     base_long & d1_bull & h4_bull & (~h1_bull) & ema20_turn_l,
     base_short & (~d1_bull) & (~h4_bull) & h1_bull & ema20_turn_s),

    ("9. 90d Model + Veto Triple Trend Chasing (Block Bull-Bull-Bull & Bear-Bear-Bear)",
     base_long & d1_bull & h4_bull & (~h1_bull),
     base_short & (~d1_bull) & (~h4_bull) & h1_bull),

    ("10. 90d Model + Master Combined Pullbacks (Classic + Deep Value)",
     base_long & d1_bull & ((h4_bull & ~h1_bull) | (~h4_bull & ~h1_bull)),
     base_short & (~d1_bull) & ((~h4_bull & h1_bull) | (h4_bull & h1_bull))),

    ("11. 90d Model + Master Pullbacks + M15 Candle In Direction",
     base_long & d1_bull & ((h4_bull & ~h1_bull) | (~h4_bull & ~h1_bull)) & candle_green,
     base_short & (~d1_bull) & ((~h4_bull & h1_bull) | (h4_bull & h1_bull)) & candle_red),

    ("12. 90d Model + Master Pullbacks + M15 Candle Turn (Color Flip)",
     base_long & d1_bull & ((h4_bull & ~h1_bull) | (~h4_bull & ~h1_bull)) & candle_turn_l,
     base_short & (~d1_bull) & ((~h4_bull & h1_bull) | (h4_bull & h1_bull)) & candle_turn_s),
]

records = []
for label, l_sig, s_sig in tests:
    sig = np.zeros(len(test_df), dtype=int)
    sig[l_sig] = 1
    sig[s_sig] = -1
    res = fast_simulate_trades(opens, highs, lows, closes, atrs, sig, sl_mult=2.0, tp_mult=2.8)
    records.append({
        "Setup": label,
        "Trades": res["trades"],
        "Win Rate": f"{res['wr']}%",
        "PF": res["pf"],
        "Net Return": f"{res['net_r']:+.2f}R",
        "Net Pips": f"{res['net_pips']:+.1f}p",
        "Max DD": f"-{res['max_dd']}R"
    })

res_df = pd.DataFrame(records)
print("=" * 115)
print("USD/CAD 90-DAY DECAY MODEL: MTF PULLBACK & M15 TURN EVALUATION MATRIX")
print("=" * 115)
print(res_df.to_string(index=False))
res_df.to_csv(PROJECT_ROOT / "research" / "90d_mtf_turn_matrix_results.csv", index=False)
