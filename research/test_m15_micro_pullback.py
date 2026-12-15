import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from research.eurjpy_sniper_overlay import build_full_dataset, IS_SPLIT_DATE
from research.analyze_eurjpy_mtf_sniper import simulate_sniper_trades

def test_m15_micro_pullback():
    print("=" * 80)
    print("EUR/JPY TRUE M15 SNIPER PULLBACK (H4+ H1+ Trend, M15 Dip & Trigger)")
    print("=" * 80)

    df, m1_feat_cols = build_full_dataset()
    
    # Load models
    m1_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m1.booster"))
    m3_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m3.booster"))
    bundle = joblib.load(PROJECT_ROOT / "research" / "eurjpy" / "EURJPY_MTF_models.joblib")

    p_m1 = m1_booster.predict(df[m1_feat_cols].values)
    df["p_m1"] = p_m1
    df["conviction_strength"] = abs(p_m1 - 0.50)

    m3_feat_cols = [
        "p_m1", "conviction_strength", "trade_direction",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
        "prior_run_3_atr", "prior_run_6_atr", "rsi_14", "vol_ratio",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
        "eurusd_ret_4b", "usdjpy_ret_4b", "leg_driver", "jpy_broad_ret_4b",
        "triangular_concordance", "triangular_mispricing",
        "gotobi_day", "mins_to_tokyo_fix", "is_tokyo_fix_window", "usdjpy_dist_160",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d",
        "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread", "eurusd_rv_pctile"
    ]
    df_bull = df[[c for c in m3_feat_cols if c != "trade_direction"]].copy(); df_bull["trade_direction"] = 1.0
    p_m3_bull = m3_booster.predict(df_bull[m3_feat_cols].values)
    df_bear = df[[c for c in m3_feat_cols if c != "trade_direction"]].copy(); df_bear["trade_direction"] = -1.0
    p_m3_bear = m3_booster.predict(df_bear[m3_feat_cols].values)

    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    # HTF Trend: H4 & H1 aligned
    h4_bull = df["p_h4"] >= 0.50
    h1_bull = df["p_h1"] >= 0.50
    htf_bull = h4_bull & h1_bull
    htf_bear = (~h4_bull) & (~h1_bull)

    # Structural HTF Trend: Close > H4 EMA50 and H1 EMA50
    st_htf_bull = (df["close"] > df["h4_ema50"]) & (df["close"] > df["h1_ema50"])
    st_htf_bear = (df["close"] < df["h4_ema50"]) & (df["close"] < df["h1_ema50"])

    # M15 Pullback Conditions:
    # 1. 2 consecutive red bars (Bu-Bu-Br-Br)
    m15_red_2b = (df["close"].shift(1) < df["open"].shift(1)) & (df["close"].shift(2) < df["open"].shift(2))
    m15_green_2b = (df["close"].shift(1) > df["open"].shift(1)) & (df["close"].shift(2) > df["open"].shift(2))

    # 2. M15 Turn Trigger:
    # Current bar turns green and crosses above M15 EMA20
    m15_turn_bull = (df["close"] > df["open"]) & (df["close"] > df["m15_ema20"]) & (df["close"].shift(1) <= df["m15_ema20"].shift(1))
    m15_turn_bear = (df["close"] < df["open"]) & (df["close"] < df["m15_ema20"]) & (df["close"].shift(1) >= df["m15_ema20"].shift(1))

    # 3. ML M15 Flip:
    ml_flip_bull = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    ml_flip_bear = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # Setups:
    # Setup A: ML HTF Trend + 2 Red Bars Dip + M15 EMA Cross
    setup_a_long = htf_bull & m15_red_2b & m15_turn_bull
    setup_a_short = htf_bear & m15_green_2b & m15_turn_bear

    # Setup B: Structural HTF Trend + 2 Red Bars Dip + M15 EMA Cross
    setup_b_long = st_htf_bull & m15_red_2b & m15_turn_bull
    setup_b_short = st_htf_bear & m15_green_2b & m15_turn_bear

    # Setup C: ML HTF Trend + ML Flip + M3 Gate >= 0.45
    setup_c_long = htf_bull & ml_flip_bull & (p_m3_bull >= 0.45)
    setup_c_short = htf_bear & ml_flip_bear & (p_m3_bear >= 0.45)

    # Setup D: Setup A + M3 Gate >= 0.45
    setup_d_long = setup_a_long & (p_m3_bull >= 0.45)
    setup_d_short = setup_a_short & (p_m3_bear >= 0.45)

    # Setup E: Setup B + M3 Gate >= 0.45
    setup_e_long = setup_b_long & (p_m3_bull >= 0.45)
    setup_e_short = setup_b_short & (p_m3_bear >= 0.45)

    # Baseline M1/M3 Champion
    m1m3_long = (p_m1 >= 0.60) & (p_m3_bull >= 0.50)
    m1m3_short = (p_m1 <= 0.40) & (p_m3_bear >= 0.50)

    experiments = {
        "A. ML HTF (H4+H1) + M15 2b Dip + Turn": (setup_a_long, setup_a_short),
        "B. Structural HTF + M15 2b Dip + Turn": (setup_b_long, setup_b_short),
        "C. ML HTF + ML Flip + M3 Gate (>=0.45)": (setup_c_long, setup_c_short),
        "D. Setup A + M3 Gate (>=0.45)": (setup_d_long, setup_d_short),
        "E. Setup B + M3 Gate (>=0.45)": (setup_e_long, setup_e_short),
        "Baseline: M1/M3 Champion Standalone": (m1m3_long, m1m3_short),
        "OVERLAY: M1/M3 + Setup D (M15 Sniper Dip)": (m1m3_long | setup_d_long, m1m3_short | setup_d_short),
        "OVERLAY: M1/M3 + Setup E (Structural Dip)": (m1m3_long | setup_e_long, m1m3_short | setup_e_short),
    }

    results = []
    for name, (l_sig, s_sig) in experiments.items():
        sig = np.zeros(len(df), dtype=int)
        sig[np.asarray(l_sig)] = 1
        sig[np.asarray(s_sig)] = -1

        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)

        res_is = simulate_sniper_trades(df, sig_is, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
        res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
        res_full = simulate_sniper_trades(df, sig, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

        results.append({
            "setup": name,
            "is_tr": res_is["trades"], "is_wr": res_is["wr"], "is_pf": res_is["pf"], "is_pips": res_is["net_pips"],
            "oos_tr": res_oos["trades"], "oos_wr": res_oos["wr"], "oos_pf": res_oos["pf"], "oos_pips": res_oos["net_pips"],
            "full_tr": res_full["trades"], "full_wr": res_full["wr"], "full_pf": res_full["pf"], "full_pips": res_full["net_pips"]
        })

    print(pd.DataFrame(results).to_string(index=False))

if __name__ == "__main__":
    test_m15_micro_pullback()
