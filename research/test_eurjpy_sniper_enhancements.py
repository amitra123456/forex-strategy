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
from research.analyze_eurjpy_mtf_sniper import simulate_sniper_trades
from research.eurjpy_pipeline import extract_eurjpy_features, train_m1_model, train_m3_gate_model

def test_sniper_enhancements():
    print("=" * 80)
    print("EUR/JPY SNIPER ENHANCEMENTS: MACRO GATING & CONCORDANCE AUDIT")
    print("=" * 80)
    
    df = build_eurjpy_mtf_features()
    
    # Ensure column naming matches pipeline
    if "eurusd_close" not in df.columns and "eu_close" in df.columns:
        df["eurusd_close"] = df["eu_close"]
    if "usdjpy_close" not in df.columns and "uj_close" in df.columns:
        df["usdjpy_close"] = df["uj_close"]
    if "gbpjpy_close" not in df.columns:
        data_dir = PROJECT_ROOT / "data" / "historical"
        df_gj = pd.read_parquet(data_dir / "GBPJPY_M15.parquet")[["time", "close"]].rename(columns={"close": "gbpjpy_close"})
        df_gj["time"] = pd.to_datetime(df_gj["time"], utc=True).astype("datetime64[us, UTC]")
        df = pd.merge_asof(df, df_gj.sort_values("time"), on="time", direction="backward")

    # Load MTF bundle
    bundle_path = PROJECT_ROOT / "research" / "eurjpy" / "EURJPY_MTF_models.joblib"
    bundle = joblib.load(bundle_path)

    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    # Load M1 and M3 models
    m1_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m1.booster"))
    m3_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m3.booster"))
    
    # We also need M1 and M3 predictions
    df_feat, m1_feat_cols = extract_eurjpy_features(df)
    p_m1 = m1_booster.predict(df_feat[m1_feat_cols].values)
    df["p_m1"] = p_m1
    df["conviction_strength"] = abs(p_m1 - 0.50)

    m3_feat_cols = [
        "p_m1", "conviction_strength", "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
        "atr_pct", "rel_atr_ratio", "prior_run_3_atr", "prior_run_6_atr",
        "triangular_concordance", "triangular_mispricing", "leg_driver", "jpy_broad_ret_4b",
        "usdjpy_ret_4b", "eurusd_ret_4b", "gotobi_day", "mins_to_tokyo_fix", "is_tokyo_fix_window",
        "mins_to_ecb_fix", "mins_to_london_fix", "usdjpy_dist_160", "jpy_spike_flag",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d", "dxy_ret_1d",
        "us10y_diff_1d", "vix_diff_1d", "policy_path_gap",
        "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread", "eurusd_rv_pctile"
    ]
    df_bull = df_feat[m3_feat_cols].copy(); df_bull["trade_direction"] = 1.0
    p_m3_bull = m3_booster.predict(df_bull[m3_feat_cols + ["trade_direction"]].values)
    df_bear = df_feat[m3_feat_cols].copy(); df_bear["trade_direction"] = -1.0
    p_m3_bear = m3_booster.predict(df_bear[m3_feat_cols + ["trade_direction"]].values)
    df["p_m3_bull"] = p_m3_bull
    df["p_m3_bear"] = p_m3_bear

    # MTF states
    d1_ml = df["p_d1"] >= 0.50
    h4_ml = df["p_h4"] >= 0.50
    h1_ml = df["p_h1"] >= 0.50
    ml_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    ml_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # Base Sniper: C1 (D1+ H4+ H1- / D1- H4- H1+)
    c1_long = d1_ml & h4_ml & ~h1_ml & ml_turn_long
    c1_short = ~d1_ml & ~h4_ml & h1_ml & ml_turn_short

    # Base Sniper: C3 (D1+ H4+ H1+ / D1- H4- H1+)
    c3_long = d1_ml & h4_ml & h1_ml & ml_turn_long
    c3_short = ~d1_ml & ~h4_ml & ~h1_ml & ml_turn_short

    experiments = {
        "1. Raw C1 Pullback": (c1_long, c1_short),
        "2. C1 Pullback + Concordance (+1)": (c1_long & (df["triangular_concordance"] == 1), c1_short & (df["triangular_concordance"] == 1)),
        "3. C1 Pullback + M3 Gate (>=0.45)": (c1_long & (df["p_m3_bull"] >= 0.45), c1_short & (df["p_m3_bear"] >= 0.45)),
        "4. C1 Pullback + M3 Gate (>=0.50)": (c1_long & (df["p_m3_bull"] >= 0.50), c1_short & (df["p_m3_bear"] >= 0.50)),
        "5. C3 Momentum + M3 Gate (>=0.50)": (c3_long & (df["p_m3_bull"] >= 0.50), c3_short & (df["p_m3_bear"] >= 0.50)),
        "6. C3 Momentum + M1 Edge (>=0.55/<=0.45)": (c3_long & (df["p_m1"] >= 0.55), c3_short & (df["p_m1"] <= 0.45)),
    }

    print("\n--- RESULTS OF SNIPER ENHANCEMENTS ---")
    results = []
    for name, (l_sig, s_sig) in experiments.items():
        sig = np.zeros(len(df), dtype=int)
        sig[l_sig.values] = 1
        sig[s_sig.values] = -1

        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)

        res_is = simulate_sniper_trades(df, sig_is, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
        res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
        res_full = simulate_sniper_trades(df, sig, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

        results.append({
            "experiment": name,
            "is_tr": res_is["trades"], "is_wr": res_is["wr"], "is_pf": res_is["pf"], "is_pips": res_is["net_pips"],
            "oos_tr": res_oos["trades"], "oos_wr": res_oos["wr"], "oos_pf": res_oos["pf"], "oos_pips": res_oos["net_pips"],
            "full_pf": res_full["pf"], "full_pips": res_full["net_pips"]
        })

    print(pd.DataFrame(results).to_string(index=False))

if __name__ == "__main__":
    test_sniper_enhancements()
