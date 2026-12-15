import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from research.eurjpy_pipeline import (
    build_eurjpy_dataset,
    extract_eurjpy_features,
    simulate_m1_m3,
    IS_SPLIT_DATE
)

PIP_MULT = 100.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def build_full_dataset():
    # 1. Base dataset & causal M1/M3 features
    df = build_eurjpy_dataset()
    df, m1_feat_cols = extract_eurjpy_features(df)
    
    # 2. Add H1, H4, D1 indicators with causal timestamps
    print("Computing Multi-Timeframe (H1, H4, D1) indicators...")
    h1 = df.set_index("time").resample("1h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
    h1_ema12 = h1["close"].ewm(span=12, adjust=False).mean()
    h1_ema26 = h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = (h1_ema12 - h1_ema26) - (h1_ema12 - h1_ema26).ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype("datetime64[us, UTC]")

    h4 = df.set_index("time").resample("4h").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
    h4_ema12 = h4["close"].ewm(span=12, adjust=False).mean()
    h4_ema26 = h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = (h4_ema12 - h4_ema26) - (h4_ema12 - h4_ema26).ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype("datetime64[us, UTC]")

    d1 = df.set_index("time").resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
    d1_ema12 = d1["close"].ewm(span=12, adjust=False).mean()
    d1_ema26 = d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = (d1_ema12 - d1_ema26) - (d1_ema12 - d1_ema26).ewm(span=9, adjust=False).mean()
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype("datetime64[us, UTC]")

    # Backward merges
    h1_cols = ["h1_time_completed", "close", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    df = pd.merge_asof(df.sort_values("time"), h1[h1_cols].rename(columns={"close": "h1_close"}), left_on="time", right_on="h1_time_completed", direction="backward")

    h4_cols = ["h4_time_completed", "close", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    df = pd.merge_asof(df.sort_values("time"), h4[h4_cols].rename(columns={"close": "h4_close"}), left_on="time", right_on="h4_time_completed", direction="backward")

    d1_cols = ["d1_time_completed", "close", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d"]
    df = pd.merge_asof(df.sort_values("time"), d1[d1_cols].rename(columns={"close": "d1_close"}), left_on="time", right_on="d1_time_completed", direction="backward")

    c = df["close"]
    df["dist_h1_ema50_atr"] = (c - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)
    df["dist_h1_ema200_atr"] = (c - df["h1_ema200"]) / (df["h1_atr14"] + 1e-6)
    df["h1_ema_spread_20_50"] = (df["h1_ema20"] - df["h1_ema50"]) / (df["h1_atr14"] + 1e-6)

    df["dist_h4_ema50_atr"] = (c - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)
    df["dist_h4_ema200_atr"] = (c - df["h4_ema200"]) / (df["h4_atr14"] + 1e-6)
    df["h4_ema_spread_20_50"] = (df["h4_ema20"] - df["h4_ema50"]) / (df["h4_atr14"] + 1e-6)

    df["dist_d1_ema50_atr"] = (c - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)
    df["dist_d1_ema200_atr"] = (c - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)
    df["d1_ema_spread_20_50"] = (df["d1_ema20"] - df["d1_ema50"]) / (df["d1_atr14"] + 1e-6)
    df["d1_ema_spread_50_200"] = (df["d1_ema50"] - df["d1_ema200"]) / (df["d1_atr14"] + 1e-6)

    df["eu_ret4"] = df["eurusd_ret_4b"]
    df["uj_ret4"] = df["usdjpy_ret_4b"]
    df["atr_15"] = df["atr_14"]
    df["atr_ratio"] = df["rel_atr_ratio"]
    df["m15_ema20"] = c.ewm(span=20, adjust=False).mean()
    df["close_loc"] = (c - df["low"]) / (df["high"] - df["low"] + 1e-5)

    return df, m1_feat_cols

def run_overlay_experiments():
    df, m1_feat_cols = build_full_dataset()
    
    # Load M1 & M3 boosters
    m1_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m1.booster"))
    m3_booster = lgb.Booster(model_file=str(PROJECT_ROOT / "research" / "eurjpy" / "eurjpy_m3.booster"))

    print("Generating M1 & M3 Model Predictions...")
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
    df_bull = df[[c for c in m3_feat_cols if c != "trade_direction"]].copy()
    df_bull["trade_direction"] = 1.0
    p_m3_bull = m3_booster.predict(df_bull[m3_feat_cols].values)

    df_bear = df[[c for c in m3_feat_cols if c != "trade_direction"]].copy()
    df_bear["trade_direction"] = -1.0
    p_m3_bear = m3_booster.predict(df_bear[m3_feat_cols].values)

    # Load MTF bundle
    bundle_path = PROJECT_ROOT / "research" / "eurjpy" / "EURJPY_MTF_models.joblib"
    bundle = joblib.load(bundle_path)

    print("Generating MTF Trend Model Predictions...")
    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    # Baseline M1/M3 Champion Signals (24/7, M1 60/40, M3 0.50)
    m1_long = (p_m1 >= 0.60) & (p_m3_bull >= 0.50)
    m1_short = (p_m1 <= 0.40) & (p_m3_bear >= 0.50)

    # Sniper Setups:
    d1_ml = df["p_d1"] >= 0.50
    h4_ml = df["p_h4"] >= 0.50
    h1_ml = df["p_h1"] >= 0.50
    ml_turn_long = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    ml_turn_short = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # Canonical Pullback (C1: D1+ H4+ H1-)
    sniper_c1_long = d1_ml & h4_ml & ~h1_ml & ml_turn_long
    sniper_c1_short = ~d1_ml & ~h4_ml & h1_ml & ml_turn_short

    # Macro-Gated Pullback (C1 + M3 Gate >= 0.45)
    sniper_m3_long = sniper_c1_long & (p_m3_bull >= 0.45)
    sniper_m3_short = sniper_c1_short & (p_m3_bear >= 0.45)

    # Momentum Alignment (C3: D1+ H4+ H1+ & M3 Gate >= 0.45)
    sniper_c3_long = d1_ml & h4_ml & h1_ml & ml_turn_long & (p_m3_bull >= 0.45)
    sniper_c3_short = ~d1_ml & ~h4_ml & ~h1_ml & ml_turn_short & (p_m3_bear >= 0.45)

    # Concordant Pullback (C1 + Triangular Concordance == +1)
    concord_long = sniper_c1_long & (df["triangular_concordance"] == 1.0)
    concord_short = sniper_c1_short & (df["triangular_concordance"] == 1.0)

    strategies = {
        "1. Baseline M1/M3 Champion (Standalone)": (m1_long, m1_short),
        "2. Sniper C1 Pullback (Standalone)": (sniper_c1_long, sniper_c1_short),
        "3. Sniper Macro-Gated Pullback (M3>=0.45)": (sniper_m3_long, sniper_m3_short),
        "4. Sniper C3 Trend Momentum (M3>=0.45)": (sniper_c3_long, sniper_c3_short),
        "5. Sniper Concordant Pullback": (concord_long, concord_short),
        "6. OVERLAY: M1/M3 + Sniper Macro-Gated": (m1_long | sniper_m3_long, m1_short | sniper_m3_short),
        "7. OVERLAY: M1/M3 + Sniper C3 Momentum": (m1_long | sniper_c3_long, m1_short | sniper_c3_short),
        "8. OVERLAY: M1/M3 + Concordant Pullback": (m1_long | concord_long, m1_short | concord_short),
    }

    from research.analyze_eurjpy_mtf_sniper import simulate_sniper_trades

    print("\n--- MULTI-ENGINE OVERLAY PERFORMANCE COMPARISON ---")
    results = []
    for name, (l_sig, s_sig) in strategies.items():
        sig = np.zeros(len(df), dtype=int)
        sig[np.asarray(l_sig)] = 1
        sig[np.asarray(s_sig)] = -1

        sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
        sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)

        res_is = simulate_sniper_trades(df, sig_is, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
        res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
        res_full = simulate_sniper_trades(df, sig, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)

        results.append({
            "strategy": name,
            "is_tr": res_is["trades"], "is_wr": res_is["wr"], "is_pf": res_is["pf"], "is_pips": res_is["net_pips"],
            "oos_tr": res_oos["trades"], "oos_wr": res_oos["wr"], "oos_pf": res_oos["pf"], "oos_pips": res_oos["net_pips"],
            "full_tr": res_full["trades"], "full_wr": res_full["wr"], "full_pf": res_full["pf"], "full_pips": res_full["net_pips"]
        })

    print(pd.DataFrame(results).to_string(index=False))

if __name__ == "__main__":
    run_overlay_experiments()
