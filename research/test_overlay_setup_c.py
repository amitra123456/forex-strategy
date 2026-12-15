import sys
import pandas as pd
import numpy as np
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.test_m15_micro_pullback import build_full_dataset, IS_SPLIT_DATE
from research.analyze_eurjpy_mtf_sniper import simulate_sniper_trades
import joblib, lightgbm as lgb

df, m1_feat_cols = build_full_dataset()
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

h4_bull = df["p_h4"] >= 0.50
h1_bull = df["p_h1"] >= 0.50
htf_bull = h4_bull & h1_bull
htf_bear = (~h4_bull) & (~h1_bull)

ml_flip_bull = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
ml_flip_bear = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

# Setup C: ML HTF + ML Flip + M3 Gate
setup_c_long = htf_bull & ml_flip_bull & (p_m3_bull >= 0.45)
setup_c_short = htf_bear & ml_flip_bear & (p_m3_bear >= 0.45)

# Setup C with strict M3 Gate >= 0.50
setup_c50_long = htf_bull & ml_flip_bull & (p_m3_bull >= 0.50)
setup_c50_short = htf_bear & ml_flip_bear & (p_m3_bear >= 0.50)

# Baseline M1/M3
m1m3_long = (p_m1 >= 0.60) & (p_m3_bull >= 0.50)
m1m3_short = (p_m1 <= 0.40) & (p_m3_bear >= 0.50)

experiments = [
    ("Setup C Standalone (M3>=0.45)", setup_c_long, setup_c_short),
    ("Setup C Standalone (M3>=0.50)", setup_c50_long, setup_c50_short),
    ("Baseline M1/M3 Standalone", m1m3_long, m1m3_short),
    ("OVERLAY: M1/M3 + Setup C (M3>=0.45)", m1m3_long | setup_c_long, m1m3_short | setup_c_short),
    ("OVERLAY: M1/M3 + Setup C (M3>=0.50)", m1m3_long | setup_c50_long, m1m3_short | setup_c50_short),
]

for name, l_sig, s_sig in experiments:
    sig = np.zeros(len(df), dtype=int)
    sig[np.asarray(l_sig)] = 1; sig[np.asarray(s_sig)] = -1
    sig_is = np.where((df["time"] < IS_SPLIT_DATE).values, sig, 0)
    sig_oos = np.where((df["time"] >= IS_SPLIT_DATE).values, sig, 0)
    res_is = simulate_sniper_trades(df, sig_is, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
    res_oos = simulate_sniper_trades(df, sig_oos, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
    res_full = simulate_sniper_trades(df, sig, sl_atr_mult=1.8, tp_atr_mult=2.5, max_hold_bars=16)
    print(f"{name:38s}: IS PF={res_is['pf']:.2f} (+{res_is['net_pips']:.0f}p) | OOS PF={res_oos['pf']:.2f} (WR={res_oos['wr']}%, +{res_oos['net_pips']:.0f}p, {res_oos['trades']}tr) | Full PF={res_full['pf']:.2f} (+{res_full['net_pips']:.0f}p, {res_full['trades']}tr)")
