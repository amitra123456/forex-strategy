import sys
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.eurjpy_pipeline import (
    build_eurjpy_dataset,
    extract_eurjpy_features,
    simulate_m1_m3,
    IS_SPLIT_DATE
)
import lightgbm as lgb

def verify_zero_leakage():
    df = build_eurjpy_dataset()
    df, feat_cols = extract_eurjpy_features(df)

    # 1. Enforce strict purge buffer: Cut off In-Sample 7 days before OOS starts (May 24, 2025)
    # This guarantees that under NO circumstances can ANY forward bar or target ever touch June 1, 2025.
    PURGE_CUTOFF = IS_SPLIT_DATE - pd.Timedelta(days=7)
    print(f"Testing with 7-Day Purge Buffer between In-Sample and Out-of-Sample:")
    print(f"  In-Sample Training End: {PURGE_CUTOFF}")
    print(f"  Out-of-Sample Start:    {IS_SPLIT_DATE}")

    # Train M1 strictly on purged In-Sample
    is_mask_m1 = (df["time"] <= PURGE_CUTOFF) & (df["m1_target"].notna())
    df_is_m1 = df[is_mask_m1].copy().reset_index(drop=True)
    max_t = df_is_m1["time"].max()
    days_diff = (max_t - df_is_m1["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0)
    train_data = lgb.Dataset(df_is_m1[feat_cols].values, label=df_is_m1["m1_target"].values, weight=weights)
    
    params = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "n_estimators": 140, "learning_rate": 0.035, "num_leaves": 31, "max_depth": 5,
        "feature_fraction": 0.80, "bagging_fraction": 0.80, "bagging_freq": 5,
        "verbose": -1, "random_state": 42, "n_jobs": -1
    }
    m1_strict = lgb.train(params, train_data)
    p_m1_strict = m1_strict.predict(df[feat_cols].values)

    # Train M3 strictly on purged In-Sample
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
    df["p_m1"] = p_m1_strict
    df["conviction_strength"] = abs(p_m1_strict - 0.50)
    c, h, l, atr = df["close"], df["high"], df["low"], df["atr_14"]
    train_rows = []
    
    for idx in range(len(df) - 20):
        # Stop training 24 hours before PURGE_CUTOFF to ensure 16-bar forward target stays in IS
        if df["time"].iloc[idx] > (PURGE_CUTOFF - pd.Timedelta(days=1)):
            continue
        p = p_m1_strict[idx]
        cur_c = c.iloc[idx]
        cur_atr = atr.iloc[idx]
        if p >= 0.52:
            sl_p = cur_c - 1.8 * cur_atr
            tp_p = cur_c + 2.5 * cur_atr
            hit = 0
            for b in range(1, 17):
                if l.iloc[idx+b] <= sl_p: hit = 0; break
                elif h.iloc[idx+b] >= tp_p: hit = 1; break
            row = {col: df[col].iloc[idx] for col in m3_feat_cols}
            row["trade_direction"] = 1.0; row["m3_target"] = hit; row["time"] = df["time"].iloc[idx]
            train_rows.append(row)
        if p <= 0.48:
            sl_p = cur_c + 1.8 * cur_atr
            tp_p = cur_c - 2.5 * cur_atr
            hit = 0
            for b in range(1, 17):
                if h.iloc[idx+b] >= sl_p: hit = 0; break
                elif l.iloc[idx+b] <= tp_p: hit = 1; break
            row = {col: df[col].iloc[idx] for col in m3_feat_cols}
            row["trade_direction"] = -1.0; row["m3_target"] = hit; row["time"] = df["time"].iloc[idx]
            train_rows.append(row)

    m3_df = pd.DataFrame(train_rows)
    max_t = m3_df["time"].max()
    days_diff = (max_t - m3_df["time"]).dt.total_seconds() / 86400.0
    weights_m3 = np.exp(-np.log(2) * days_diff / 540.0)
    train_data_m3 = lgb.Dataset(m3_df[m3_feat_cols + ["trade_direction"]].values, label=m3_df["m3_target"].values, weight=weights_m3)
    
    m3_params = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "n_estimators": 100, "learning_rate": 0.04, "num_leaves": 23, "max_depth": 4,
        "feature_fraction": 0.80, "bagging_fraction": 0.80, "bagging_freq": 5,
        "verbose": -1, "random_state": 42, "n_jobs": -1
    }
    m3_strict = lgb.train(m3_params, train_data_m3)

    df_bull = df[m3_feat_cols].copy(); df_bull["trade_direction"] = 1.0
    p_m3_bull_strict = m3_strict.predict(df_bull[m3_feat_cols + ["trade_direction"]].values)
    df_bear = df[m3_feat_cols].copy(); df_bear["trade_direction"] = -1.0
    p_m3_bear_strict = m3_strict.predict(df_bear[m3_feat_cols + ["trade_direction"]].values)

    cfg = {
        "M1_BULL_THR": 0.60, "M1_BEAR_THR": 0.40, "M3_THR": 0.50,
        "SL_ATR_MULT": 1.8, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 16,
        "SPREAD_PIPS": 1.2
    }
    veto_hours = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

    oos_res = simulate_m1_m3(
        df, p_m1_strict, p_m3_bull_strict, p_m3_bear_strict, cfg,
        start_date=IS_SPLIT_DATE, hour_veto_list=veto_hours
    )
    
    print("\n--- RESULTS WITH AIRTIGHT 7-DAY PURGE BUFFER ---")
    print(f"OOS Trades:        {oos_res['total_trades']}")
    print(f"OOS Win Rate:      {oos_res['win_rate']}%")
    print(f"OOS Net Pips:      {oos_res['net_pips']:+.1f} p")
    print(f"OOS Profit Factor: {oos_res['profit_factor']:.3f}")

if __name__ == "__main__":
    verify_zero_leakage()
