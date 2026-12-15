"""
Export Clean Retrained GBP/JPY Model Artifacts
==============================================
Saves the validated, leak-free LightGBM models to models/live/
so production trading has access to verified models.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from research.retrain_gbpjpy_clean_oos import load_and_preprocess_data

MODELS_DIR = root_dir / "models" / "live"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def export_clean_models():
    print("=" * 80)
    print("EXPORTING CLEAN RETRAINED GBP/JPY PRODUCTION MODELS")
    print("=" * 80)

    df = load_and_preprocess_data()
    
    # Train strictly on clean data
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    
    lgb_params = {
        "objective": "binary", "metric": "auc", "boosting_type": "gbdt",
        "n_estimators": 150, "learning_rate": 0.03, "num_leaves": 24,
        "max_depth": 5, "min_child_samples": 50, "subsample": 0.8,
        "colsample_bytree": 0.8, "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    # 1. MTF TrendNet
    df["target_d1"] = (df["close"].shift(-480) > df["close"]).astype(int)
    df["target_h4"] = (df["close"].shift(-96) > df["close"]).astype(int)
    df["target_h1"] = (df["close"].shift(-16) > df["close"]).astype(int)
    df["target_m15"] = (df["close"].shift(-4) > df["close"]).astype(int)

    d1_feats = ["dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_50_200", "d1_rsi14", "d1_macd_hist", "d1_ret_5b", "gilt10y", "uk_2y", "sonia_12m", "vix"]
    h4_feats = ["dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_rsi14", "h4_macd_hist", "h4_ret_6b", "synth_diff", "triangular_flow", "vix"]
    h1_feats = ["dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_rsi14", "h1_macd_hist", "h1_ret_4b", "synth_diff", "gu_ret4", "uj_ret4"]
    m15_feats = ["candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio", "sweep_high_reject", "sweep_low_reject", "synth_diff"]

    d1_feats = [f for f in d1_feats if f in df.columns]
    h4_feats = [f for f in h4_feats if f in df.columns]
    h1_feats = [f for f in h1_feats if f in df.columns]
    m15_feats = [f for f in m15_feats if f in df.columns]

    mtf_models = {}
    for tf_tag, feats, target_col in [
        ("d1", d1_feats, "target_d1"),
        ("h4", h4_feats, "target_h4"),
        ("h1", h1_feats, "target_h1"),
        ("m15", m15_feats, "target_m15")
    ]:
        train_idx = train_mask & df[target_col].notnull()
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(df.loc[train_idx, feats].values, df.loc[train_idx, target_col].values)
        mtf_models[f"clf_{tf_tag}"] = clf
        mtf_models[f"{tf_tag}_features"] = feats

    joblib.dump(mtf_models, MODELS_DIR / "GBPJPY_MTF_models.joblib")
    print("✅ Exported clean GBPJPY_MTF_models.joblib")

    # 2. M1 Core Momentum
    m1_feature_cols = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "synth_diff", "gu_ret4", "uj_ret4", "triangular_flow",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr"
    ]
    m1_feature_cols = [c for c in m1_feature_cols if c in df.columns]
    fwd_ret_16 = (df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m1_target"] = np.where(fwd_ret_16 >= 0.35, 1, np.where(fwd_ret_16 <= -0.35, 0, np.nan))
    m1_tr_idx = train_mask & df["m1_target"].notnull()
    clf_m1 = lgb.LGBMClassifier(**lgb_params)
    clf_m1.fit(df.loc[m1_tr_idx, m1_feature_cols].values, df.loc[m1_tr_idx, "m1_target"].values)
    joblib.dump({"model": clf_m1, "feature_cols": m1_feature_cols}, MODELS_DIR / "GBPJPY_M1.joblib")
    print("✅ Exported clean GBPJPY_M1.joblib")

    # 3. M3 Macro Gate
    m3_feature_cols = [
        "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y",
        "atr_ratio", "synth_diff", "triangular_flow", "gu_ret4", "uj_ret4",
        "d1_ema_spread_50_200", "dist_d1_ema200_atr"
    ]
    m3_feature_cols = [c for c in m3_feature_cols if c in df.columns]
    abs_fwd_16 = np.abs(df["close"].shift(-16) - df["close"]) / (df["atr_15"] + 1e-6)
    df["m3_target"] = (abs_fwd_16 >= 1.2).astype(int)
    m3_tr_idx = train_mask & df["m3_target"].notnull()
    clf_m3 = lgb.LGBMClassifier(**lgb_params)
    clf_m3.fit(df.loc[m3_tr_idx, m3_feature_cols].values, df.loc[m3_tr_idx, "m3_target"].values)
    joblib.dump({"model": clf_m3, "feature_cols": m3_feature_cols}, MODELS_DIR / "GBPJPY_M3.joblib")
    print("✅ Exported clean GBPJPY_M3.joblib")

    # 4. SM1 Swing Alpha
    sm1_feats = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "sweep_high_reject", "sweep_low_reject", "asian_compressed",
        "asian_range_pips", "synth_diff", "triangular_flow", "dist_h1_ema50_atr"
    ]
    sm1_feats = [c for c in sm1_feats if c in df.columns]
    fwd_32 = (df["close"].shift(-32) - df["close"]) / (df["atr_15"] + 1e-6)
    y_sm1_l = (fwd_32 >= 1.5).astype(int)
    y_sm1_s = (fwd_32 <= -1.5).astype(int)
    sm1_tr_l = train_mask & fwd_32.notnull()

    clf_sm1_l = lgb.LGBMClassifier(**lgb_params)
    clf_sm1_l.fit(df.loc[sm1_tr_l, sm1_feats].values, y_sm1_l[sm1_tr_l].values)

    clf_sm1_s = lgb.LGBMClassifier(**lgb_params)
    clf_sm1_s.fit(df.loc[sm1_tr_l, sm1_feats].values, y_sm1_s[sm1_tr_l].values)

    with open(MODELS_DIR / "GBPJPY_SM1_LONG.pkl", "wb") as f:
        pickle.dump(clf_sm1_l, f)
    with open(MODELS_DIR / "GBPJPY_SM1_SHORT.pkl", "wb") as f:
        pickle.dump(clf_sm1_s, f)
    with open(MODELS_DIR / "GBPJPY_SM1_config.pkl", "wb") as f:
        pickle.dump({"sm1_features": sm1_feats}, f)
    print("✅ Exported clean GBPJPY_SM1 models & config")

    print("\nAll clean model artifacts successfully saved to models/live/!")

if __name__ == "__main__":
    export_clean_models()
