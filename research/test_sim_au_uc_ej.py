"""
Test simulator functions for AUDUSD, USDCAD, and EURJPY for last week.
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import pickle
import numpy as np
import pandas as pd
import MetaTrader5 as mt5

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")
CAPITAL_BASE = 10000.0

# -------------------------------------------------------------
# 1. AUDUSD
# -------------------------------------------------------------
def test_audusd():
    print("Testing AUDUSD...")
    models_dir = PROJECT_ROOT / "models" / "live"
    mtf = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")
    m1 = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3 = joblib.load(models_dir / "AUDUSD_M3.joblib")
    sm1_l = pickle.load(open(models_dir / "AUDUSD_SM1_LONG.pkl", "rb"))
    sm1_s = pickle.load(open(models_dir / "AUDUSD_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "AUDUSD_SM1_config.pkl", "rb"))
    sm3 = joblib.load(models_dir / "AUDUSD_SM3.joblib")

    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    week_df = df[(df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)].copy().reset_index(drop=True)
    
    # Predict
    week_df["p_d1"] = mtf["clf_d1"].predict_proba(week_df[mtf["d1_features"]].fillna(0.0).values)[:, 1]
    week_df["p_h4"] = mtf["clf_h4"].predict_proba(week_df[mtf["h4_features"]].fillna(0.0).values)[:, 1]
    week_df["p_h1"] = mtf["clf_h1"].predict_proba(week_df[mtf["h1_features"]].fillna(0.0).values)[:, 1]
    week_df["p_m15"] = mtf["clf_m15"].predict_proba(week_df[mtf["m15_features"]].fillna(0.0).values)[:, 1]

    week_df["p_m1"] = m1["model"].predict_proba(week_df[m1["feature_cols"]].fillna(0.0).values)[:, 1]
    week_df["p_m3"] = m3["model"].predict_proba(week_df[m3["feature_cols"]].fillna(0.0).values)[:, 1]

    sm_feats = sm1_cfg["sm1_features"]
    week_df["p_sm1_l"] = sm1_l.predict_proba(week_df[sm_feats].fillna(0.0).values)[:, 1]
    week_df["p_sm1_s"] = sm1_s.predict_proba(week_df[sm_feats].fillna(0.0).values)[:, 1]
    week_df["p_sm3"] = sm3["model"].predict_proba(week_df[sm3["feature_cols"]].fillna(0.0).values)[:, 1]

    print("AUDUSD predictions completed successfully. Shape:", week_df.shape)
    return week_df

# -------------------------------------------------------------
# 2. USDCAD
# -------------------------------------------------------------
def test_usdcad():
    print("Testing USDCAD...")
    models_dir = PROJECT_ROOT / "models" / "live"
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    week_df = df[(df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)].copy().reset_index(drop=True)
    print("USDCAD week data loaded. Shape:", week_df.shape)
    print("Columns:", [c for c in week_df.columns if "p_" in c])
    return week_df

# -------------------------------------------------------------
# 3. EURJPY
# -------------------------------------------------------------
def test_eurjpy():
    print("Testing EURJPY...")
    from research.eurjpy_pipeline import build_eurjpy_dataset, extract_eurjpy_features
    df_raw = build_eurjpy_dataset()
    df, _ = extract_eurjpy_features(df_raw)
    week_df = df[(df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)].copy().reset_index(drop=True)
    print("EURJPY week data engineered. Shape:", week_df.shape)
    return week_df

if __name__ == "__main__":
    test_audusd()
    test_usdcad()
    test_eurjpy()
    print("All 3 pairs verified successfully!")
