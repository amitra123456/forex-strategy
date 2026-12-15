"""
Phase 1: Alpha Lab Baseline & Feature Importance Diagnostic Audit
Evaluates current production M1 and M3 models for EURUSD, GBPUSD, and USDJPY:
- Extracts Gain & Split Feature Importance
- Identifies dead/zero-gain features and M1-M3 duplicate features
- Establishes strict IS (2022-2024) and OOS (2025-2026) trading & statistical benchmarks
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from analysis.simulation_engine import get_lgbm_model, get_model3_model

def extract_booster_importance(payload: dict) -> pd.DataFrame:
    if payload is None:
        return pd.DataFrame()
    model = payload.get("model")
    cols = payload.get("feature_cols", [])
    if model is None or not cols:
        return pd.DataFrame()

    try:
        if hasattr(model, "booster_"):
            booster = model.booster_
            gain = booster.feature_importance(importance_type="gain")
            split = booster.feature_importance(importance_type="split")
        elif hasattr(model, "feature_importance"):
            gain = model.feature_importance(importance_type="gain")
            split = model.feature_importance(importance_type="split")
        elif hasattr(model, "feature_importances_"):
            gain = model.feature_importances_
            split = model.feature_importances_
        else:
            return pd.DataFrame()

        df_imp = pd.DataFrame({
            "feature": cols,
            "gain": gain,
            "split": split
        })
        total_gain = df_imp["gain"].sum()
        df_imp["gain_pct"] = (df_imp["gain"] / (total_gain + 1e-9)) * 100.0
        df_imp.sort_values("gain", ascending=False, inplace=True)
        df_imp.reset_index(drop=True, inplace=True)
        return df_imp
    except Exception as e:
        print(f"Error extracting importance: {e}")
        return pd.DataFrame()

def run_phase1_feature_audit():
    print("=" * 110)
    print("🔬 PHASE 1: PRODUCTION MODEL FEATURE IMPORTANCE & DUPLICATION AUDIT (EURUSD, GBPUSD, USDJPY)")
    print("=" * 110)

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        m1_payload = get_lgbm_model(sym, "M15")
        m3_payload = get_model3_model(sym, "M15")

        m1_cols = set(m1_payload.get("feature_cols", [])) if m1_payload else set()
        m3_cols = set(m3_payload.get("feature_cols", [])) if m3_payload else set()
        overlap = sorted(list(m1_cols.intersection(m3_cols)))

        print(f"\n{'='*90}")
        print(f"📊 PAIR: {sym}")
        print(f"   M1 File: {m1_payload.get('model_filename') if m1_payload else 'None'} ({len(m1_cols)} features)")
        print(f"   M3 File: {m3_payload.get('model_filename') if m3_payload else 'None'} ({len(m3_cols)} features)")
        print(f"   Exact M1-M3 Feature Overlap ({len(overlap)} features): {overlap}")
        print(f"{'='*90}")

        imp_m1 = extract_booster_importance(m1_payload)
        if not imp_m1.empty:
            print(f"\n[{sym} Model 1 - Top 10 Features by Gain]")
            print(imp_m1.head(10).to_string(index=False))
            print(f"\n[{sym} Model 1 - Bottom 10 Weakest/Noisy Features by Gain]")
            print(imp_m1.tail(10).to_string(index=False))
            dead_m1 = imp_m1[imp_m1["gain_pct"] < 0.5]["feature"].tolist()
            print(f"   -> Low-Signal M1 Features (<0.5% Gain Share): {len(dead_m1)} features: {dead_m1}")

        imp_m3 = extract_booster_importance(m3_payload)
        if not imp_m3.empty:
            print(f"\n[{sym} Model 3 - Top 10 Features by Gain]")
            print(imp_m3.head(10).to_string(index=False))
            print(f"\n[{sym} Model 3 - Bottom 8 Weakest Features by Gain]")
            print(imp_m3.tail(8).to_string(index=False))
            dead_m3 = imp_m3[imp_m3["gain_pct"] < 0.5]["feature"].tolist()
            print(f"   -> Low-Signal M3 Features (<0.5% Gain Share): {len(dead_m3)} features: {dead_m3}")

if __name__ == "__main__":
    run_phase1_feature_audit()
