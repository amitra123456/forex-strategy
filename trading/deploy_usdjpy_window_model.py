"""
Deployment Script: Deploy USD/JPY Window-Retrained Uniform M1 & M3 Models to Production
"""

import sys
import shutil
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
from datetime import datetime, timezone
from data.db_manager import get_pair_parameters, save_pair_parameters

def deploy_models():
    print("=" * 80)
    print("🚀 DEPLOYING USD/JPY WINDOW-RETRAINED UNIFORM MODELS (M1 + M3) TO PRODUCTION")
    print("=" * 80)

    research_dir = PROJECT_ROOT / "models" / "research"
    live_dir = PROJECT_ROOT / "models" / "live"
    models_dir = PROJECT_ROOT / "models"

    m1_src = research_dir / "USDJPY_M1_window_uniform.joblib"
    m3_src = research_dir / "USDJPY_M3_window_uniform.joblib"

    if not m1_src.exists() or not m3_src.exists():
        raise FileNotFoundError(f"Source models not found in {research_dir}")

    # 1. Back up existing live models
    live_dir.mkdir(parents=True, exist_ok=True)
    m1_live = live_dir / "USDJPY_M1.joblib"
    m3_live = live_dir / "USDJPY_M3.joblib"

    if m1_live.exists():
        bak_m1 = live_dir / "USDJPY_M1_pre_window_retrained_bak.joblib"
        shutil.copy2(m1_live, bak_m1)
        print(f"Backed up existing live M1 to: {bak_m1.name}")

    if m3_live.exists():
        bak_m3 = live_dir / "USDJPY_M3_pre_window_retrained_bak.joblib"
        shutil.copy2(m3_live, bak_m3)
        print(f"Backed up existing live M3 to: {bak_m3.name}")

    # 2. Deploy to models/live/
    shutil.copy2(m1_src, m1_live)
    shutil.copy2(m3_src, m3_live)
    print(f"✅ Deployed new M1 to: {m1_live}")
    print(f"✅ Deployed new M3 to: {m3_live}")

    # 3. Deploy to models/ for default fallback compatibility
    m1_data = joblib.load(m1_src)
    m3_data = joblib.load(m3_src)

    payload_m1 = {
        "model": m1_data["model"],
        "feature_cols": m1_data["feature_cols"],
        "symbol": "USDJPY",
        "timeframe": "M15",
        "architecture_version": "usdjpy_window_uniform_38",
        "half_life": None,
        "trained_bars": 22485,
        "deployed_at": datetime.now(timezone.utc).isoformat()
    }
    payload_m3 = {
        "model": m3_data["model"],
        "feature_cols": m3_data["feature_cols"],
        "symbol": "USDJPY",
        "timeframe": "M15",
        "architecture_version": "usdjpy_window_uniform_28",
        "trained_bars": 22485,
        "deployed_at": datetime.now(timezone.utc).isoformat()
    }

    joblib.dump(payload_m1, models_dir / "lgbm_usdjpy.joblib")
    joblib.dump(payload_m1, models_dir / "lgbm_usdjpy_m15.joblib")
    joblib.dump(payload_m3, models_dir / "lgbm_model3_usdjpy_m15.joblib")
    print(f"✅ Synchronized models/ root fallback artifacts (lgbm_usdjpy.joblib, lgbm_model3_usdjpy_m15.joblib)")

    # 4. Verify and enforce production DB parameters
    print("\n[Verifying SQLite Production Parameters for USDJPY in forex_params.db]")
    params_to_set = {
        "long_thresh": 0.64,
        "short_thresh": 0.36,
        "model3_threshold": 0.68,
        "use_model3": 1,
        "tp_atr_mult": 2.8,
        "sl_atr_mult": 2.0,
        "max_hold_bars": 16,
        "enable_breakeven": 0,  # Permanent rule
        "enable_london_fix_filter": 1,
        "enable_tokyo_postfix_shield": 1,
        "enable_friday_derisk": 1,
        "enable_ny_close_shield": 1,
        "half_life_days": 0  # 0 indicates Uniform (No Decay)
    }

    save_pair_parameters("USDJPY", params_to_set)
    for k, v in params_to_set.items():
        print(f"  {k} -> {v}")

    active_p = get_pair_parameters("USDJPY")
    print("\nVerified Active Parameters in DB:")
    for k in ["long_thresh", "short_thresh", "model3_threshold", "tp_atr_mult", "sl_atr_mult", "enable_breakeven", "enable_friday_derisk", "enable_ny_close_shield"]:
        print(f"  {k}: {active_p.get(k)}")

    print("\n🎉 PRODUCTION DEPLOYMENT COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    deploy_models()
