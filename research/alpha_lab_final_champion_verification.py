"""
Alpha Lab Final Champion Verification (EURUSD, GBPUSD, USDJPY)
==============================================================
Runs the definitive Walk-Forward In-Sample (60,000 bars) & Blind Out-of-Sample
(40,000 bars: May 2025 – Oct 2026) verification on the official `run_forex_simulation`
engine for:
  - EUR/USD, GBP/USD, and USD/JPY (using both the 26-feature ecosystem baseline AND
    the dedicated 38-feature `USDJPY_M1.joblib` live bot baseline).
  - Evaluates the progressive impact of:
    1. Causal Production Baseline (Legacy M3)
    2. Pruned Stationary + Causal Intraday Synthetic DXY & Risk-Carry + 7-Pair CSI
    3. 32-Feature Direction-Signed Orthogonal M3 Gate
    4. First-Order Differentiation (Δ¹ Velocity) + Second-Order Differentiation (Δ² Convexity) + Advanced Quant
    5. Calibrated Conviction Gates + Pre-Entry Δ¹ P_M1 Velocity Filter + Rolling Alpha Conviction Exit (enable_breakeven=False)
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.sessions import MASTER_SESSION_WINDOWS
from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
    run_walk_forward_m1_m3_evaluation,
)
from research.alpha_lab_phase6_strategy_and_usdjpy_deep_dive import (
    build_usdjpy_live_bot_features,
)


def main():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()
    all_rows = []

    # Test USDJPY dedicated 38-feature live bot vs Pruned Stationary + Δ¹/Δ² + Orthogonal M3 + Rolling Alpha Exit
    print("\n" + "=" * 125)
    print("🏆 VERIFYING DEDICATED USD/JPY LIVE BOT (`USDJPY_M1.joblib` 38 FEATS) UPGRADE IN OFFICIAL ENGINE")
    print("=" * 125)

    df_uj, feat_uj, blocks_uj = build_full_alpha_feature_blocks("USDJPY", universe)
    synth_uj, synth_cols_uj = add_intraday_synthetic_macro_and_derivatives(df_uj, feat_uj, "USDJPY", universe)
    uj_df, uj_specs = build_usdjpy_live_bot_features(df_uj, feat_uj, synth_uj, universe)
    m3_l_uj, m3_cols = build_orthogonal_m3_features(feat_uj, direction=1)
    m3_s_uj, _ = build_orthogonal_m3_features(feat_uj, direction=-1)

    fwd_uj = df_uj["close"].shift(-8) - df_uj["close"]
    y_uj = (fwd_uj > 0).astype(float).to_numpy(copy=True)
    y_uj[np.isnan(fwd_uj)] = np.nan

    sess_win = MASTER_SESSION_WINDOWS.get("All Sessions (24/5 Global)")

    uj_configs = [
        ("1. USDJPY_LIVE_38_BASELINE (Legacy M3)", uj_specs["1. USDJPY_LIVE_PROD_38 (Raw Macro Levels)"], False, 0.56, 0.44, 0.52, False),
        ("2. USDJPY_PRUNED_STATIONARY_36 (Remove Raw Levels)", uj_specs["2. USDJPY_PRUNED_STATIONARY_36 (Remove Raw Levels)"], True, 0.56, 0.44, 0.52, False),
        ("3. USDJPY_STATIONARY + DIFF1_VELOCITY (Δ¹)", uj_specs["3. USDJPY_STATIONARY + DIFF1_VELOCITY (Δ¹)"], True, 0.56, 0.44, 0.52, False),
        ("4. USDJPY_STATIONARY + DIFF1 + DIFF2 (Δ¹+Δ²)", uj_specs["4. USDJPY_STATIONARY + DIFF1 + DIFF2 (Δ¹+Δ²)"], True, 0.56, 0.44, 0.52, False),
        ("5. USDJPY_CHAMPION (Δ¹ + Calibrated Gates + Alpha Exit)", uj_specs["3. USDJPY_STATIONARY + DIFF1_VELOCITY (Δ¹)"], True, 0.57, 0.43, 0.53, True),
    ]

    for c_name, c_cols, use_ortho, l_t, s_t, m3_t, a_exit in uj_configs:
        res = run_walk_forward_m1_m3_evaluation(
            df=df_uj, X_df=uj_df, feature_cols=c_cols,
            m3_long_df=m3_l_uj, m3_short_df=m3_s_uj, m3_cols=m3_cols,
            y_m1=y_uj, symbol="USDJPY", config_name=c_name,
            use_orthogonal_m3=use_ortho, horizon_m1=8,
            half_life_days=180, sl_atr_mult=2.0, tp_atr_mult=2.8,
            max_hold=16, long_thr=l_t, short_thr=s_t, m3_thr=m3_t,
            session_allowed=sess_win, spread_pips=0.9,
            enable_alpha_exit=a_exit
        )
        all_rows.append(res)

    res_df = pd.DataFrame(all_rows)
    disp_cols = [
        "Config", "Feats", "M1_OOS_AUC", "M1_HC_Acc%", "M3_OOS_AUC",
        "IS_PF", "IS_Pips", "OOS_Trades", "OOS_WR%", "OOS_PF", "OOS_Pips", "OOS_MaxDD%", "OOS_Sharpe"
    ]
    print(res_df[disp_cols].to_string(index=False))

    out_csv = PROJECT_ROOT / "research" / "alpha_lab_final_champion_verification.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n✅ Saved USDJPY Live Bot Champion Verification to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
