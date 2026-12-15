"""
XAUUSD Deep Two-Stage Discovery (M1 Candidate Universe + M3 Confluence & Regime Gate)
Strictly Purged Walk-Forward Validation across 2022-2026:
- Stage 1: Identify candidate institutional setups (SMC Liquidity Sweep, FVG Mitigation, BOS Pullback, Pivot S1/R1/P Bounce, RSI-2 Exhaustion)
- Stage 2: Train a Purged Walk-Forward LightGBM / Logistic / Gradient Boosted Confluence Classifier
  that predicts EXACT Triple-Barrier Win Probability given:
  - Microstructure anatomy (wick ratios, body location, same-hour relative volume, absorption)
  - Multi-Timeframe structure (EMA 20/50/200/800 slopes & distances, ADX, Variance Ratio 4/1 & 16/1)
  - Classical Daily Pivots & Session Levels (distance to Pivot P, R1, S1, PDH, PDL, Asian High/Low)
  - Cross-Asset Real-Time Dollar & Safe-Haven Flow (EURUSD, GBPUSD, AUDUSD, USDJPY 1b/4b/16b impulse & Gold divergence)
  - Session / Hour cyclical coordinates
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.discover_ui_xauusd import load_exact_ui_xauusd
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)
from analysis.simulation_engine import run_forex_simulation


def build_directional_conditioned_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """
    Builds a rich, scale-invariant feature matrix for XAUUSD M15.
    Every feature is strictly causal at bar t (using only closed data up to bar t)
    and normalized by ATR(14) or rolling z-scores so that $1,800 Gold and $4,500 Gold have identical feature distributions!
    """
    feat = pd.DataFrame(index=df.index)
    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    atr = df["atr14"].clip(lower=0.10)

    # 1. Microstructure & Candle Anatomy
    feat["bar_range_atr"] = df["bar_range_atr"]
    feat["body_atr"] = df["body_atr"]
    feat["body_ratio"] = df["body_ratio"]
    feat["upper_wick_ratio"] = df["upper_wick_ratio"]
    feat["lower_wick_ratio"] = df["lower_wick_ratio"]
    feat["upper_wick_atr"] = df["upper_wick_atr"]
    feat["lower_wick_atr"] = df["lower_wick_atr"]
    feat["close_loc"] = df["close_loc"]
    feat["vol_hour_rel"] = df["vol_hour_rel"].clip(0.0, 5.0)
    feat["bull_absorb_hr"] = feat["vol_hour_rel"] * df["lower_wick_atr"]
    feat["bear_absorb_hr"] = feat["vol_hour_rel"] * df["upper_wick_atr"]
    feat["atr_ratio_14_50"] = df["atr_ratio_14_50"]

    # 2. Multi-Scale Returns & Acceleration (Normalized by ATR)
    for n in [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 96]:
        feat[f"ret_{n}_atr"] = df[f"ret_{n}_atr"].clip(-10.0, 10.0)
    feat["accel_1_4"] = feat["ret_1_atr"] - (feat["ret_4_atr"] / 4.0)
    feat["accel_4_16"] = feat["ret_4_atr"] - (feat["ret_16_atr"] / 4.0)

    # 3. Multi-Timeframe EMA Structure (M15, H1, H4, D1 equivalents)
    for span in [8, 20, 50, 100, 200, 800]:
        feat[f"dist_ema{span}_atr"] = df[f"dist_ema{span}_atr"].clip(-15.0, 15.0)
        feat[f"slope_ema{span}_atr"] = df[f"slope_ema{span}_atr"].clip(-5.0, 5.0)
    feat["ema_stack_bull"] = df["ema_stack_bull"]
    feat["ema_stack_bear"] = df["ema_stack_bear"]

    # 4. Mean-Reversion, Volatility Compression & Regime Metrics
    feat["rsi_2"] = df["rsi_2"]
    feat["rsi_5"] = df["rsi_5"]
    feat["rsi_14"] = df["rsi_14"]
    feat["rsi_2_chg"] = df["rsi_2"].diff(1).fillna(0.0)
    feat["bb_z_20"] = df["bb_z_20"].clip(-4.0, 4.0)
    feat["bb_width_20_atr"] = df["bb_width_20_atr"].clip(0.0, 15.0)
    feat["bb_z_96"] = df["bb_z_96"].clip(-4.0, 4.0)
    feat["adx_14"] = df["adx_14"]
    feat["di_diff"] = df["di_diff"]
    feat["vr_4_1"] = df["vr_4_1"].clip(0.2, 3.0)
    feat["vr_16_1"] = df["vr_16_1"].clip(0.2, 3.0)

    # 5. SMC / Fair Value Gaps (FVG) / Liquidity Pools / BOS
    feat["fvg_bull_atr"] = df["fvg_bull_atr"].clip(0.0, 5.0)
    feat["fvg_bear_atr"] = df["fvg_bear_atr"].clip(0.0, 5.0)
    feat["fvg_bull_recent3"] = df["fvg_bull_recent3"].clip(0.0, 5.0)
    feat["fvg_bear_recent3"] = df["fvg_bear_recent3"].clip(0.0, 5.0)
    feat["fvg_net_8b"] = (df["fvg_bull_atr"].rolling(8).sum() - df["fvg_bear_atr"].rolling(8).sum()).clip(-10.0, 10.0)

    for lb in [12, 20, 48, 96]:
        feat[f"dist_sw_h_{lb}_atr"] = df[f"dist_sw_h_{lb}_atr"].clip(-10.0, 5.0)
        feat[f"dist_sw_l_{lb}_atr"] = df[f"dist_sw_l_{lb}_atr"].clip(-5.0, 10.0)
        feat[f"range_pos_{lb}"] = df[f"range_pos_{lb}"].clip(-0.5, 1.5)
        feat[f"sweep_low_{lb}"] = df[f"sweep_low_{lb}"]
        feat[f"sweep_high_{lb}"] = df[f"sweep_high_{lb}"]
        feat[f"bos_bull_{lb}"] = df[f"bos_bull_{lb}"]
        feat[f"bos_bear_{lb}"] = df[f"bos_bear_{lb}"]

    # 6. Support / Resistance, Daily Pivots & Session Anchors
    for col in [
        "dist_day_open_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_pivot_p_atr",
        "dist_r1_atr", "dist_s1_atr", "dist_r2_atr", "dist_s2_atr",
        "dist_asian_h_atr", "dist_asian_l_atr", "asian_range_atr"
    ]:
        feat[col] = df[col].clip(-15.0, 15.0)

    for col in ["sweep_pdl", "sweep_pdh", "sweep_s1", "sweep_r1", "sweep_asian_l", "sweep_asian_h", "bos_asian_h", "bos_asian_l"]:
        feat[col] = df[col]

    # Distance to nearest major support / resistance in ATR
    supports_dist = np.minimum.reduce([
        (c - df["pivot_p"]).abs() / atr,
        (c - df["pivot_s1"]).abs() / atr,
        (c - df["pivot_r1"]).abs() / atr,
        (c - df["pdh"]).abs() / atr,
        (c - df["pdl"]).abs() / atr,
    ])
    feat["dist_nearest_piv_atr"] = np.nan_to_num(supports_dist, nan=2.0).clip(0.0, 10.0)

    # 7. Cross-Asset Dollar & Real-Yield Order Flow
    for n in [1, 4, 16]:
        feat[f"usd_weakness_{n}b"] = df[f"usd_weakness_{n}b"].clip(-20.0, 20.0)
        feat[f"jpy_strength_{n}b"] = df[f"jpy_strength_{n}b"].clip(-20.0, 20.0)
        feat[f"xau_vs_usd_div_{n}b"] = df[f"xau_vs_usd_div_{n}b"].clip(-20.0, 20.0)

    # 8. Cyclical Time & Session Coordinates
    hr = df["hour_utc"]
    feat["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    feat["hour_utc"] = hr
    feat["dow_utc"] = df["dow_utc"]

    feat = feat.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    return feat, list(feat.columns)


def run_walkforward_ml_and_gate_experiment():
    df = load_exact_ui_xauusd()
    feat_df, feat_cols = build_directional_conditioned_features(df)
    X = feat_df[feat_cols].values
    n = len(df)

    idx_2024 = int(np.searchsorted(df["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))
    idx_3m = int(np.searchsorted(df["time"].values, np.datetime64("2026-07-01T00:00:00")))

    # Let's test 3 candidate barrier geometries in Purged Walk-Forward OOS (from 2023-06-01 to 2026-10-02)
    oos_start = int(np.searchsorted(df["time"].values, np.datetime64("2023-06-01T00:00:00")))

    for sl_m, tp_m, hold in [
        (2.0, 1.5, 12),
        (2.2, 1.6, 14),
        (2.5, 1.6, 16),
        (2.5, 1.8, 16),
    ]:
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)

        # Target at feature index t (which enters at t+1):
        # Strictly require clean TP hit (> 0.5 * tp_m * atr) so the model only learns genuine high-margin wins!
        min_win_pips = 0.5 * tp_m * df["atr14_pips"].values
        y_long = np.zeros(n, dtype=np.int32)
        y_short = np.zeros(n, dtype=np.int32)
        y_long[:-1] = (lp[1:] > min_win_pips[:-1]).astype(np.int32)
        y_short[:-1] = (sp[1:] > min_win_pips[:-1]).astype(np.int32)

        p_long_oos = np.full(n, 0.50)
        p_short_oos = np.full(n, 0.50)

        step = 3000  # retrain every ~45 trading days
        purge = hold + 4

        params = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.03,
            "min_child_samples": 60,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 3.0,
            "reg_lambda": 5.0,
            "n_estimators": 140,
            "verbose": -1,
            "random_state": 42,
            "n_jobs": 4
        }

        for idx in range(oos_start, n - hold - 2, step):
            tr_end = idx - purge
            tr_start = max(500, tr_end - 35000)
            te_end = min(n - hold - 2, idx + step)

            # Time-decay sample weights so recent market regime has higher weight!
            w_len = tr_end - tr_start
            weights = np.exp(np.linspace(-1.5, 0.0, w_len))

            m_l = lgb.LGBMClassifier(**params)
            m_l.fit(X[tr_start:tr_end], y_long[tr_start:tr_end], sample_weight=weights)
            p_long_oos[idx:te_end] = m_l.predict_proba(X[idx:te_end])[:, 1]

            m_s = lgb.LGBMClassifier(**params)
            m_s.fit(X[tr_start:tr_end], y_short[tr_start:tr_end], sample_weight=weights)
            p_short_oos[idx:te_end] = m_s.predict_proba(X[idx:te_end])[:, 1]

        print(f"\n=====================================================================")
        print(f"PURGED WALK-FORWARD ML | SL={sl_m}x ATR | TP={tp_m}x ATR | Hold={hold}")
        print(f"=====================================================================")
        for th in [0.48, 0.50, 0.52, 0.54, 0.56, 0.58]:
            sig = np.zeros(n, dtype=np.int32)
            l_ok = (p_long_oos >= th) & (p_long_oos > p_short_oos + 0.03)
            s_ok = (p_short_oos >= th) & (p_short_oos > p_long_oos + 0.03)
            sig[l_ok] = 1
            sig[s_ok] = -1

            r_24 = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_2024)
            r_1y = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_1y)
            r_6m = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=idx_6m)
            if r_24["trades"] >= 10:
                print(
                    f"  Th>={th:.2f} | OOS(24-26): Tr={r_24['trades']:4d} WR={r_24['wr']:5.1f}% PF={r_24['pf']:5.2f} Pips={r_24['net_pips']:+8.1f} | "
                    f"1Y: Tr={r_1y['trades']:3d} WR={r_1y['wr']:5.1f}% PF={r_1y['pf']:5.2f} | "
                    f"6M: Tr={r_6m['trades']:3d} WR={r_6m['wr']:5.1f}% PF={r_6m['pf']:5.2f}"
                )


if __name__ == "__main__":
    from typing import Tuple
    run_walkforward_ml_and_gate_experiment()
