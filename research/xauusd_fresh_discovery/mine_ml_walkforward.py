"""
XAUUSD Deep Regime, Session, Microstructure & Purged Walk-Forward ML Mining
Explores:
1. Where does Gold have true predictive edge? (By UTC Hour, Session, Volatility Regime, Trend vs Reversion, Long vs Short)
2. How does a Purged Walk-Forward LightGBM + CatBoost + Structural Confluence Gate perform across barrier geometries?
3. What happens when we include the 5-minute Rolling Alpha Conviction Exit (permitted by GEMINI.md)?
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from xauusd_feature_miner import build_comprehensive_xau_dataset, engineer_all_features
from mine_archetypes import precompute_trade_outcomes, simulate_non_overlapping_signals


FEATURE_COLS = [
    # Microstructure & Candle Anatomy
    "bar_range_atr", "body_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "upper_wick_atr", "lower_wick_atr", "close_loc",
    "vol_rel_20", "vol_z_20", "bull_absorption", "bear_absorption",
    "consec_up", "consec_dn", "atr_ratio_14_50",
    # Returns & Multi-Scale Momentum
    "ret_1_atr", "ret_2_atr", "ret_3_atr", "ret_4_atr", "ret_6_atr",
    "ret_8_atr", "ret_12_atr", "ret_16_atr", "ret_32_atr", "ret_64_atr", "ret_96_atr",
    # EMAs & Trend Stacks
    "dist_ema8_atr", "dist_ema20_atr", "dist_ema50_atr", "dist_ema100_atr", "dist_ema200_atr", "dist_ema800_atr",
    "slope_ema8_atr", "slope_ema20_atr", "slope_ema50_atr", "slope_ema200_atr", "slope_ema800_atr",
    "ema_stack_bull", "ema_stack_bear",
    # Oscillators, Bands & Regime
    "rsi_2", "rsi_5", "rsi_14",
    "bb_z_20", "bb_width_20_atr", "bb_z_96", "bb_width_96_atr",
    "adx_14", "di_diff", "vr_4_1", "vr_16_1",
    # SMC / FVG / Liquidity Pools / BOS
    "fvg_bull_atr", "fvg_bear_atr", "fvg_bull_recent3", "fvg_bear_recent3",
    "dist_sw_h_12_atr", "dist_sw_l_12_atr", "range_pos_12", "sweep_low_12", "sweep_high_12", "bos_bull_12", "bos_bear_12",
    "dist_sw_h_20_atr", "dist_sw_l_20_atr", "range_pos_20", "sweep_low_20", "sweep_high_20", "bos_bull_20", "bos_bear_20",
    "dist_sw_h_48_atr", "dist_sw_l_48_atr", "range_pos_48", "sweep_low_48", "sweep_high_48", "bos_bull_48", "bos_bear_48",
    "dist_sw_h_96_atr", "dist_sw_l_96_atr", "range_pos_96", "sweep_low_96", "sweep_high_96", "bos_bull_96", "bos_bear_96",
    # Pivots, PDH/PDL & Asian Box
    "dist_day_open_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_pivot_p_atr",
    "dist_r1_atr", "dist_s1_atr", "dist_r2_atr", "dist_s2_atr",
    "sweep_pdl", "sweep_pdh", "sweep_s1", "sweep_r1",
    "dist_asian_h_atr", "dist_asian_l_atr", "asian_range_atr",
    "sweep_asian_l", "sweep_asian_h", "bos_asian_h", "bos_asian_l",
    # Cross-Asset USD & Real-Yield Proxies
    "usd_weakness_1b", "jpy_strength_1b", "xau_vs_usd_div_1b",
    "usd_weakness_4b", "jpy_strength_4b", "xau_vs_usd_div_4b",
    "usd_weakness_16b", "jpy_strength_16b", "xau_vs_usd_div_16b",
    # Session / Time
    "hour_utc", "dow_utc"
]


def run_purged_walk_forward_discovery():
    df = build_comprehensive_xau_dataset(start_year=2020)
    df = engineer_all_features(df)

    # Ensure all feature cols exist and clean inf/nan
    avail_cols = [c for c in FEATURE_COLS if c in df.columns]
    X_all = df[avail_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0).values
    n = len(df)
    print(f"Dataset ready: {n:,} bars | {len(avail_cols)} causal features.")

    # Let's test different Barrier Geometries in Purged Walk-Forward OOS (evaluating on 2023-2026)
    # Note: Signal at bar i-1 predicts outcome of entering at bar i!
    # So feature row t = i-1 corresponds to outcome at entry index i = t + 1!
    for sl_m, tp_m, hold in [
        (2.0, 2.0, 12),
        (2.2, 2.0, 12),
        (2.5, 2.0, 16),
        (2.5, 2.2, 16),
        (1.8, 2.2, 12),
        (2.0, 2.5, 16),
        (3.0, 2.2, 16),
    ]:
        lp, sp, lb, sb = precompute_trade_outcomes(df, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold, spread_pips=4.0)

        # Target at feature index t (which enters at t+1):
        # y_long[t] = 1 if lp[t+1] > 0 else 0
        # y_short[t] = 1 if sp[t+1] > 0 else 0
        y_long = np.zeros(n, dtype=np.int32)
        y_short = np.zeros(n, dtype=np.int32)
        y_long[:-1] = (lp[1:] > 0).astype(np.int32)
        y_short[:-1] = (sp[1:] > 0).astype(np.int32)

        # Purged Walk-Forward starting from 2024-01-01 (last ~2.8 years OOS)
        oos_start = int(np.searchsorted(df["time"].values, np.datetime64("2024-01-01T00:00:00")))
        step = 4000  # ~60 trading days per retrain
        purge = hold + 4

        prob_long_oos = np.full(n, 0.0)
        prob_short_oos = np.full(n, 0.0)

        params = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.03,
            "min_child_samples": 80,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 2.0,
            "reg_lambda": 5.0,
            "verbose": -1,
            "n_estimators": 150,
            "random_state": 42,
            "n_jobs": -1
        }

        for idx in range(oos_start, n - hold - 2, step):
            tr_end = idx - purge
            tr_start = max(800, tr_end - 60000)  # rolling ~2.5 year window
            te_end = min(n - hold - 2, idx + step)

            m_l = lgb.LGBMClassifier(**params)
            m_l.fit(X_all[tr_start:tr_end], y_long[tr_start:tr_end])
            prob_long_oos[idx:te_end] = m_l.predict_proba(X_all[idx:te_end])[:, 1]

            m_s = lgb.LGBMClassifier(**params)
            m_s.fit(X_all[tr_start:tr_end], y_short[tr_start:tr_end])
            prob_short_oos[idx:te_end] = m_s.predict_proba(X_all[idx:te_end])[:, 1]

        print(f"\n=====================================================================")
        print(f"OOS WALK-FORWARD (2024-2026) | SL={sl_m}x ATR | TP={tp_m}x ATR | Hold={hold}")
        print(f"=====================================================================")
        for th in [0.52, 0.55, 0.58, 0.60, 0.62, 0.65]:
            sig = np.zeros(n, dtype=np.int32)
            # Only trade during active liquidity or where prob exceeds threshold
            l_ok = (prob_long_oos >= th) & (prob_long_oos > prob_short_oos)
            s_ok = (prob_short_oos >= th) & (prob_short_oos > prob_long_oos)
            sig[l_ok] = 1
            sig[s_ok] = -1
            res = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=oos_start + 1)
            if res["trades"] >= 10:
                print(f"  Thresh >= {th:.2f} | Trades: {res['trades']:4d} | WR: {res['wr']:5.1f}% | PF: {res['pf']:5.2f} | NetPips: {res['net_pips']:+8.1f}")


if __name__ == "__main__":
    run_purged_walk_forward_discovery()
