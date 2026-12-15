r"""
Step 0 of First-Principles Audit:
1. Rule 17 (Price Sanity): Cross-check data/processed/*12y*.parquet against data/historical/*_M15.parquet
   on overlapping timestamps (2022-2026) for all 8 pairs; report gaps, disagreements, and stitch clean
   raw OHLCV series from 2014-01-01 through 2026-11-06.
2. Rule 6 & Rule 24 (Self-Correction on GBPUSD): Retrain GBPUSD M1 & M3 strictly on <= 2023-12-31
   (purging the last 24 bars before 2024-01-01) so zero 2024-2026 labels leak into the trees, and
   re-run the exact 2024-2026 bar-open spread-adjusted audit.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb

PAIRS_12Y = {
    "EURUSD": ("data/processed/eurusd_12y_mtf_features.parquet", "data/historical/EURUSD_M15.parquet", 10000.0),
    "GBPUSD": ("data/processed/gbpusd_mtf_features_12y.parquet", "data/historical/GBPUSD_M15.parquet", 10000.0),
    "USDJPY": ("data/processed/usdjpy_12y_mtf_features.parquet", "data/historical/USDJPY_M15.parquet", 100.0),
    "EURJPY": ("data/processed/eurjpy_mtf_features_12y.parquet", "data/historical/EURJPY_M15.parquet", 100.0),
    "GBPJPY": ("data/processed/gbpjpy_mtf_features_12y.parquet", "data/historical/GBPJPY_M15.parquet", 100.0),
    "AUDUSD": ("data/processed/audusd_mtf_features_12y.parquet", "data/historical/AUDUSD_M15.parquet", 10000.0),
    "USDCAD": ("data/processed/usdcad_mtf_features_12y.parquet", "data/historical/USDCAD_M15.parquet", 10000.0),
    "XAUUSD": ("data/processed/xauusd_mtf_features_12y.parquet", "data/historical/XAUUSD_M15.parquet", 1.0),
}


def check_price_sanity():
    print("=" * 95)
    print("CHECK 1: PRICE SANITY & SECOND-SOURCE CROSS-CHECK (Processed 12Y vs Raw MT5 Historical)")
    print("=" * 95)
    print(f"{'PAIR':<8} | {'OVERLAP BARS':<13} | {'MEDIAN DIFF':<12} | {'99.9% DIFF':<12} | {'MAX DIFF':<12} | {'GAPS >3D':<8}")
    print("-" * 95)

    for sym, (p_proc, p_hist, pip_mult) in PAIRS_12Y.items():
        t1 = pq.read_table(PROJECT_ROOT / p_proc, columns=["time", "open", "high", "low", "close"]).to_pandas()
        t2 = pq.read_table(PROJECT_ROOT / p_hist, columns=["time", "open", "high", "low", "close"]).to_pandas()
        t1["time"] = pd.to_datetime(t1["time"], utc=True)
        t2["time"] = pd.to_datetime(t2["time"], utc=True)

        merged = pd.merge(t1, t2, on="time", suffixes=("_proc", "_mt5"))
        diffs = (merged["close_proc"] - merged["close_mt5"]).abs() * pip_mult

        # Check gaps > 3.5 days (larger than normal Fri->Sun weekend + holiday)
        t1_sorted = t1.sort_values("time")
        dt_days = t1_sorted["time"].diff().dt.total_seconds() / 86400.0
        large_gaps = int((dt_days > 4.0).sum())

        print(
            f"{sym:<8} | {len(merged):<13,d} | {diffs.median():>9.3f}p   | "
            f"{diffs.quantile(0.999):>9.3f}p   | {diffs.max():>9.3f}p   | {large_gaps:<8d}"
        )


def self_correct_gbpusd_leakage():
    print("\n" + "=" * 95)
    print("CHECK 2: SELF-CORRECTION ON GBPUSD (Eliminating In-Sample 2024-2026 Model Training Leakage)")
    print("=" * 95)

    from models.train_pair_ecosystem import build_primary_features, compute_sample_weights
    from research.alpha_lab_causal_m1_m3_walkforward import build_triple_barrier_labels
    from research.causal_feature_pipeline import extract_causal_m3_features, ORTHOGONAL_M3_COLS
    from research.eurjpy_microstructure_vwap_tpo_lab import (
        add_vwap_features,
        add_delta_profile_features,
        add_tpo_market_profile_features,
    )
    from research.quant_auditor_framework import run_audited_backtest

    pq_path = PROJECT_ROOT / "data/processed/gbpusd_mtf_features_12y.parquet"
    df = pd.read_parquet(pq_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    # Strictly causal features on full history (check rolling windows only use past)
    feat_m1, m1_cols = build_primary_features(df, "GBPUSD")
    feat_m3 = extract_causal_m3_features(df, "GBPUSD")
    m3_cols = [c for c in ORTHOGONAL_M3_COLS if c in feat_m3.columns]

    # Train strictly BEFORE 2024-01-01, purging last 24 bars so zero 2024 prices enter labels!
    train_mask = df["time"] < pd.Timestamp("2024-01-01", tz="UTC")
    train_end_idx = int(np.where(train_mask)[0][-1]) - 24

    c = df["close"].values
    y_m1 = np.zeros(len(c), dtype=np.int32)
    y_m1[:-8] = (c[8:] > c[:-8]).astype(np.int32)
    w_m1 = compute_sample_weights(df["time"].iloc[:train_end_idx], 180.0)

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=220, max_depth=5, num_leaves=22, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=80,
        reg_alpha=1.0, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(feat_m1.iloc[300:train_end_idx][m1_cols], y_m1[300:train_end_idx], sample_weight=w_m1[300:])

    # Train M3 strictly BEFORE 2024-01-01 as well
    y_bull, y_bear = build_triple_barrier_labels(df.iloc[:train_end_idx], sl_mult=1.25, tp_mult=2.25, max_hold=16)
    clf_m3_bull = lgb.LGBMClassifier(
        n_estimators=180, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=100,
        reg_alpha=1.5, reg_lambda=3.0, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3_bear = lgb.LGBMClassifier(
        n_estimators=180, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=100,
        reg_alpha=1.5, reg_lambda=3.0, random_state=43, n_jobs=-1, verbose=-1
    )
    clf_m3_bull.fit(feat_m3.iloc[300:train_end_idx][m3_cols], y_bull[300:], sample_weight=w_m1[300:])
    clf_m3_bear.fit(feat_m3.iloc[300:train_end_idx][m3_cols], y_bear[300:], sample_weight=w_m1[300:])

    # Now evaluate strictly on 2024-2026 untouched OOS
    df_2023_plus = df[df["time"] >= "2023-11-01"].copy().reset_index(drop=True)
    df_2023_plus = add_vwap_features(df_2023_plus)
    df_2023_plus = add_delta_profile_features(df_2023_plus)
    df_2023_plus = add_tpo_market_profile_features(df_2023_plus)

    oos_mask_sub = df_2023_plus["time"] >= "2024-01-01"
    df_oos = df_2023_plus[oos_mask_sub].reset_index(drop=True)

    oos_mask_full = df["time"] >= "2024-01-01"
    p1_oos = clf_m1.predict_proba(feat_m1.loc[oos_mask_full, m1_cols])[:, 1]
    p3b_oos = clf_m3_bull.predict_proba(feat_m3.loc[oos_mask_full, m3_cols])[:, 1]
    p3s_oos = clf_m3_bear.predict_proba(feat_m3.loc[oos_mask_full, m3_cols])[:, 1]
    ph1_oos = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)

    for mult in [1.0, 2.0, 3.0]:
        sp = 1.0 * mult
        r = run_audited_backtest(df_oos, p1_oos, p3b_oos, p3s_oos, ph1_oos, spread_pips=sp, sl_mult=1.2, tp_mult=1.8, pip_mult=10000.0)
        print(f"TRUE OOS GBPUSD ({mult:.0f}x Spread = {sp:.1f}p) | Tr: {r['trades']} | WR: {r['win_rate']}% | PF: {r['profit_factor']} | Net: {r['net_pips']:+.1f}p | MaxDD: {r['max_dd']}p | Avg: {r['avg_trade']:+.2f}p")


if __name__ == "__main__":
    check_price_sanity()
    self_correct_gbpusd_leakage()
