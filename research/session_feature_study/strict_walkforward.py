"""
Strict Walk-Forward Benchmark: Pre-2026 Train vs 2026 Out-of-Sample Test
Evaluates:
1. Baseline Production Architecture (with raw hour & 45 M3 features)
2. Research Streamlined Architecture (pure continuous features & 25 M3 orthogonal features)
Both trained strictly on < 2026-01-01 and tested on 2026-01-01 to 2026-09-25.
"""

import sys
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.session_feature_study.benchmark_m1_m3 import (
    build_research_m1_features, build_research_m3_features,
    run_dual_gate_backtest, M1_STREAMLINED_COLS, M3_STREAMLINED_COLS
)
from research.session_feature_study.experiment_runner import build_dataset_model_a, compute_sample_weights
from data.macro_data_loader import align_macro_features
from data.triangular_features import build_triangular_features
from models.meta_model import build_meta_features
from data.data_loader import compute_atr

EXP_DIR = Path(__file__).resolve().parent

def run_strict_benchmark():
    print("=" * 90)
    print("STRICT WALK-FORWARD BENCHMARK: PRE-2026 TRAIN vs 2026 OUT-OF-SAMPLE TEST")
    print("Both architectures trained strictly on identical history (bars < 2026-01-01)")
    print("=" * 90)

    # Load Data
    raw_df = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet")
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)
    m_df = align_macro_features(raw_df, "EURUSD")
    tri_df, _ = build_triangular_features(m_df, symbol="EURUSD", timeframe="M15")

    split_date = pd.Timestamp("2026-01-01", tz="UTC")
    train_mask = (m_df["time"] < split_date) & (m_df.index >= 100)
    test_mask = (m_df["time"] >= split_date)
    df_oos = m_df[test_mask].reset_index(drop=True)

    y_m1 = ((m_df["close"].shift(-8) - m_df["close"]) > 0).astype(int)
    w_train = compute_sample_weights(m_df["time"][train_mask], 540.0)

    # 1. Train Production Architecture M1 on train_mask (pre-2026)
    print("Training Production Architecture M1 (25 features with raw hour)...")
    XA_full, _, _, _ = build_dataset_model_a(m_df)
    prod_clf = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    prod_clf.fit(XA_full[train_mask], y_m1[train_mask].values, sample_weight=w_train)
    p_prod_arch_oos = prod_clf.predict_proba(XA_full[test_mask])[:, 1]
    p_prod_arch_tr = prod_clf.predict_proba(XA_full[train_mask])[:, 1]

    # 2. Train Research M1 on train_mask
    print("Training Research Streamlined M1 (25 continuous features)...")
    X_res_m1 = build_research_m1_features(m_df)
    res_m1_clf = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    res_m1_clf.fit(X_res_m1[train_mask], y_m1[train_mask].values, sample_weight=w_train)
    p_res_m1_oos = res_m1_clf.predict_proba(X_res_m1[test_mask])[:, 1]
    p_res_m1_tr = res_m1_clf.predict_proba(X_res_m1[train_mask])[:, 1]

    # Shared Triple Barrier Labels on Train Set
    df_tr = m_df[train_mask].reset_index(drop=True)
    close_tr = df_tr["close"].values
    high_tr = df_tr["high"].values
    low_tr = df_tr["low"].values
    atr_tr = compute_atr(df_tr, 10000.0, 14).values

    def build_m3_labels(prob_arr):
        t_idx, t_lbls = [], []
        for i in range(50, len(df_tr) - 14 - 5):
            p = prob_arr[i]
            if p >= 0.54: d = 1
            elif p <= 0.46: d = -1
            else: continue
            c_atr = max(atr_tr[i], 3.5)
            sl_p = close_tr[i] - 1.85 * c_atr / 10000.0 if d == 1 else close_tr[i] + 1.85 * c_atr / 10000.0
            tp_p = close_tr[i] + 2.98 * c_atr / 10000.0 if d == 1 else close_tr[i] - 2.98 * c_atr / 10000.0
            win = 0
            hit = False
            for h in range(1, 15):
                if d == 1:
                    if low_tr[i+h] <= sl_p: win = 0; hit = True; break
                    elif high_tr[i+h] >= tp_p: win = 1; hit = True; break
                else:
                    if high_tr[i+h] >= sl_p: win = 0; hit = True; break
                    elif low_tr[i+h] <= tp_p: win = 1; hit = True; break
            if not hit:
                win = 1 if ((close_tr[i+14] - close_tr[i]) * 10000.0 * d > 0) else 0
            t_idx.append(i)
            t_lbls.append(win)
        return t_idx, t_lbls

    # 3. Train Production Architecture M3 on train_mask (45 features)
    print("Training Production Architecture M3 (45 features with clones, dead & hour)...")
    meta_df_prod, _ = build_meta_features(m_df, "EURUSD", np.full(len(m_df), 0.5))
    unified_prod = pd.concat([meta_df_prod, tri_df], axis=1)
    prod_m3_cols = joblib.load(PROJECT_ROOT / "models" / "lgbm_model3_eurusd_m15.joblib")["feature_cols"]

    idx_p, lbls_p = build_m3_labels(p_prod_arch_tr)
    u_prod_tr = unified_prod[train_mask].copy()
    u_prod_tr["primary_prob"] = p_prod_arch_tr
    u_prod_tr["conviction_strength"] = np.abs(p_prod_arch_tr - 0.50)
    u_prod_tr["trade_direction"] = 1
    for c in prod_m3_cols:
        if c not in u_prod_tr.columns: u_prod_tr[c] = 0.0

    prod_m3_arch = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, max_depth=5, num_leaves=20,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    prod_m3_arch.fit(u_prod_tr[prod_m3_cols].iloc[idx_p], np.array(lbls_p))

    u_prod_te = unified_prod[test_mask].copy()
    u_prod_te["primary_prob"] = p_prod_arch_oos
    u_prod_te["conviction_strength"] = np.abs(p_prod_arch_oos - 0.50)
    u_prod_te["trade_direction"] = 1
    for c in prod_m3_cols:
        if c not in u_prod_te.columns: u_prod_te[c] = 0.0
    p_prod_m3_arch_oos = prod_m3_arch.predict_proba(u_prod_te[prod_m3_cols])[:, 1]

    # 4. Train Research Streamlined M3 on train_mask (25 orthogonal features)
    print("Training Research Streamlined M3 (25 clean orthogonal features)...")
    idx_r, lbls_r = build_m3_labels(p_res_m1_tr)
    p_full_res_tr = np.zeros(len(m_df))
    p_full_res_tr[train_mask] = p_res_m1_tr
    X_m3_full = build_research_m3_features(m_df, p_full_res_tr, tri_df)

    res_m3_clf = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, max_depth=5, num_leaves=20,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    res_m3_clf.fit(X_m3_full[train_mask].iloc[idx_r], np.array(lbls_r))

    X_m3_oos = build_research_m3_features(m_df, np.zeros(len(m_df)), tri_df)[test_mask].copy()
    X_m3_oos["primary_prob"] = p_res_m1_oos
    X_m3_oos["conviction_strength"] = np.abs(p_res_m1_oos - 0.50)
    p_res_m3_oos = res_m3_clf.predict_proba(X_m3_oos[M3_STREAMLINED_COLS])[:, 1]

    # 5. Run Backtests
    sess = [(7, 11), (16, 20)]
    r1 = run_dual_gate_backtest(df_oos, p_prod_arch_oos, use_m3_gate=False, allowed_hours=sess)
    r2 = run_dual_gate_backtest(df_oos, p_prod_arch_oos, p_prod_m3_arch_oos, use_m3_gate=True, m3_thresh=0.70, allowed_hours=sess)
    r3 = run_dual_gate_backtest(df_oos, p_res_m1_oos, use_m3_gate=False, allowed_hours=sess)
    r4 = run_dual_gate_backtest(df_oos, p_res_m1_oos, p_res_m3_oos, use_m3_gate=True, m3_thresh=0.70, allowed_hours=sess)

    print("\n" + "=" * 105)
    print("STRICT HEAD-TO-HEAD SCORECARD: PRODUCTION ARCHITECTURE vs RESEARCH STREAMLINED")
    print("=" * 105)
    print(f"{'Metric':<25} | {'1. Prod Arch M1':<16} | {'2. Prod M1 + M3':<16} | {'3. Res Stream M1':<16} | {'4. Res M1 + M3':<16}")
    print("-" * 105)
    print(f"{'Features (M1 / M3)':<25} | {'25 / None':<16} | {'25 / 45':<16} | {'25 / None':<16} | {'25 / 25':<16}")
    print(f"{'Clock / Dead / Clones':<25} | {'Raw Hour':<16} | {'20 Redundant':<16} | {'0 (Pure)':<16} | {'0 (Pure)':<16}")
    print(f"{'Signals Generated':<25} | {r1['signals_generated']:<16} | {r2['signals_generated']:<16} | {r3['signals_generated']:<16} | {r4['signals_generated']:<16}")
    print(f"{'M3 Veto Rate (%)':<25} | {'0.0%':<16} | {r2['veto_rate']:.1f}%{'':<10} | {'0.0%':<16} | {r4['veto_rate']:.1f}%{'':<10}")
    print(f"{'Completed Trades':<25} | {r1['trades']:<16} | {r2['trades']:<16} | {r3['trades']:<16} | {r4['trades']:<16}")
    print(f"{'Out-of-Sample Win Rate':<25} | {r1['win_rate']:.1f}%{'':<10} | {r2['win_rate']:.1f}%{'':<10} | {r3['win_rate']:.1f}%{'':<10} | {r4['win_rate']:.1f}%{'':<10}")
    print(f"{'Profit Factor':<25} | {r1['profit_factor']:<16.2f} | {r2['profit_factor']:<16.2f} | {r3['profit_factor']:<16.2f} | {r4['profit_factor']:<16.2f}")
    print(f"{'Net Pips':<25} | {r1['total_pips']:+.1f}p{'':<9} | {r2['total_pips']:+.1f}p{'':<9} | {r3['total_pips']:+.1f}p{'':<9} | {r4['total_pips']:+.1f}p{'':<9}")
    print(f"{'Max Drawdown (Pips)':<25} | {r1['max_drawdown_pips']:.1f}p{'':<10} | {r2['max_drawdown_pips']:.1f}p{'':<10} | {r3['max_drawdown_pips']:.1f}p{'':<10} | {r4['max_drawdown_pips']:.1f}p{'':<10}")
    print(f"{'Annualized Sharpe':<25} | {r1['sharpe']:<16.2f} | {r2['sharpe']:<16.2f} | {r3['sharpe']:<16.2f} | {r4['sharpe']:<16.2f}")
    print("=" * 105)

    return {
        "prod_arch_m1": r1,
        "prod_arch_m1_m3": r2,
        "res_stream_m1": r3,
        "res_stream_m1_m3": r4
    }

if __name__ == "__main__":
    run_strict_benchmark()
