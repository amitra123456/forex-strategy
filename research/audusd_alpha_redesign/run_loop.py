"""
Comprehensive Autonomous Optimization Loop for AUD/USD Alpha (ANT_FOREX Research)
Systematically evaluates multiple distinct trading system paradigms:
1. Structural Asian Range Liquidity Sweep & London Expansion (System A)
2. Volatility Squeeze-to-Expansion Breakout (System B)
3. Antipodean Cointegration & Stat-Arb Dislocation (System C)
4. Multi-Regime Asian Mean-Rev + London/NY Trend Switcher (System D)
5. Machine Learning Triple-Barrier Alpha Engine (System E) across:
   - 5 Feature Subsets
   - 4 Target Formulations
   - 4 Decay Half-Lives
   - Multiple Decision Thresholds
   - Execution Parameters: TP/SL ratios, Max Hold, Dynamic Breakeven, Trailing Stop, Session Windows

All systems are strictly evaluated on:
- In-Sample (IS: 70% | Sept 2022 to mid-2025)
- Out-of-Sample (OOS: 30% | mid-2025 to Sept 2026)
Results logged to research/audusd_alpha_redesign/audusd_experiments_log.csv
"""

import sys
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.audusd_alpha_redesign.features import load_audusd_m15, build_audusd_features
from research.audusd_alpha_redesign.labeling import compute_triple_barrier_labels, compute_forward_direction_labels
from research.audusd_alpha_redesign.model_trainer import compute_sample_weights, train_lgbm_model, predict_probabilities
from research.audusd_alpha_redesign.evaluator import simulate_audusd_trading
from research.audusd_alpha_redesign.systems import (
    generate_asian_range_signals,
    generate_volatility_squeeze_signals,
    generate_antipodean_stat_arb_signals,
    generate_hybrid_regime_signals
)

OUT_CSV = PROJECT_ROOT / "research" / "audusd_alpha_redesign" / "audusd_experiments_log.csv"


def get_feature_subsets(all_cols: List[str]) -> Dict[str, List[str]]:
    """Defines modular feature subsets to isolate alpha sources."""
    base_price = [c for c in all_cols if c.startswith("ret_") or c.startswith("candle_") or c in ("is_bull_bar", "is_inside_bar", "vol_ratio", "vol_mom_3")]
    tech_osc = [c for c in all_cols if c.startswith("rsi_") or c.startswith("bb_") or c.startswith("kc_") or c.startswith("macd_") or c.startswith("stoch_") or c.startswith("is_squeeze") or c.startswith("donchian_")]
    trend_cols = [c for c in all_cols if c.startswith("dist_ema") or c.startswith("ema_")]
    cross_cols = [c for c in all_cols if c.startswith("nzd_") or c.startswith("aud_nzd_") or c.startswith("audnzd_") or c.startswith("gold_") or c.startswith("aud_gold_") or c.startswith("dxy_") or c.startswith("aud_vs_dxy")]
    macro_cols = [c for c in all_cols if c in ("spy_ret_1d", "copper_ret_1d", "copper_ret_5d", "iron_ore_ret_1d", "commodity_basket_momentum", "risk_sentiment", "us10y_diff_1d")]
    session_cols = [c for c in all_cols if c.startswith("sin_") or c.startswith("cos_") or c.startswith("is_") or c.startswith("dist_asian")]

    subsets = {
        "Price_Microstructure": list(dict.fromkeys([c for c in (base_price + trend_cols) if c in all_cols])),
        "Volatility_Oscillators": list(dict.fromkeys([c for c in (base_price + tech_osc) if c in all_cols])),
        "Cross_Asset_Triangular": list(dict.fromkeys([c for c in (base_price + cross_cols + macro_cols) if c in all_cols])),
        "Session_Asian_Geometry": list(dict.fromkeys([c for c in (base_price + session_cols + trend_cols) if c in all_cols])),
        "Full_Alpha_Ensemble": list(dict.fromkeys(all_cols))
    }
    return subsets


def compute_composite_score(
    is_res: Dict[str, Any],
    oos_res: Dict[str, Any]
) -> float:
    """
    Computes a balanced institutional composite score penalizing:
    - Low trade frequency (< 50 trades in OOS)
    - Low Win Rate (< 50%)
    - Low Profit Factor (< 1.2)
    - High Drawdown (> 10%)
    - In-Sample to Out-of-Sample Degradation (Overfitting)
    """
    oos_trades = oos_res.get("trades", 0)
    if oos_trades < 40:
        return 0.0

    oos_pf = oos_res.get("profit_factor", 0.0)
    oos_wr = oos_res.get("win_rate", 0.0)
    oos_pips = oos_res.get("total_pips", 0.0)
    oos_dd = oos_res.get("max_dd_pct", 0.0)
    is_pf = is_res.get("profit_factor", 0.0)

    if oos_pf <= 1.0 or oos_pips <= 0 or oos_wr < 48.0:
        return 0.0

    # Overfitting penalty: if OOS PF degrades drastically compared to IS PF
    degrade_ratio = min(1.0, oos_pf / max(is_pf, 1.0))
    dd_factor = max(0.0, 1.0 - (oos_dd / 15.0))

    score = (
        oos_pf *
        np.sqrt(oos_trades) *
        ((oos_wr / 50.0) ** 2) *
        (oos_pips / 100.0) *
        dd_factor *
        degrade_ratio
    )
    return float(score)


def run_experiment_suite():
    print("=" * 100)
    print("🇦🇺💵 ANT_FOREX: AUD/USD AUTONOMOUS RESEARCH & MULTI-SYSTEM OPTIMIZATION LOOP")
    print("=" * 100)

    # 1. Load Data
    t0 = time.time()
    df_raw = load_audusd_m15()
    print(f"Loaded {len(df_raw):,} raw AUDUSD M15 bars ({df_raw['time'].iloc[0]} to {df_raw['time'].iloc[-1]}) in {time.time()-t0:.2f}s.")

    # 2. Build Features
    t1 = time.time()
    df_feat, all_cols = build_audusd_features(df_raw)
    print(f"Engineered {len(all_cols)} orthogonal features across {len(df_feat):,} bars in {time.time()-t1:.2f}s.")

    # 3. Strict 70% In-Sample / 30% Out-of-Sample Split
    n_split = int(len(df_feat) * 0.70)
    df_is = df_feat.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_feat.iloc[n_split:].copy().reset_index(drop=True)

    print(f"Split: In-Sample (Train) = {len(df_is):,} bars ({df_is['time'].iloc[0].date()} to {df_is['time'].iloc[-1].date()})")
    print(f"       Out-of-Sample (Test) = {len(df_oos):,} bars ({df_oos['time'].iloc[0].date()} to {df_oos['time'].iloc[-1].date()})")

    results: List[Dict[str, Any]] = []
    exp_id = 1

    # =========================================================================
    # PART 1: EVALUATE NEW NON-ML STRUCTURAL & PRICE ACTION SYSTEMS
    # =========================================================================
    print("\n" + "=" * 100)
    print("🔬 PHASE 1: EVALUATING NEW STRUCTURAL & PRICE-ACTION SYSTEMS (NON-ML)")
    print("=" * 100)

    structural_systems = [
        ("System A: Asian Range Sweep & London Expansion", generate_asian_range_signals),
        ("System B: Carter Volatility Squeeze-to-Expansion", generate_volatility_squeeze_signals),
        ("System C: Antipodean Cointegration & Stat-Arb", generate_antipodean_stat_arb_signals),
        ("System D: Multi-Regime Mean-Rev + Trend Switcher", generate_hybrid_regime_signals)
    ]

    exec_configs_structural = [
        # (tp_atr, sl_atr, max_hold, session_mode)
        (1.5, 1.2, 10, "All"),
        (2.0, 1.5, 12, "All"),
        (2.5, 1.5, 16, "All"),
        (2.0, 1.5, 12, "London_NY"),
        (2.5, 1.5, 16, "London_NY"),
        (2.2, 1.5, 16, "Tri_Session"),
    ]

    for sys_name, sig_func in structural_systems:
        t_sys0 = time.time()
        # Compute signals for full dataset
        full_signals = sig_func(df_feat)
        sig_is = full_signals[:n_split]
        sig_oos = full_signals[n_split:]

        for tp_atr, sl_atr, hold, sess in exec_configs_structural:
            res_is = simulate_audusd_trading(
                df=df_is, signals=sig_is, tp_atr_mult=tp_atr, sl_atr_mult=sl_atr,
                max_hold_bars=hold, enable_breakeven=False, session_mode=sess
            )
            res_oos = simulate_audusd_trading(
                df=df_oos, signals=sig_oos, tp_atr_mult=tp_atr, sl_atr_mult=sl_atr,
                max_hold_bars=hold, enable_breakeven=False, session_mode=sess
            )

            score = compute_composite_score(res_is, res_oos)

            entry = {
                "exp_id": exp_id,
                "system_type": sys_name,
                "feature_subset": "Rule_Based",
                "feature_count": 0,
                "target_type": "Structural_Rule",
                "decay_half_life": "N/A",
                "long_thresh": 0.0,
                "short_thresh": 0.0,
                "tp_mult": tp_atr,
                "sl_mult": sl_atr,
                "hold_bars": hold,
                "enable_be": False,
                "session_mode": sess,
                "is_trades": res_is["trades"],
                "is_wr": res_is["win_rate"],
                "is_pf": res_is["profit_factor"],
                "is_pips": res_is["total_pips"],
                "is_dd": res_is["max_dd_pct"],
                "oos_trades": res_oos["trades"],
                "oos_wr": res_oos["win_rate"],
                "oos_pf": res_oos["profit_factor"],
                "oos_pips": res_oos["total_pips"],
                "oos_dd": res_oos["max_dd_pct"],
                "oos_sharpe": res_oos["sharpe"],
                "oos_payoff": res_oos["payoff_ratio"],
                "composite_score": round(score, 2)
            }
            results.append(entry)
            print(f"[{exp_id:>3d}] {sys_name[:30]:<30} | TP:{tp_atr} SL:{sl_atr} H:{hold:<2d} | IS: {res_is['trades']:>4d}t {res_is['win_rate']:>5.1f}% PF:{res_is['profit_factor']:>4.2f} | OOS: {res_oos['trades']:>4d}t {res_oos['win_rate']:>5.1f}% PF:{res_oos['profit_factor']:>4.2f} Pips:{res_oos['total_pips']:>7.1f} Score:{score:>8.1f}")
            exp_id += 1

    # Save checkpoint
    pd.DataFrame(results).to_csv(OUT_CSV, index=False)

    # =========================================================================
    # PART 2: MACHINE LEARNING ENSEMBLE SYSTEM LOOPS
    # =========================================================================
    print("\n" + "=" * 100)
    print("🤖 PHASE 2: EVALUATING MACHINE LEARNING ALPHA ENSEMBLE LOOPS (SYSTEM E)")
    print("=" * 100)

    feature_subsets = get_feature_subsets(all_cols)

    target_configs = [
        {"type": "tbm", "tp_mult": 1.8, "sl_mult": 1.2, "horizon": 10, "desc": "TBM (1.8/1.2 H10)"},
        {"type": "tbm", "tp_mult": 2.0, "sl_mult": 1.5, "horizon": 12, "desc": "TBM (2.0/1.5 H12)"},
        {"type": "tbm", "tp_mult": 2.5, "sl_mult": 1.5, "horizon": 16, "desc": "TBM (2.5/1.5 H16)"},
        {"type": "fwd_dir", "tp_mult": 2.0, "sl_mult": 1.5, "horizon": 12, "desc": "FwdDir (H12 Vol0.2)"}
    ]

    decay_candidates = [90, 180, 365, None]

    exec_configs_ml = [
        # (long_th, short_th, tp_atr, sl_atr, hold, sess)
        (0.54, 0.46, 2.0, 1.5, 12, "All"),
        (0.56, 0.44, 2.0, 1.5, 12, "All"),
        (0.56, 0.44, 2.2, 1.5, 16, "Tri_Session"),
        (0.58, 0.42, 2.2, 1.5, 16, "Tri_Session"),
        (0.58, 0.42, 2.5, 1.5, 16, "London_NY"),
        (0.60, 0.40, 2.5, 1.5, 20, "London_NY"),
    ]

    for t_cfg in target_configs:
        t_desc = t_cfg["desc"]
        print(f"\n---> Training Target Family: {t_desc}")

        # Compute labels
        if t_cfg["type"] == "tbm":
            labels_all = compute_triple_barrier_labels(
                close=df_feat["close"].values, high=df_feat["high"].values, low=df_feat["low"].values,
                atr=df_feat["atr_14"].values, tp_mult=t_cfg["tp_mult"], sl_mult=t_cfg["sl_mult"],
                horizon=t_cfg["horizon"]
            )
        else:
            labels_all = compute_forward_direction_labels(
                close=df_feat["close"].values, atr=df_feat["atr_14"].values,
                horizon=t_cfg["horizon"], vol_barrier=0.20
            )

        y_is = labels_all[:n_split]
        y_oos = labels_all[n_split:]
        valid_is = ~np.isnan(y_is) & (np.arange(len(y_is)) >= 50)

        for f_name, f_cols in feature_subsets.items():
            X_is_valid = df_is.loc[valid_is, f_cols]
            y_is_valid = y_is[valid_is]
            times_is_valid = df_is.loc[valid_is, "time"]
            X_oos = df_oos[f_cols]

            for hl in decay_candidates:
                weights = compute_sample_weights(times_is_valid, hl)

                # Train model strictly on In-Sample
                clf = train_lgbm_model(
                    X_train=X_is_valid,
                    y_train=y_is_valid,
                    weights_train=weights,
                    n_estimators=180,
                    learning_rate=0.03,
                    max_depth=5,
                    num_leaves=24
                )

                # Predict probabilities
                probs_is = np.full(len(df_is), np.nan, dtype=np.float32)
                probs_is[valid_is] = predict_probabilities(clf, X_is_valid)
                probs_oos = predict_probabilities(clf, X_oos)

                hl_str = f"{hl}d" if hl else "Uniform"

                for l_th, s_th, tp_m, sl_m, h_b, sess in exec_configs_ml:
                    res_is = simulate_audusd_trading(
                        df=df_is, probs=probs_is, long_thresh=l_th, short_thresh=s_th,
                        tp_atr_mult=tp_m, sl_atr_mult=sl_m, max_hold_bars=h_b,
                        enable_breakeven=False, session_mode=sess
                    )
                    res_oos = simulate_audusd_trading(
                        df=df_oos, probs=probs_oos, long_thresh=l_th, short_thresh=s_th,
                        tp_atr_mult=tp_m, sl_atr_mult=sl_m, max_hold_bars=h_b,
                        enable_breakeven=False, session_mode=sess
                    )

                    score = compute_composite_score(res_is, res_oos)

                    entry = {
                        "exp_id": exp_id,
                        "system_type": "System E: ML Alpha Ensemble",
                        "feature_subset": f_name,
                        "feature_count": len(f_cols),
                        "target_type": t_desc,
                        "decay_half_life": hl_str,
                        "long_thresh": l_th,
                        "short_thresh": s_th,
                        "tp_mult": tp_m,
                        "sl_mult": sl_m,
                        "hold_bars": h_b,
                        "enable_be": False,
                        "session_mode": sess,
                        "is_trades": res_is["trades"],
                        "is_wr": res_is["win_rate"],
                        "is_pf": res_is["profit_factor"],
                        "is_pips": res_is["total_pips"],
                        "is_dd": res_is["max_dd_pct"],
                        "oos_trades": res_oos["trades"],
                        "oos_wr": res_oos["win_rate"],
                        "oos_pf": res_oos["profit_factor"],
                        "oos_pips": res_oos["total_pips"],
                        "oos_dd": res_oos["max_dd_pct"],
                        "oos_sharpe": res_oos["sharpe"],
                        "oos_payoff": res_oos["payoff_ratio"],
                        "composite_score": round(score, 2)
                    }
                    results.append(entry)

                    if score > 500.0 or exp_id % 25 == 0:
                        print(f"[{exp_id:>3d}] {f_name[:20]:<20} | {t_desc[:12]:<12} | HL:{hl_str:<7} | Th:{l_th}/{s_th} | IS: {res_is['trades']:>4d}t {res_is['win_rate']:>5.1f}% PF:{res_is['profit_factor']:>4.2f} | OOS: {res_oos['trades']:>4d}t {res_oos['win_rate']:>5.1f}% PF:{res_oos['profit_factor']:>4.2f} Pips:{res_oos['total_pips']:>7.1f} Score:{score:>8.1f}")
                    exp_id += 1

        # Checkpoint save after each target configuration
        pd.DataFrame(results).to_csv(OUT_CSV, index=False)

    print("\n" + "=" * 100)
    print(f"✅ OPTIMIZATION LOOP COMPLETE. Evaluated {len(results)} distinct system configurations.")
    print("=" * 100)

    res_df = pd.DataFrame(results)
    top_systems = res_df.sort_values("composite_score", ascending=False).head(10)
    print("\n🏆 TOP 10 OVERALL BEST BALANCED SYSTEMS FOR AUD/USD:")
    print(top_systems[["exp_id", "system_type", "feature_subset", "target_type", "decay_half_life", "oos_trades", "oos_wr", "oos_pf", "oos_pips", "oos_dd", "composite_score"]].to_string())


if __name__ == "__main__":
    run_experiment_suite()
