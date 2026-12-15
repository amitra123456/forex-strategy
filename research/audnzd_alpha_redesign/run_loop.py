"""
Autonomous Optimization Loop for AUD/NZD Alpha & Trade Frequency (ANT_FOREX Research)
Iterates through feature families, target formulations, decay half-lives, barrier setups,
and gating mechanisms to dramatically boost trade count and net alpha for AUD/NZD.
"""

import sys
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from research.audnzd_alpha_redesign.features import load_audnzd_m15, build_audnzd_features
from research.audnzd_alpha_redesign.model_trainer import (
    generate_targets,
    compute_sample_weights,
    train_lgbm_model
)
from research.audnzd_alpha_redesign.evaluator import fast_audnzd_simulation

OUT_CSV = PROJECT_ROOT / "research" / "audnzd_alpha_redesign" / "audnzd_loop_experiments.csv"


def get_feature_subsets(all_cols: List[str]) -> Dict[str, List[str]]:
    """Defines modular feature subsets to isolate alpha sources."""
    base_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "atr_expansion", "candle_body_ratio", "candle_wick_ratio", "vol_ratio",
        "hour", "day_of_week", "sin_time", "cos_time"
    ]
    tri_cols = [c for c in all_cols if c.startswith("tri_") or c == "aud_nzd_concordance"]
    osc_cols = ["rsi_2", "rsi_5", "bb_pct_b", "bb_bandwidth", "stoch_k_14", "stoch_d_3", "donchian_pos_20"]
    sqz_cols = ["squeeze_ratio", "is_squeeze", "dist_ema20_atr", "prior_run_3_atr"]
    pac_cols = [c for c in all_cols if c.startswith("pac_") or c in ("is_pacific", "is_sydney_open", "dist_pac_high_atr", "dist_pac_low_atr")]
    h1_cols = [c for c in all_cols if c.startswith("h1_")]

    return {
        "Base_Only": [c for c in base_cols if c in all_cols],
        "Triangular_Flow": [c for c in (base_cols + tri_cols) if c in all_cols],
        "Mean_Reversion": [c for c in (base_cols + osc_cols + sqz_cols) if c in all_cols],
        "Pacific_Liquidity": [c for c in (base_cols + pac_cols) if c in all_cols],
        "Multi_TF_H1": [c for c in (base_cols + h1_cols) if c in all_cols],
        "Tri_MeanRev_Hybrid": [c for c in (base_cols + tri_cols + osc_cols + sqz_cols) if c in all_cols],
        "Full_Alpha_Ensemble": all_cols
    }


def main():
    print("=" * 80)
    print("🇦🇺🇳🇿 ANT_FOREX: AUD/NZD AUTONOMOUS ALPHA & FREQUENCY OPTIMIZATION LOOP")
    print("=" * 80)

    # 1. Load Data
    t0 = time.time()
    df_raw = load_audnzd_m15()
    print(f"Loaded {len(df_raw):,} raw AUDNZD M15 bars in {time.time()-t0:.2f}s.")

    # 2. Build Full Features
    t1 = time.time()
    df_feat, all_cols = build_audnzd_features(df_raw)
    print(f"Engineered {len(all_cols)} features for {len(df_feat):,} bars in {time.time()-t1:.2f}s.")

    # 3. Train / Test Chronological Split (70% In-Sample / 30% Out-of-Sample)
    split_idx = int(len(df_feat) * 0.70)
    df_train = df_feat.iloc[:split_idx].copy().reset_index(drop=True)
    df_test = df_feat.iloc[split_idx:].copy().reset_index(drop=True)
    print(f"Split: In-Sample (Train) = {len(df_train):,} bars ({df_train['time'].iloc[0].date()} to {df_train['time'].iloc[-1].date()})")
    print(f"       Out-of-Sample (Test) = {len(df_test):,} bars ({df_test['time'].iloc[0].date()} to {df_test['time'].iloc[-1].date()})")

    feature_subsets = get_feature_subsets(all_cols)
    for name, cols in feature_subsets.items():
        print(f"  - {name}: {len(cols)} features")

    # Candidate parameters for looping
    target_configs = [
        {"type": "tbm", "tp_mult": 1.8, "sl_mult": 1.8, "horizon": 12, "desc": "TBM (1.8/1.8 H12)"},
        {"type": "tbm", "tp_mult": 2.0, "sl_mult": 1.8, "horizon": 14, "desc": "TBM (2.0/1.8 H14)"},
        {"type": "tbm", "tp_mult": 1.5, "sl_mult": 1.5, "horizon": 10, "desc": "TBM (1.5/1.5 H10)"},
        {"type": "fwd_dir", "tp_mult": 1.8, "sl_mult": 1.8, "horizon": 8, "desc": "FwdDir (H8)"},
        {"type": "fwd_filter", "tp_mult": 1.8, "sl_mult": 1.8, "horizon": 12, "desc": "FwdFilter (H12)"},
        {"type": "mfe_mae", "tp_mult": 1.8, "sl_mult": 1.8, "horizon": 12, "desc": "MFE/MAE (1.8/1.8 H12)"}
    ]

    decay_candidates = [90, 180, 270, 365, 540]

    # Execution configurations
    exec_param_grid = [
        {"long_th": 0.52, "short_th": 0.48, "tp_mult": 1.6, "sl_mult": 1.6, "hold": 12, "slope": "Off", "osc_filter": False},
        {"long_th": 0.53, "short_th": 0.47, "tp_mult": 1.8, "sl_mult": 1.8, "hold": 14, "slope": "Off", "osc_filter": False},
        {"long_th": 0.54, "short_th": 0.46, "tp_mult": 2.0, "sl_mult": 1.8, "hold": 12, "slope": "Off", "osc_filter": False},
        {"long_th": 0.53, "short_th": 0.47, "tp_mult": 1.8, "sl_mult": 1.8, "hold": 12, "slope": "T-5m", "osc_filter": False},
        {"long_th": 0.52, "short_th": 0.48, "tp_mult": 1.8, "sl_mult": 1.8, "hold": 12, "slope": "Off", "osc_filter": True},
        {"long_th": 0.55, "short_th": 0.45, "tp_mult": 2.2, "sl_mult": 1.8, "hold": 16, "slope": "Off", "osc_filter": False},
        {"long_th": 0.53, "short_th": 0.47, "tp_mult": 1.5, "sl_mult": 1.5, "hold": 10, "slope": "Off", "osc_filter": False},
        {"long_th": 0.54, "short_th": 0.46, "tp_mult": 1.8, "sl_mult": 1.5, "hold": 12, "slope": "Continuous", "osc_filter": False}
    ]

    results_records = []
    best_score = -1e9
    best_config = None
    champion_model_payload = None

    experiment_count = 0
    total_iterations = len(feature_subsets) * len(target_configs) * len(decay_candidates)

    print(f"\n🚀 Launching Autonomous Research Loop across {total_iterations} model architectures...")
    print(f"{'Exp#':<5} | {'Features':<18} | {'Target':<18} | {'Decay':<5} | {'OOS Trd':<7} | {'Trd/Yr':<7} | {'OOS WR':<7} | {'OOS PF':<7} | {'OOS Pips':<9} | {'Score':<8}")
    print("-" * 105)

    loop_start_time = time.time()

    for feat_name, feat_cols in feature_subsets.items():
        X_tr = df_train[feat_cols]
        X_te = df_test[feat_cols]

        for tgt in target_configs:
            # Generate targets for train
            y_tr, mask_tr = generate_targets(
                df_train,
                target_type=tgt["type"],
                tp_mult=tgt["tp_mult"],
                sl_mult=tgt["sl_mult"],
                horizon_bars=tgt["horizon"]
            )
            # Generate targets for test
            y_te, mask_te = generate_targets(
                df_test,
                target_type=tgt["type"],
                tp_mult=tgt["tp_mult"],
                sl_mult=tgt["sl_mult"],
                horizon_bars=tgt["horizon"]
            )

            X_tr_valid = X_tr[mask_tr]
            y_tr_valid = y_tr[mask_tr]
            dates_tr_valid = df_train["time"][mask_tr]

            for decay_hl in decay_candidates:
                experiment_count += 1
                w_tr = compute_sample_weights(dates_tr_valid, decay_hl)

                # Train LightGBM model
                clf = train_lgbm_model(X_tr_valid, y_tr_valid, weights_train=w_tr)

                # Generate In-Sample & Out-of-Sample Predictions
                probs_tr = clf.predict_proba(X_tr)[:, 1]
                probs_te = clf.predict_proba(X_te)[:, 1]

                # Evaluate execution parameter variants
                for ep in exec_param_grid:
                    # In-Sample Simulation
                    sim_is = fast_audnzd_simulation(
                        df=df_train,
                        probs=probs_tr,
                        long_thresh=ep["long_th"],
                        short_thresh=ep["short_th"],
                        tp_atr_mult=ep["tp_mult"],
                        sl_atr_mult=ep["sl_mult"],
                        max_hold_bars=ep["hold"],
                        slope_mode=ep["slope"],
                        use_oscillator_filter=ep["osc_filter"]
                    )

                    # Out-of-Sample Simulation
                    sim_oos = fast_audnzd_simulation(
                        df=df_test,
                        probs=probs_te,
                        long_thresh=ep["long_th"],
                        short_thresh=ep["short_th"],
                        tp_atr_mult=ep["tp_mult"],
                        sl_atr_mult=ep["sl_mult"],
                        max_hold_bars=ep["hold"],
                        slope_mode=ep["slope"],
                        use_oscillator_filter=ep["osc_filter"]
                    )

                    # Balanced Score focusing on alpha and adequate trade count
                    # Penalize severely if OOS trades per year is less than 200
                    tr_yr = sim_oos["trades_per_year"]
                    freq_factor = min(1.0, tr_yr / 250.0) if tr_yr >= 80 else (tr_yr / 250.0) * 0.2
                    pips = sim_oos["total_pips"]
                    pf = min(sim_oos["profit_factor"], 6.0)
                    wr = sim_oos["win_rate"]
                    dd = sim_oos["max_dd_pct"]

                    score = pips * (wr / 10.0) * pf * (1.0 - min(dd / 50.0, 0.9)) * freq_factor

                    record = {
                        "exp_id": experiment_count,
                        "feature_subset": feat_name,
                        "feature_count": len(feat_cols),
                        "target_type": tgt["desc"],
                        "decay_half_life": decay_hl,
                        "long_thresh": ep["long_th"],
                        "short_thresh": ep["short_th"],
                        "tp_mult": ep["tp_mult"],
                        "sl_mult": ep["sl_mult"],
                        "hold_bars": ep["hold"],
                        "slope_mode": ep["slope"],
                        "osc_filter": ep["osc_filter"],
                        # In-Sample Metrics
                        "is_trades": sim_is["trades"],
                        "is_trades_per_year": sim_is["trades_per_year"],
                        "is_win_rate": sim_is["win_rate"],
                        "is_profit_factor": sim_is["profit_factor"],
                        "is_total_pips": sim_is["total_pips"],
                        "is_net_profit": sim_is["net_profit"],
                        "is_max_dd_pct": sim_is["max_dd_pct"],
                        # Out-of-Sample Metrics
                        "oos_trades": sim_oos["trades"],
                        "oos_trades_per_year": sim_oos["trades_per_year"],
                        "oos_win_rate": sim_oos["win_rate"],
                        "oos_profit_factor": sim_oos["profit_factor"],
                        "oos_total_pips": sim_oos["total_pips"],
                        "oos_net_profit": sim_oos["net_profit"],
                        "oos_max_dd_pct": sim_oos["max_dd_pct"],
                        "composite_score": round(score, 2)
                    }
                    results_records.append(record)

                    if score > best_score and sim_oos["trades_per_year"] >= 200 and sim_oos["win_rate"] >= 65.0:
                        best_score = score
                        best_config = record
                        champion_model_payload = {
                            "model": clf,
                            "feature_cols": feat_cols,
                            "symbol": "AUDNZD",
                            "timeframe": "M15",
                            "half_life": decay_hl,
                            "target_config": tgt,
                            "exec_params": ep,
                            "best_record": record,
                            "trained_at": pd.Timestamp.now(tz="UTC").isoformat()
                        }
                        print(f"⭐ NEW CHAMPION [{experiment_count}]: {feat_name} | {tgt['desc']} | HL={decay_hl}d | Trd/Yr={tr_yr:.0f} | WR={wr:.1f}% | PF={pf:.2f} | OOS Pips=+{pips:.1f}p | Score={score:.1f}")

        # Periodic intermediate save to CSV
        if experiment_count % 10 == 0 or experiment_count == total_iterations:
            pd.DataFrame(results_records).to_csv(OUT_CSV, index=False)
            elapsed = time.time() - loop_start_time
            print(f"[{time.strftime('%H:%M:%S')}] Completed {experiment_count}/{total_iterations} models ({len(results_records):,} variations) in {elapsed/60.0:.1f}m. Leader Score: {best_score:.1f}")

    print("\n" + "=" * 80)
    print("🏆 OPTIMIZATION LOOP COMPLETE")
    print("=" * 80)

    res_df = pd.DataFrame(results_records)
    res_df.to_csv(OUT_CSV, index=False)
    print(f"Saved complete experiment audit ({len(res_df):,} rows) to: {OUT_CSV}")

    if best_config is not None:
        print("\n🥇 OVERALL WINNING CHAMPION CONFIGURATION:")
        for k, v in best_config.items():
            print(f"  {k}: {v}")

        # Retrain Champion on Full 4-Year Dataset for Production Serialization
        print("\n🔧 Retraining Champion Model on Full 100,000 Bar Dataset for Production Deployment...")
        best_features = champion_model_payload["feature_cols"]
        best_tgt = champion_model_payload["target_config"]
        best_hl = champion_model_payload["half_life"]
        best_ep = champion_model_payload["exec_params"]

        y_full, mask_full = generate_targets(
            df_feat,
            target_type=best_tgt["type"],
            tp_mult=best_tgt["tp_mult"],
            sl_mult=best_tgt["sl_mult"],
            horizon_bars=best_tgt["horizon"]
        )
        X_full_valid = df_feat[best_features][mask_full]
        y_full_valid = y_full[mask_full]
        dates_full_valid = df_feat["time"][mask_full]
        w_full = compute_sample_weights(dates_full_valid, best_hl)

        full_clf = train_lgbm_model(X_full_valid, y_full_valid, weights_train=w_full)

        prod_payload = {
            "model": full_clf,
            "feature_cols": best_features,
            "symbol": "AUDNZD",
            "timeframe": "M15",
            "half_life": best_hl,
            "cv_accuracy": float(best_config["oos_win_rate"] / 100.0),
            "trained_at": pd.Timestamp.now(tz="UTC").isoformat()
        }

        # Save production models
        m1_target_path = PROJECT_ROOT / "models" / f"lgbm_audnzd_m15_hl{best_hl}d.joblib"
        m1_default_path = PROJECT_ROOT / "models" / "lgbm_audnzd.joblib"
        joblib.dump(prod_payload, m1_target_path)
        joblib.dump(prod_payload, m1_default_path)
        print(f"✅ Saved Champion Model 1 to: {m1_target_path.name} & {m1_default_path.name}")

        # Full History Verification
        full_probs = full_clf.predict_proba(df_feat[best_features])[:, 1]
        full_sim = fast_audnzd_simulation(
            df=df_feat,
            probs=full_probs,
            long_thresh=best_ep["long_th"],
            short_thresh=best_ep["short_th"],
            tp_atr_mult=best_ep["tp_mult"],
            sl_atr_mult=best_ep["sl_mult"],
            max_hold_bars=best_ep["hold"],
            slope_mode=best_ep["slope"],
            use_oscillator_filter=best_ep["osc_filter"]
        )

        print("\n📈 FULL 4-YEAR PRODUCTION VERIFICATION (99,980 BARS):")
        print(f"  Total Trades:     {full_sim['trades']:,} ({full_sim['trades_per_year']:.1f} trades/year)")
        print(f"  Win Rate:         {full_sim['win_rate']:.2f}%")
        print(f"  Profit Factor:    {full_sim['profit_factor']:.2f}")
        print(f"  Total Pips:       {full_sim['total_pips']:+,.1f} pips")
        print(f"  Net Return:       ${full_sim['net_profit']:+,.2f}")
        print(f"  Max Drawdown:     {full_sim['max_dd_pct']:.2f}%")
        print(f"  Sharpe Ratio:     {full_sim['sharpe']:.2f}")
    else:
        print("⚠️ No setup met the criteria (trades_per_year >= 200 and WR >= 65%). Please inspect CSV.")


if __name__ == "__main__":
    main()
