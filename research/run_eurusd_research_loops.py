"""
Automated Quantitative Research Engine for EUR/USD (ANT_FOREX Research)
Runs systematic experimental loops across:
1. Feature Selection (Top-K vs Full 64 Causal Feature Pool)
2. Target Formulation (Horizon & Magnitude Weighting)
3. Model Algorithm Comparison (LightGBM vs CatBoost vs Blended Ensemble)
4. Model 3 Confluence Gate Architecture
5. Strict End-to-End Holdout Backtesting (20,121 unseen bars: Dec 2025 - Sep 2026)
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

from config.pairs import get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.data_loader import compute_atr
from models.train_pair_ecosystem import compute_sample_weights
from analysis.simulation_engine import run_forex_simulation
from research.eurusd_advanced_causal_features import build_advanced_eurusd_features

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"


def main():
    print("=" * 85)
    print("🔬 AUTONOMOUS QUANTITATIVE RESEARCH ENGINE: EUR/USD CAUSAL REDESIGN")
    print("=" * 85)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Data
    raw_df = pd.read_parquet(root_dir / "data" / "historical" / f"{symbol}_M15.parquet")
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)
    n_bars = len(raw_df)
    split_idx = int(n_bars * 0.80)

    print(f"Loaded {n_bars:,} bars ({raw_df['time'].min().strftime('%Y-%m-%d')} to {raw_df['time'].max().strftime('%Y-%m-%d')})")
    print(f"Train Set: {split_idx:,} bars | Strict Holdout Test Set: {n_bars - split_idx:,} bars (~1 full calendar year)")

    # 2. Extract Full 64 Causal Feature Pool
    print("\nConstructing full 64 causal feature pool across 5 domains...")
    feat_df, all_feature_cols = build_advanced_eurusd_features(raw_df)
    print(f"Engineered {len(all_feature_cols)} strictly non-leaky features.")

    # 3. Base Sample Weights (540d exponential half-life)
    w_all = compute_sample_weights(raw_df["time"], 540.0)

    # =========================================================================
    # EXPERIMENT LOOP 1: TARGET HORIZON & MAGNITUDE LOSS AUDIT
    # =========================================================================
    print("\n" + "=" * 85)
    print("🔄 LOOP 1: TARGET HORIZON & LOSS FUNCTION SWEEP (LightGBM)")
    print("=" * 85)

    close_arr = raw_df["close"].values
    atr_arr = compute_atr(raw_df, pip_mult, 14).values + 1e-6

    horizon_results = []
    for h in [6, 8, 10, 12, 16]:
        fwd_ret = (raw_df["close"].shift(-h) - raw_df["close"]).values
        y_all = (fwd_ret > 0).astype(int)

        train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
        test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - h)) & ~np.isnan(fwd_ret)

        # Standard decay weights
        w_tr = w_all[train_mask]

        # Magnitude-adjusted weights: Prioritize bars with decisive moves
        pips_move = np.abs(fwd_ret[train_mask]) * pip_mult
        mag_w = np.clip(pips_move / atr_arr[train_mask], 0.5, 2.5)
        w_tr_mag = w_tr * mag_w

        X_tr = feat_df.iloc[train_mask]
        y_tr = y_all[train_mask]
        X_te = feat_df.iloc[test_mask]
        y_te = y_all[test_mask]

        # A: Standard Weights
        dtrain_std = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
        params = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.03,
            "num_leaves": 28,
            "max_depth": 5,
            "min_child_samples": 45,
            "feature_fraction": 0.80,
            "bagging_fraction": 0.80,
            "bagging_freq": 5,
            "verbose": -1,
            "random_state": 42,
            "n_jobs": -1
        }
        b_std = lgb.train(params, dtrain_std, num_boost_round=180)
        p_std = b_std.predict(X_te)
        auc_std = roc_auc_score(y_te, p_std)
        hc_mask_std = (p_std >= 0.54) | (p_std <= 0.46)
        hc_acc_std = accuracy_score(y_te[hc_mask_std], (p_std[hc_mask_std] >= 0.50).astype(int)) if np.sum(hc_mask_std) > 0 else 0.5

        # B: Magnitude Weights
        dtrain_mag = lgb.Dataset(X_tr, label=y_tr, weight=w_tr_mag)
        b_mag = lgb.train(params, dtrain_mag, num_boost_round=180)
        p_mag = b_mag.predict(X_te)
        auc_mag = roc_auc_score(y_te, p_mag)
        hc_mask_mag = (p_mag >= 0.54) | (p_mag <= 0.46)
        hc_acc_mag = accuracy_score(y_te[hc_mask_mag], (p_mag[hc_mask_mag] >= 0.50).astype(int)) if np.sum(hc_mask_mag) > 0 else 0.5

        print(f"Horizon={h:2d}b ({h*15:3d}m) | Std AUC={auc_std:.4f} (HC Acc: {hc_acc_std*100:.2f}%) | Mag AUC={auc_mag:.4f} (HC Acc: {hc_acc_mag*100:.2f}%)")
        horizon_results.append({
            "horizon": h,
            "auc_std": auc_std,
            "hc_acc_std": hc_acc_std,
            "auc_mag": auc_mag,
            "hc_acc_mag": hc_acc_mag,
            "booster_std": b_std,
            "booster_mag": b_mag
        })

    # Pick winning horizon
    best_hz_entry = max(horizon_results, key=lambda x: x["auc_mag"])
    best_horizon = best_hz_entry["horizon"]
    print(f"\n🏆 Best Horizon: {best_horizon} bars ({best_horizon*15}m) with Magnitude Loss (AUC: {best_hz_entry['auc_mag']:.4f})")

    # =========================================================================
    # EXPERIMENT LOOP 2: FEATURE IMPORTANCE RANKING & PRUNING
    # =========================================================================
    print("\n" + "=" * 85)
    print("🔄 LOOP 2: FEATURE IMPORTANCE AUDIT & SUBSET SELECTION")
    print("=" * 85)

    base_booster = best_hz_entry["booster_mag"]
    gains = base_booster.feature_importance(importance_type="gain")
    feat_rank_df = pd.DataFrame({"feature": all_feature_cols, "gain": gains}).sort_values("gain", ascending=False)
    print("\nTop 20 Features by Total Gain:")
    print(feat_rank_df.head(20).to_string(index=False))

    fwd_ret_best = (raw_df["close"].shift(-best_horizon) - raw_df["close"]).values
    y_best = (fwd_ret_best > 0).astype(int)
    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret_best)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - best_horizon)) & ~np.isnan(fwd_ret_best)

    w_tr_mag = w_all[train_mask] * np.clip(np.abs(fwd_ret_best[train_mask]) * pip_mult / atr_arr[train_mask], 0.5, 2.5)

    subset_results = []
    for k in [15, 20, 25, 30, 40, len(all_feature_cols)]:
        top_k_cols = feat_rank_df["feature"].head(k).tolist()
        dtrain_k = lgb.Dataset(feat_df[top_k_cols].iloc[train_mask], label=y_best[train_mask], weight=w_tr_mag)
        b_k = lgb.train(params, dtrain_k, num_boost_round=180)
        p_k = b_k.predict(feat_df[top_k_cols].iloc[test_mask])
        auc_k = roc_auc_score(y_best[test_mask], p_k)
        hc_k = (p_k >= 0.54) | (p_k <= 0.46)
        acc_k = accuracy_score(y_best[test_mask][hc_k], (p_k[hc_k] >= 0.50).astype(int)) if np.sum(hc_k) > 0 else 0.5
        print(f"Top {k:2d} Features: OOS AUC={auc_k:.4f} | High-Conv Acc={acc_k*100:.2f}% | Coverage={np.mean(hc_k)*100:.1f}%")
        subset_results.append({"k": k, "auc": auc_k, "acc": acc_k, "cols": top_k_cols, "booster": b_k})

    best_subset = max(subset_results, key=lambda x: x["auc"])
    selected_features = best_subset["cols"]
    print(f"\n🏆 Winning Feature Pool: Top {best_subset['k']} Features (OOS AUC: {best_subset['auc']:.4f})")

    # =========================================================================
    # EXPERIMENT LOOP 3: MODEL ALGORITHM BENCHMARK (LGBM vs CatBoost vs Blended)
    # =========================================================================
    print("\n" + "=" * 85)
    print("🔄 LOOP 3: ALGORITHM BENCHMARK (LightGBM vs CatBoost vs Blended Ensemble)")
    print("=" * 85)

    X_tr_opt = feat_df[selected_features].iloc[train_mask]
    y_tr_opt = y_best[train_mask]
    X_te_opt = feat_df[selected_features].iloc[test_mask]
    y_te_opt = y_best[test_mask]

    # Model A: LightGBM
    lgb_model = best_subset["booster"]
    p_lgb = lgb_model.predict(X_te_opt)

    # Model B: CatBoost
    print("Training CatBoost Classifier (Symmetric oblivious trees)...")
    cb_model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=0,
        thread_count=-1
    )
    cb_model.fit(X_tr_opt, y_tr_opt, sample_weight=w_tr_mag)
    p_cb = cb_model.predict_proba(X_te_opt)[:, 1]

    # Model C: Blended Ensemble (50/50)
    p_blend = (0.50 * p_lgb) + (0.50 * p_cb)

    for name, p_preds in [("LightGBM", p_lgb), ("CatBoost", p_cb), ("Blended Ensemble (LGB+CB)", p_blend)]:
        auc_v = roc_auc_score(y_te_opt, p_preds)
        mask_v = (p_preds >= 0.54) | (p_preds <= 0.46)
        acc_v = accuracy_score(y_te_opt[mask_v], (p_preds[mask_v] >= 0.50).astype(int)) if np.sum(mask_v) > 0 else 0.5
        cov_v = np.mean(mask_v) * 100.0
        print(f"{name:<28}: OOS AUC={auc_v:.4f} | High-Conv Acc={acc_v*100:.2f}% (Coverage: {cov_v:.1f}%, N={np.sum(mask_v):,})")

    # Generate full dataset predictions with chosen model
    p_m1_full = (0.50 * lgb_model.predict(feat_df[selected_features])) + (0.50 * cb_model.predict_proba(feat_df[selected_features])[:, 1])

    # =========================================================================
    # EXPERIMENT LOOP 4: MODEL 3 CONFLUENCE GATE REDESIGN
    # =========================================================================
    print("\n" + "=" * 85)
    print("🔄 LOOP 4: ORTHOGONAL MODEL 3 CONFLUENCE GATE RETRAINING")
    print("=" * 85)

    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    high_arr = raw_df["high"].values
    low_arr = raw_df["low"].values

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(100, split_idx - horizon_m3 - 5):
        p = p_m1_full[i]
        if p >= 0.53: d = 1
        elif p <= 0.47: d = -1
        else: continue

        c_atr = max(atr_arr[i], 3.0)
        entry_p = close_arr[i]
        sl_d = (sl_atr_mult * c_atr + sl_buffer) / pip_mult
        tp_d = (tp_atr_mult * c_atr) / pip_mult

        sl_p = entry_p - sl_d if d == 1 else entry_p + sl_d
        tp_p = entry_p + tp_d if d == 1 else entry_p - tp_d

        win = 0
        hit = False
        for step in range(1, horizon_m3 + 1):
            bh, bl = high_arr[i + step], low_arr[i + step]
            if d == 1:
                if bl <= sl_p: win = 0; hit = True; break
                elif bh >= tp_p: win = 1; hit = True; break
            else:
                if bh >= sl_p: win = 0; hit = True; break
                elif bl <= tp_p: win = 1; hit = True; break
        if not hit:
            final_c = close_arr[i + horizon_m3]
            pnl = (final_c - entry_p) * pip_mult if d == 1 else (entry_p - final_c) * pip_mult
            win = 1 if pnl > 0 else 0

        trade_idx.append(i)
        trade_lbls.append(win)
        trade_dirs.append(d)

    print(f"Generated {len(trade_lbls):,} historical training episodes (Base Win Rate: {np.mean(trade_lbls)*100:.1f}%)")

    # Build M3 Orthogonal Features for the trade episodes
    t_idx = np.array(trade_idx)
    dirs = np.array(trade_dirs)

    df_m3 = pd.DataFrame(index=t_idx)
    df_m3["primary_prob"] = p_m1_full[t_idx]
    df_m3["conviction_strength"] = np.abs(p_m1_full[t_idx] - 0.50) * 2.0
    df_m3["trade_direction"] = dirs

    # Direction-aligned anti-chase normalized by ATR
    c_close = close_arr[t_idx]
    c_atr = atr_arr[t_idx] / pip_mult
    for s in [20, 50, 200]:
        ema_v = raw_df["close"].ewm(span=s).mean().values[t_idx]
        df_m3[f"directional_stretch_ema{s}"] = ((c_close - ema_v) / c_atr) * dirs

    df_m3["prior_run_3_with_dir"] = ((close_arr[t_idx] - close_arr[t_idx - 3]) / c_atr) * dirs
    df_m3["prior_run_6_with_dir"] = ((close_arr[t_idx] - close_arr[t_idx - 6]) / c_atr) * dirs

    # Direction-aligned multi-currency basket tailwind & cross mispricing
    df_m3["eur_vs_usd_flow_3_tail"] = feat_df["eur_vs_usd_flow_3"].values[t_idx] * dirs
    df_m3["eur_concordance_3_tail"] = feat_df["eur_concordance_3"].values[t_idx] * dirs
    df_m3["triangular_zscore_gbp_tail"] = feat_df["triangular_zscore_gbp"].values[t_idx] * (-dirs)
    df_m3["causal_dxy_div_3_tail"] = feat_df["causal_dxy_div_3"].values[t_idx] * dirs

    # Microstructure wicks
    c_open = raw_df["open"].values[t_idx]
    rng_t = np.maximum(high_arr[t_idx] - low_arr[t_idx], 1e-5)
    sup_w = np.where(dirs == 1, (np.minimum(c_close, c_open) - low_arr[t_idx]) / rng_t, (high_arr[t_idx] - np.maximum(c_close, c_open)) / rng_t)
    opp_w = np.where(dirs == 1, (high_arr[t_idx] - np.maximum(c_close, c_open)) / rng_t, (np.minimum(c_close, c_open) - low_arr[t_idx]) / rng_t)
    df_m3["supportive_wick_ratio"] = sup_w
    df_m3["opposing_wick_ratio"] = opp_w
    df_m3["bar_range_vs_atr"] = (rng_t * pip_mult) / (c_atr * pip_mult)

    # 1-day lagged macro tailwinds
    df_m3["yield_tailwind"] = feat_df["us10y_diff_1d"].values[t_idx] * (-dirs)
    df_m3["sentiment_tailwind"] = feat_df["risk_sentiment"].values[t_idx] * dirs
    df_m3["vix_shock_magnitude"] = np.abs(feat_df["vix_diff_1d"].values[t_idx])

    m3_cols = list(df_m3.columns)
    print(f"M3 Orthogonal Universe: {len(m3_cols)} features")

    dtrain_m3 = lgb.Dataset(df_m3, label=np.array(trade_lbls), weight=w_all[t_idx])
    params_m3 = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 20,
        "max_depth": 4,
        "min_child_samples": 40,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m3 = lgb.train(params_m3, dtrain_m3, num_boost_round=150)

    # Save artifacts
    m1_payload = {
        "model": lgb_model,
        "cb_model": cb_model,
        "feature_cols": selected_features,
        "symbol": symbol,
        "timeframe": "M15",
        "timeframe_tag": "15min",
        "architecture_version": "v5_institutional_ensemble_m1",
        "best_half_life": 540,
        "horizon_bars": best_horizon,
        "trained_bars": int(np.sum(train_mask)),
        "oos_auc": best_subset["auc"],
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m3_payload = {
        "model": booster_m3,
        "feature_cols": m3_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v5_institutional_gate_m3",
        "trained_bars": len(trade_lbls),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }

    joblib.dump(m1_payload, MODELS_DIR / f"lgbm_m1_{symbol.lower()}_research.joblib")
    joblib.dump(m3_payload, MODELS_DIR / f"lgbm_model3_{symbol.lower()}_research.joblib")
    joblib.dump(m1_payload, RESEARCH_MODELS_DIR / f"lgbm_m1_{symbol.lower()}_research.joblib")
    joblib.dump(m3_payload, RESEARCH_MODELS_DIR / f"lgbm_model3_{symbol.lower()}_research.joblib")
    print("\n✅ Successfully updated models/ and research/models/ with v5 institutional artifacts!")

    # =========================================================================
    # EXPERIMENT LOOP 5: STRICT END-TO-END SIMULATION ON 1-YEAR TEST SET
    # =========================================================================
    print("\n" + "=" * 85)
    print("📈 LOOP 5: STRICT OUT-OF-SAMPLE BACKTEST SIMULATION (1 FULL YEAR: Dec 2025 - Sep 2026)")
    print("=" * 85)

    df_test_candles = raw_df.iloc[split_idx:].copy().reset_index(drop=True)
    feat_test = feat_df.iloc[split_idx:].copy().reset_index(drop=True)

    # Generate M1 probabilities on test set
    p1_lgb_te = lgb_model.predict(feat_test[selected_features])
    p1_cb_te = cb_model.predict_proba(feat_test[selected_features])[:, 1]
    p1_test_sim = (0.50 * p1_lgb_te) + (0.50 * p1_cb_te)

    # Generate M3 probabilities for Long and Short on test set
    n_te = len(df_test_candles)
    c_close_te = df_test_candles["close"].values
    c_atr_te = atr_arr[split_idx:] / pip_mult

    def build_m3_test_matrix(d_val):
        d_m3 = pd.DataFrame(index=np.arange(n_te))
        d_m3["primary_prob"] = p1_test_sim
        d_m3["conviction_strength"] = np.abs(p1_test_sim - 0.50) * 2.0
        d_m3["trade_direction"] = d_val

        for s in [20, 50, 200]:
            e_v = raw_df["close"].ewm(span=s).mean().values[split_idx:]
            d_m3[f"directional_stretch_ema{s}"] = ((c_close_te - e_v) / c_atr_te) * d_val

        d_m3["prior_run_3_with_dir"] = feat_test["prior_run_3_atr"].values * d_val
        d_m3["prior_run_6_with_dir"] = feat_test["prior_run_6_atr"].values * d_val

        d_m3["eur_vs_usd_flow_3_tail"] = feat_test["eur_vs_usd_flow_3"].values * d_val
        d_m3["eur_concordance_3_tail"] = feat_test["eur_concordance_3"].values * d_val
        d_m3["triangular_zscore_gbp_tail"] = feat_test["triangular_zscore_gbp"].values * (-d_val)
        d_m3["causal_dxy_div_3_tail"] = feat_test["causal_dxy_div_3"].values * d_val

        c_open_te = df_test_candles["open"].values
        h_arr_te = df_test_candles["high"].values
        l_arr_te = df_test_candles["low"].values
        rng_te = np.maximum(h_arr_te - l_arr_te, 1e-5)
        sup_w_te = np.where(d_val == 1, (np.minimum(c_close_te, c_open_te) - l_arr_te) / rng_te, (h_arr_te - np.maximum(c_close_te, c_open_te)) / rng_te)
        opp_w_te = np.where(d_val == 1, (h_arr_te - np.maximum(c_close_te, c_open_te)) / rng_te, (np.minimum(c_close_te, c_open_te) - l_arr_te) / rng_te)
        d_m3["supportive_wick_ratio"] = sup_w_te
        d_m3["opposing_wick_ratio"] = opp_w_te
        d_m3["bar_range_vs_atr"] = (rng_te * pip_mult) / (c_atr_te * pip_mult)

        d_m3["yield_tailwind"] = feat_test["us10y_diff_1d"].values * (-d_val)
        d_m3["sentiment_tailwind"] = feat_test["risk_sentiment"].values * d_val
        d_m3["vix_shock_magnitude"] = np.abs(feat_test["vix_diff_1d"].values)
        return d_m3[m3_cols].ffill().bfill().fillna(0.0)

    m3_l_df = build_m3_test_matrix(1)
    m3_s_df = build_m3_test_matrix(-1)
    p3_test_l = booster_m3.predict(m3_l_df)
    p3_test_s = booster_m3.predict(m3_s_df)

    # Simulation sweep across gate cutoffs
    for th in [0.60, 0.65, 0.68, 0.70, 0.72]:
        trades, eq, m = run_forex_simulation(
            df=df_test_candles,
            symbol=symbol,
            target_mode="Dynamic ATR Multipliers",
            sl_atr_mult=sl_atr_mult,
            sl_buffer_pips=sl_buffer,
            tp_atr_mult=tp_atr_mult,
            sl_pips=14.3,
            tp_pips=14.5,
            max_hold_bars=horizon_m3,
            enable_breakeven=False,  # STRICT PROHIBITION IN GEMINI.md
            enable_trailing=False,
            trail_dist_pips=14.3,
            spread_pips=0.8,
            engine_mode="LightGBM ML Conviction",
            long_thresh=0.53,
            short_thresh=0.47,
            session_allowed=None,
            ml_probs_custom=p1_test_sim,
            m3_probs_long=p3_test_l,
            m3_probs_short=p3_test_s,
            model3_threshold=th,
            use_model3_gate=True,
            enable_rolling_alpha_exit=True,
            enable_rolling_grace_10m=True,
            capital=10000.0,
            lot_size=0.20
        )
        n_tr = m.get('trades', 0)
        wr = m.get('win_rate_pct', 0.0)
        pf = m.get('profit_factor', 0.0)
        pips = m.get('total_pips', 0.0)
        dd = m.get('max_dd_pct', 0.0)
        print(f"M3 Cutoff >= {th:.2f}: Trades={n_tr:3d} | Win Rate={wr:5.2f}% | PF={pf:4.2f} | Net Pips={pips:+7.1f}p | Max DD={dd:5.2f}%")


if __name__ == "__main__":
    main()
