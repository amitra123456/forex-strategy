"""
Retrain Upgraded EUR/USD Research Models (M1 Alpha & M3 Gate)
Integrates all latest forensic findings:
1. Causal Intraday DXY Divergence (ret_3 - (-dxy_ret_3)) directly into M1.
2. Strict 1-hour H1 candle shift (+1h) for causal higher-timeframe trend.
3. Strict 1-day lagged macro indicators (lag_days=1).
4. Magnitude-weighted loss function so M1 prioritizes decisive, profitable moves.
5. Fully populated Model 3 Gate features (anti-chase, rejection wicks, triangular flow).
6. Evaluates end-to-end on the unseen Out-of-Sample test set (Dec 2025 - Sep 2026).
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
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

from config.pairs import get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.data_loader import compute_atr
from data.triangular_features import build_triangular_features
from data.macro_data_loader import align_macro_features
from models.train_pair_ecosystem import compute_sample_weights
from analysis.simulation_engine import run_forex_simulation

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_master_dataset():
    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Base M15 Candles
    df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2. Strict Causal H1 (+1 hour shift)
    h1_path = root_dir / "data" / "historical" / "EURUSD_H1.parquet"
    if h1_path.exists():
        df_h1 = pd.read_parquet(h1_path)
        df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
        df_h1.sort_values("time", inplace=True)
        h1_c = df_h1["close"]
        df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
        df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
        df_h1["h1_ema200"] = h1_c.ewm(span=200).mean()
        df_h1["h1_ema_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
        df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
        d_h1 = h1_c.diff()
        g_h1 = d_h1.clip(lower=0).rolling(14).mean()
        l_h1 = (-d_h1.clip(upper=0)).rolling(14).mean()
        df_h1["h1_rsi14"] = 100.0 - (100.0 / (1.0 + (g_h1 / (l_h1 + 1e-10))))

        df_time = pd.DataFrame({"time": df["time"]})
        m_h1 = pd.merge_asof(df_time, df_h1[["time", "h1_ema20", "h1_ema50", "h1_ema200", "h1_ema_trend", "h1_dist_ema20", "h1_rsi14"]], on="time", direction="backward")
    else:
        m_h1 = pd.DataFrame(index=df.index)

    # 3. Synchronous M15 Triangular DXY & Cross Dynamics
    tri_df, _ = build_triangular_features(df, "EURUSD", timeframe="M15")

    # 4. Strict 1-Day Lagged Macro Features
    macro_df = align_macro_features(df, "EURUSD", lag_days=1)

    # 5. Build Comprehensive Feature Matrix
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"]
    atr = compute_atr(df, pip_mult, 14) + 1e-6
    atr96 = compute_atr(df, pip_mult, 96) + 1e-6

    feat = pd.DataFrame(index=df.index)

    # Momentum & Microstructure
    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)
    feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))

    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()
    ema200 = close.ewm(span=200).mean()
    feat["dist_ema20_atr"] = ((close - ema20) * pip_mult / atr).fillna(0.0)
    feat["dist_ema50_atr"] = ((close - ema50) * pip_mult / atr).fillna(0.0)
    feat["dist_ema200_atr"] = ((close - ema200) * pip_mult / atr).fillna(0.0)
    feat["ema_spread"] = (ema20 / (ema50 + 1e-6)) - 1.0
    feat["macro_trend_200"] = feat["dist_ema200_atr"]

    feat["atr_pct"] = ((high - low) / close).rolling(14).mean()
    feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
    feat["candle_body_ratio"] = (close - open_p).abs() / (high - low + 1e-5)
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

    feat["prior_run_3_atr"] = ((close - close.shift(3)) * pip_mult / atr).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) * pip_mult / atr).fillna(0.0)

    # Cyclical Clock Harmonics
    dt = pd.to_datetime(df["time"], utc=True)
    time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek

    # Causal H1 Structure
    feat["h1_dist_ema20_norm"] = ((close - m_h1.get("h1_ema20", close)) * pip_mult / atr).fillna(0.0)
    feat["h1_ema_trend"] = m_h1.get("h1_ema_trend", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["h1_rsi14_scaled"] = (m_h1.get("h1_rsi14", pd.Series(50.0, index=df.index)).fillna(50.0).values - 50.0) / 50.0

    # Intraday DXY & Cross Mechanics (Pure M15 Causal Alpha!)
    feat["dxy_ret_1"] = tri_df.get("dxy_ret_1", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["dxy_ret_3"] = tri_df.get("dxy_ret_3", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["dxy_ret_6"] = tri_df.get("dxy_ret_6", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["dxy_dist_ema20"] = tri_df.get("dxy_dist_ema20", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["cross_ret_3"] = tri_df.get("cross_ret_3", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["currency_relative_strength_3"] = tri_df.get("currency_relative_strength_3", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["basket_flow_divergence_3"] = tri_df.get("basket_flow_divergence_3", pd.Series(0.0, index=df.index)).fillna(0.0).values

    # Clean Causal Intraday Divergence (Replaces the leaky daily divergence)
    feat["fx_vs_dxy_div_3"] = feat["ret_3"] - (-feat["dxy_ret_3"])
    feat["fx_vs_dxy_div_6"] = feat["ret_6"] - (-feat["dxy_ret_6"])

    # 1-Day Lagged Macro Indicators
    feat["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["vix_diff_1d"] = macro_df.get("vix_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["risk_sentiment"] = macro_df.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0).values
    feat["gold_ret_1d"] = macro_df.get("gold_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0).values

    return df, feat, tri_df


def train_upgraded_models():
    print("=" * 85)
    print("🚀 RETRAINING UPGRADED EUR/USD RESEARCH MODELS WITH ALL FORENSIC FINDINGS")
    print("=" * 85)

    raw_df, feat_df, tri_df = build_master_dataset()
    n_bars = len(raw_df)
    split_idx = int(n_bars * 0.80)
    pip_mult = 10000.0

    m1_feature_cols = list(feat_df.columns)
    print(f"Total bars: {n_bars:,} | Features: {len(m1_feature_cols)}")
    print(f"Train Set: {split_idx:,} bars | Strict Holdout Test Set: {n_bars - split_idx:,} bars")

    # Target: 8-bar forward directional return
    horizon_m1 = 8
    fwd_ret = (raw_df["close"].shift(-horizon_m1) - raw_df["close"]).values
    y_m1 = (fwd_ret > 0).astype(int)

    # Magnitude-weighted exponential decay weights
    atr = compute_atr(raw_df, pip_mult, 14).values + 1e-6
    w_decay = compute_sample_weights(raw_df["time"], 365.0)
    fwd_pips = np.abs(fwd_ret) * pip_mult
    mag_weight = np.clip(fwd_pips / atr, 0.5, 3.0)
    w_total = w_decay * mag_weight

    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon_m1)) & ~np.isnan(fwd_ret)

    X_m1_tr = feat_df[m1_feature_cols].iloc[train_mask]
    y_m1_tr = y_m1[train_mask]
    w_m1_tr = w_total[train_mask]

    X_m1_te = feat_df[m1_feature_cols].iloc[test_mask]
    y_m1_te = y_m1[test_mask]

    # Fit Upgraded Model 1
    dtrain_m1 = lgb.Dataset(X_m1_tr, label=y_m1_tr, weight=w_m1_tr)
    params_m1 = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "num_leaves": 36,
        "max_depth": 6,
        "min_child_samples": 35,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 4,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m1 = lgb.train(params_m1, dtrain_m1, num_boost_round=220)

    p_m1_te = booster_m1.predict(X_m1_te)
    m1_auc = roc_auc_score(y_m1_te, p_m1_te)
    hc_mask = (p_m1_te >= 0.53) | (p_m1_te <= 0.47)
    hc_acc = accuracy_score(y_m1_te[hc_mask], (p_m1_te[hc_mask] >= 0.50).astype(int)) if np.sum(hc_mask) > 0 else 0.5
    print(f"\n📊 Model 1 Out-of-Sample Performance (Strict Causal):")
    print(f"   OOS AUC: {m1_auc:.4f} | Accuracy (P>=0.53 or <=0.47): {hc_acc*100:.2f}% (Coverage: {np.mean(hc_mask)*100:.1f}%)")

    # Generate full dataset M1 predictions
    p_m1_all = booster_m1.predict(feat_df[m1_feature_cols])

    # --------------------------------------------------------------------------
    # 2. RETRAIN MODEL 3 CONFLUENCE GATE WITH COMPLETE FEATURES
    # --------------------------------------------------------------------------
    print("\nGenerating Triple-Barrier Episodes for Model 3 Gate...")
    db_p = get_pair_parameters("EURUSD")
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    close_arr = raw_df["close"].values
    high_arr = raw_df["high"].values
    low_arr = raw_df["low"].values
    atr_arr = atr

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(100, split_idx - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.53: d = 1
        elif p <= 0.47: d = -1
        else: continue

        c_atr = max(atr_arr[i], 3.5) / pip_mult
        entry_p = close_arr[i]
        sl_d = ((sl_atr_mult * c_atr * pip_mult) + sl_buffer) / pip_mult
        tp_d = (tp_atr_mult * c_atr)

        sl_p = entry_p - sl_d if d == 1 else entry_p + sl_d
        tp_p = entry_p + tp_d if d == 1 else entry_p - tp_d

        win = 0
        hit = False
        for h in range(1, horizon_m3 + 1):
            bh, bl = high_arr[i + h], low_arr[i + h]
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

    print(f"Generated {len(trade_lbls):,} training episodes (Base M1 Win Rate: {np.mean(trade_lbls)*100:.1f}%)")

    # Build M3 Features for Trade Episodes
    t_idx = np.array(trade_idx)
    dirs = np.array(trade_dirs)

    df_m3 = pd.DataFrame(index=t_idx)
    df_m3["primary_prob"] = p_m1_all[t_idx]
    df_m3["conviction_strength"] = np.abs(p_m1_all[t_idx] - 0.50) * 2.0
    df_m3["trade_direction"] = dirs

    # Anti-chase normalized extensions aligned with trade direction
    c_close = close_arr[t_idx]
    c_atr = atr_arr[t_idx] / pip_mult
    ema20_val = raw_df["close"].ewm(span=20).mean().values[t_idx]
    ema50_val = raw_df["close"].ewm(span=50).mean().values[t_idx]
    ema200_val = raw_df["close"].ewm(span=200).mean().values[t_idx]

    df_m3["directional_stretch_ema20"] = ((c_close - ema20_val) / c_atr) * dirs
    df_m3["directional_stretch_ema50"] = ((c_close - ema50_val) / c_atr) * dirs
    df_m3["directional_stretch_ema200"] = ((c_close - ema200_val) / c_atr) * dirs
    df_m3["prior_run_3_with_dir"] = ((close_arr[t_idx] - close_arr[t_idx - 3]) / c_atr) * dirs
    df_m3["prior_run_6_with_dir"] = ((close_arr[t_idx] - close_arr[t_idx - 6]) / c_atr) * dirs

    # Intraday DXY & Cross Tailwinds
    dxy_r3 = tri_df["dxy_ret_3"].values[t_idx]
    cross_r3 = tri_df["cross_ret_3"].values[t_idx]
    df_m3["dxy_tailwind"] = dirs * (-dxy_r3)
    df_m3["cross_tailwind"] = dirs * cross_r3
    df_m3["currency_relative_strength_3"] = tri_df["currency_relative_strength_3"].values[t_idx] * dirs
    df_m3["basket_flow_divergence_3"] = tri_df["basket_flow_divergence_3"].values[t_idx] * dirs

    # Volatility & Wicks
    c_open = raw_df["open"].values[t_idx]
    rng = np.maximum(high_arr[t_idx] - low_arr[t_idx], 1e-5)
    sup_wick = np.where(dirs == 1, (np.minimum(c_close, c_open) - low_arr[t_idx]) / rng, (high_arr[t_idx] - np.maximum(c_close, c_open)) / rng)
    opp_wick = np.where(dirs == 1, (high_arr[t_idx] - np.maximum(c_close, c_open)) / rng, (np.minimum(c_close, c_open) - low_arr[t_idx]) / rng)
    df_m3["supportive_wick_ratio"] = sup_wick
    df_m3["opposing_wick_ratio"] = opp_wick
    df_m3["bar_range_vs_atr"] = (rng * pip_mult) / (c_atr * pip_mult)

    # Macro tailwinds (lag_days=1)
    df_m3["yield_tailwind"] = dirs * (-feat_df["us10y_diff_1d"].values[t_idx])
    df_m3["sentiment_tailwind"] = dirs * feat_df["risk_sentiment"].values[t_idx]
    df_m3["vix_shock_magnitude"] = np.abs(feat_df["vix_diff_1d"].values[t_idx])

    m3_cols = list(df_m3.columns)
    print(f"M3 Feature Universe: {len(m3_cols)} orthogonal features")

    dtrain_m3 = lgb.Dataset(df_m3[m3_cols], label=np.array(trade_lbls))
    params_m3 = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 20,
        "max_depth": 5,
        "min_child_samples": 40,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 4,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m3 = lgb.train(params_m3, dtrain_m3, num_boost_round=150)

    # 3. SAVE RESEARCH ARTIFACTS
    m1_payload = {
        "model": booster_m1,
        "feature_cols": m1_feature_cols,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "timeframe_tag": "15min",
        "best_half_life": 365,
        "architecture_version": "v3_upgraded_causal_m1",
        "trained_bars": int(np.sum(train_mask)),
        "high_conviction_acc": hc_acc * 100.0,
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m3_payload = {
        "model": booster_m3,
        "feature_cols": m3_cols,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "architecture_version": "v3_upgraded_causal_m3",
        "trained_bars": len(trade_lbls),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }

    joblib.dump(m1_payload, MODELS_DIR / "lgbm_m1_eurusd_research.joblib")
    joblib.dump(m3_payload, MODELS_DIR / "lgbm_model3_eurusd_research.joblib")
    joblib.dump(m1_payload, RESEARCH_MODELS_DIR / "lgbm_m1_eurusd_research.joblib")
    joblib.dump(m3_payload, RESEARCH_MODELS_DIR / "lgbm_model3_eurusd_research.joblib")
    print("\n✅ Saved newly retrained artifacts to models/ and research/models/")

    # --------------------------------------------------------------------------
    # 4. END-TO-END STRICT OUT-OF-SAMPLE BACKTEST (1 FULL CALENDAR YEAR)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 85)
    print("📈 EVALUATING NEWLY RETRAINED RESEARCH MODELS ON UNSEEN TEST SET")
    print("=" * 85)

    df_test_candles = raw_df.iloc[split_idx:].copy().reset_index(drop=True)
    from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities

    p_m1_sim = compute_research_m1_probabilities(df_test_candles, "EURUSD", "lgbm_m1_eurusd_research.joblib", timeframe="M15")
    p_m3_l = compute_research_m3_probabilities(df_test_candles, "EURUSD", "lgbm_model3_eurusd_research.joblib", p_m1_sim, direction=1, timeframe="M15")
    p_m3_s = compute_research_m3_probabilities(df_test_candles, "EURUSD", "lgbm_model3_eurusd_research.joblib", p_m1_sim, direction=-1, timeframe="M15")

    for th in [0.55, 0.60, 0.65, 0.68, 0.70]:
        trades, equity, metrics = run_forex_simulation(
            df=df_test_candles,
            symbol="EURUSD",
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
            ml_probs_custom=p_m1_sim,
            m3_probs_long=p_m3_l,
            m3_probs_short=p_m3_s,
            model3_threshold=th,
            use_model3_gate=True,
            enable_rolling_alpha_exit=True,
            enable_rolling_grace_10m=True,
            capital=10000.0,
            lot_size=0.20
        )
        n_tr = metrics.get('trades', 0)
        wr = metrics.get('win_rate_pct', 0.0)
        pf = metrics.get('profit_factor', 0.0)
        pips = metrics.get('total_pips', 0.0)
        dd = metrics.get('max_dd_pct', 0.0)
        print(f"M3 Cutoff >= {th:.2f}: Trades={n_tr:3d} | Win Rate={wr:5.2f}% | PF={pf:4.2f} | Net Pips={pips:+7.1f}p | Max DD={dd:5.2f}%")


if __name__ == "__main__":
    train_upgraded_models()
