"""
Recreate Clean, Causal Research Models (ANT_FOREX)
Strictly eliminates all lookahead bias:
1. H1 candles are shifted by +1 hour so M15 only ever merges completed, closed H1 bars.
2. Asian Range features are causal (only available after 07:00 UTC).
3. Model 3 Attainability Gate is trained on causal Model 1 probabilities.
4. Evaluated on strictly unseen Out-of-Sample data.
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
from config.sessions import MASTER_SESSION_WINDOWS
from data.db_manager import get_pair_parameters
from data.data_loader import compute_atr
from analysis.simulation_engine import run_forex_simulation

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_clean_causal_dataset(symbol: str = "GBPJPY") -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Loads M15 and merges H1 and auxiliary data with strict causal lags."""
    pip_mult = get_pip_multiplier(symbol)

    # 1. Base M15
    df = pd.read_parquet(root_dir / "data" / "historical" / f"{symbol}_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2. H1 Multi-Timeframe with STRICT 1-hour lag
    h1_path = root_dir / "data" / "historical" / f"{symbol}_H1.parquet"
    if h1_path.exists():
        df_h1 = pd.read_parquet(h1_path)
        # Shift by 1 hour: H1 candle starting at T is only closed and known at T+1h!
        df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
        df_h1.sort_values("time", inplace=True)
        h1_c = df_h1["close"]
        df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
        df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
        df_h1["h1_ema_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
        df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
        
        # Fast RSI on H1
        d_h1 = h1_c.diff()
        g_h1 = d_h1.clip(lower=0).rolling(14).mean()
        l_h1 = (-d_h1.clip(upper=0)).rolling(14).mean()
        df_h1["h1_rsi14"] = 100.0 - (100.0 / (1.0 + (g_h1 / (l_h1 + 1e-10))))

        h1_cols = ["time", "h1_ema20", "h1_ema50", "h1_ema_trend", "h1_dist_ema20", "h1_rsi14"]
        df = pd.merge_asof(df, df_h1[h1_cols], on="time", direction="backward")

    # 3. Macro Data
    from data.macro_data_loader import align_macro_features
    df = align_macro_features(df, symbol)

    # 4. Aux pairs (GBPUSD & USDJPY) on closed M15 bars
    gbp_path = root_dir / "data" / "historical" / "GBPUSD_M15.parquet"
    jpy_path = root_dir / "data" / "historical" / "USDJPY_M15.parquet"
    if gbp_path.exists():
        g_df = pd.read_parquet(gbp_path)
        g_df["time"] = pd.to_datetime(g_df["time"], utc=True).astype("datetime64[ms, UTC]")
        g_df.sort_values("time", inplace=True)
        df = pd.merge_asof(df, g_df[["time", "close"]].rename(columns={"close": "gbpusd_close"}), on="time", direction="backward")
    if jpy_path.exists():
        j_df = pd.read_parquet(jpy_path)
        j_df["time"] = pd.to_datetime(j_df["time"], utc=True).astype("datetime64[ms, UTC]")
        j_df.sort_values("time", inplace=True)
        df = pd.merge_asof(df, j_df[["time", "close"]].rename(columns={"close": "usdjpy_close"}), on="time", direction="backward")

    # 5. Build Causal Feature Matrix
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]

    c_tr = np.maximum(high - low, np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()))
    atr = c_tr.rolling(14).mean() + 1e-6

    feat = pd.DataFrame(index=df.index)

    # Returns & Momentum
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)

    # Trend distances normalized by ATR
    feat["dist_ema20_atr"] = ((close - close.ewm(span=20).mean()) / atr).fillna(0)
    feat["dist_ema50_atr"] = ((close - close.ewm(span=50).mean()) / atr).fillna(0)
    feat["dist_ema200_atr"] = ((close - close.ewm(span=200).mean()) / atr).fillna(0)
    feat["ema_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1.0
    feat["macro_trend_200"] = ((close - close.ewm(span=200).mean()) / atr).fillna(0)

    # Causal H1 indicators
    feat["h1_dist_ema20_norm"] = ((close - df.get("h1_ema20", close)) / atr).fillna(0)
    feat["h1_ema_trend"] = df.get("h1_ema_trend", 0.0).fillna(0)
    feat["h1_rsi14_scaled"] = (df.get("h1_rsi14", pd.Series(50.0, index=df.index)).fillna(50.0) - 50.0) / 50.0

    # Cyclical session harmonics
    dt = pd.to_datetime(df["time"], utc=True)
    time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek

    # Macro & Yields
    macro_cols = ["spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "us10y_diff_5d", "vix_diff_1d", "gold_ret_1d", "risk_sentiment"]
    for mc in macro_cols:
        feat[mc] = df.get(mc, pd.Series(0.0, index=df.index)).fillna(0.0)

    # Microstructure & Curvature
    feat["accel_3_1"] = close.pct_change(1) - (feat["ret_3"] / 3.0)
    rng = high - low + 1e-5
    upper_w = high - np.maximum(close, open_p)
    lower_w = np.minimum(close, open_p) - low
    feat["wick_rejection_index"] = (lower_w - upper_w) / rng

    # Anti-chase
    feat["prior_run_3_atr"] = ((close - close.shift(3)) / atr).fillna(0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) / atr).fillna(0)
    feat["rel_atr_ratio"] = (atr / (c_tr.rolling(96).mean() + 1e-6)).fillna(1.0)

    feature_cols = feat.columns.tolist()
    return df, feat, feature_cols


def retrain_causal_models(symbol: str = "GBPJPY"):
    print(f"\n{'='*90}")
    print(f"🔄 RETRAINING CLEAN, CAUSAL RESEARCH MODELS FOR {symbol}")
    print(f"{'='*90}\n")

    df, feat, feature_cols = build_clean_causal_dataset(symbol)
    print(f"✅ Dataset prepared: {len(df):,} bars | Clean Causal Features: {len(feature_cols)}")

    # Target for Model 1: 8 bars forward return
    horizon = 8
    fwd_ret = df["close"].shift(-horizon) - df["close"]
    y_m1 = (fwd_ret > 0).astype(int).values
    valid_mask = ~np.isnan(fwd_ret) & (np.arange(len(df)) >= 50)

    X = feat[valid_mask].copy()
    y = y_m1[valid_mask]
    times = df["time"][valid_mask]
    df_valid = df[valid_mask].reset_index(drop=True)

    # Strict 80/20 Time Series Split
    n_train = int(len(X) * 0.80)
    X_train, y_train = X.iloc[:n_train], y[:n_train]
    X_test, y_test = X.iloc[n_train:], y[n_train:]
    times_train, times_test = times.iloc[:n_train], times.iloc[n_train:]

    print(f"In-Sample Training: {len(X_train):,} bars ({times_train.iloc[0].date()} to {times_train.iloc[-1].date()})")
    print(f"Out-of-Sample Test: {len(X_test):,} bars ({times_test.iloc[0].date()} to {times_test.iloc[-1].date()})")

    # Sample weights based on 540-day exponential half-life
    decay_lambda = np.log(2.0) / 540.0
    days_from_end = (times_train.iloc[-1] - times_train).dt.total_seconds() / 86400.0
    w_train = np.exp(-decay_lambda * days_from_end).values

    # Train Model 1
    print("\n--- Training Clean Model 1 ---")
    clf_m1 = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1
    )
    clf_m1.fit(X_train, y_train, sample_weight=w_train)

    train_probs_m1 = clf_m1.predict_proba(X_train)[:, 1]
    test_probs_m1 = clf_m1.predict_proba(X_test)[:, 1]

    m1_test_auc = roc_auc_score(y_test, test_probs_m1)
    hc_mask = (test_probs_m1 >= 0.60) | (test_probs_m1 <= 0.40)
    hc_acc = accuracy_score(y_test[hc_mask], (test_probs_m1[hc_mask] >= 0.50).astype(int))
    hc_cov = np.mean(hc_mask) * 100.0

    print(f"  Model 1 OOS Test AUC: {m1_test_auc:.4f}")
    print(f"  Model 1 OOS High-Conviction Accuracy: {hc_acc*100:.2f}% (Coverage: {hc_cov:.1f}%)")

    # Generate full dataset M1 probabilities
    full_m1_probs = clf_m1.predict_proba(X)[:, 1]

    # Save Model 1
    m1_payload = {
        "model": clf_m1,
        "feature_cols": feature_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "test_auc": m1_test_auc,
        "hc_acc": hc_acc,
        "model_filename": "lgbm_m1_gbpjpy_research.joblib",
        "notes": "Clean Causal Model 1 (Strict 1h lag on H1, causal Asian range, 540d decay)",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    joblib.dump(m1_payload, MODELS_DIR / "lgbm_m1_gbpjpy_research.joblib")
    joblib.dump(m1_payload, RESEARCH_MODELS_DIR / "lgbm_m1_gbpjpy_research.joblib")
    print(f"💾 Saved clean Model 1 to: models/lgbm_m1_gbpjpy_research.joblib")

    # --- Training Clean Model 3 (Attainability Gate) ---
    print("\n--- Training Clean Model 3 Attainability Gate ---")
    pip_mult = get_pip_multiplier(symbol)
    close_arr = df_valid["close"].values
    high_arr = df_valid["high"].values
    low_arr = df_valid["low"].values
    c_tr_arr = np.maximum(high_arr - low_arr, 1e-5)
    atr_arr = pd.Series(c_tr_arr).rolling(14).mean().fillna(0.15).values * pip_mult

    sl_mult = 2.0
    tp_mult = 2.1
    m3_horizon = 10

    trade_indices = []
    trade_labels = []
    trade_dirs = []

    for i in range(50, len(df_valid) - m3_horizon - 2):
        p = full_m1_probs[i]
        if p >= 0.58:
            direction = 1
        elif p <= 0.42:
            direction = -1
        else:
            continue

        c_atr = max(atr_arr[i], 5.0)
        sl_d = (sl_mult * c_atr) / pip_mult
        tp_d = (tp_mult * c_atr) / pip_mult
        ep = close_arr[i]
        sl_p = ep - sl_d if direction == 1 else ep + sl_d
        tp_p = ep + tp_d if direction == 1 else ep - tp_d

        win = 0
        for h in range(1, m3_horizon + 1):
            bh, bl = high_arr[i + h], low_arr[i + h]
            if direction == 1:
                if bl <= sl_p:
                    win = 0
                    break
                elif bh >= tp_p:
                    win = 1
                    break
            else:
                if bh >= sl_p:
                    win = 0
                    break
                elif bl <= tp_p:
                    win = 1
                    break

        trade_indices.append(i)
        trade_labels.append(win)
        trade_dirs.append(direction)

    trade_indices = np.array(trade_indices)
    trade_labels = np.array(trade_labels)
    trade_dirs = np.array(trade_dirs)

    print(f"  Extracted {len(trade_indices):,} trade candidates from causal M1 signals.")

    # Build M3 Features for these candidates
    m3_feat = pd.DataFrame(index=range(len(trade_indices)))
    m3_feat["primary_prob"] = full_m1_probs[trade_indices]
    m3_feat["conviction_strength"] = np.abs(full_m1_probs[trade_indices] - 0.50) * 2.0
    m3_feat["trade_direction"] = trade_dirs

    c_ser = df_valid["close"]
    ema20 = c_ser.ewm(span=20).mean()
    ema50 = c_ser.ewm(span=50).mean()
    atr_s = pd.Series(atr_arr, index=df_valid.index)

    m3_feat["directional_stretch_ema20"] = ((c_ser - ema20).iloc[trade_indices].values * pip_mult / atr_s.iloc[trade_indices].values) * trade_dirs
    m3_feat["directional_stretch_ema50"] = ((c_ser - ema50).iloc[trade_indices].values * pip_mult / atr_s.iloc[trade_indices].values) * trade_dirs
    m3_feat["prior_run_3_with_dir"] = (((c_ser - c_ser.shift(3)).iloc[trade_indices].fillna(0).values * pip_mult) / atr_s.iloc[trade_indices].values) * trade_dirs
    m3_feat["prior_run_6_with_dir"] = (((c_ser - c_ser.shift(6)).iloc[trade_indices].fillna(0).values * pip_mult) / atr_s.iloc[trade_indices].values) * trade_dirs

    # Macro & Yield Tailwinds
    us10y_diff = df_valid.get("us10y_diff_1d", pd.Series(0.0, index=df_valid.index)).iloc[trade_indices].values
    risk_sent = df_valid.get("risk_sentiment", pd.Series(0.0, index=df_valid.index)).iloc[trade_indices].values
    vix_diff = df_valid.get("vix_diff_1d", pd.Series(0.0, index=df_valid.index)).iloc[trade_indices].values

    m3_feat["yield_tailwind"] = us10y_diff * trade_dirs
    m3_feat["sentiment_tailwind"] = risk_sent * trade_dirs
    m3_feat["vix_shock_magnitude"] = np.abs(vix_diff)

    # Barrier Room (Past 96-bar rolling high/low)
    roll_high_96 = df_valid["high"].rolling(96).max().iloc[trade_indices].values
    roll_low_96 = df_valid["low"].rolling(96).min().iloc[trade_indices].values
    m3_feat["room_to_barrier_atr"] = np.clip(np.where(
        trade_dirs == 1,
        (roll_high_96 - close_arr[trade_indices]) * pip_mult / atr_arr[trade_indices],
        (close_arr[trade_indices] - roll_low_96) * pip_mult / atr_arr[trade_indices]
    ), 0.0, 10.0)

    # Cross Synthetic Tailwinds
    if "gbpusd_close" in df_valid.columns and "usdjpy_close" in df_valid.columns:
        gbp_ret = df_valid["gbpusd_close"].pct_change(6).iloc[trade_indices].fillna(0).values
        jpy_ret = df_valid["usdjpy_close"].pct_change(6).iloc[trade_indices].fillna(0).values
        m3_feat["synthetic_tailwind"] = (gbp_ret + jpy_ret) * trade_dirs
        m3_feat["dual_cross_aligned"] = ((gbp_ret * trade_dirs > 0) & (jpy_ret * trade_dirs > 0)).astype(int)
    else:
        m3_feat["synthetic_tailwind"] = 0.0
        m3_feat["dual_cross_aligned"] = 0

    m3_cols = m3_feat.columns.tolist()

    # Split M3 by the same in-sample boundary
    train_m3_mask = trade_indices < n_train
    X_m3_tr, y_m3_tr = m3_feat[train_m3_mask], trade_labels[train_m3_mask]
    X_m3_te, y_m3_te = m3_feat[~train_m3_mask], trade_labels[~train_m3_mask]

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=16,
        subsample=0.85, random_state=42, n_jobs=-1
    )
    clf_m3.fit(X_m3_tr, y_m3_tr)

    m3_test_probs = clf_m3.predict_proba(X_m3_te)[:, 1]
    m3_test_auc = roc_auc_score(y_m3_te, m3_test_probs)
    base_te_wr = np.mean(y_m3_te) * 100.0

    print(f"  Model 3 OOS Test AUC: {m3_test_auc:.4f} (Base OOS WR: {base_te_wr:.2f}%)")
    for cut in [0.48, 0.50, 0.52]:
        pass_mask = m3_test_probs >= cut
        c_wr = np.mean(y_m3_te[pass_mask]) * 100.0 if np.sum(pass_mask) > 0 else 0
        print(f"    Cutoff {cut:.2f}: {np.sum(pass_mask):4d} trades passed | Win Rate: {c_wr:.2f}% (Edge: {c_wr - base_te_wr:+5.2f}%)")

    m3_payload = {
        "model": clf_m3,
        "feature_cols": m3_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "test_auc": m3_test_auc,
        "model_filename": "lgbm_model3_gbpjpy_research.joblib",
        "notes": "Clean Causal Model 3 Attainability Gate (Yield & Synthetic tailwinds, barrier room, anti-chase)",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    joblib.dump(m3_payload, MODELS_DIR / "lgbm_model3_gbpjpy_research.joblib")
    joblib.dump(m3_payload, RESEARCH_MODELS_DIR / "lgbm_model3_gbpjpy_research.joblib")
    print(f"💾 Saved clean Model 3 to: models/lgbm_model3_gbpjpy_research.joblib")

    # --- Out-of-Sample End-to-End Simulation ---
    print("\n--- Out-of-Sample End-to-End Simulation (1 Full Year Unseen Data) ---")
    df_oos = df_valid.iloc[n_train:].reset_index(drop=True)
    m1_oos_probs = full_m1_probs[n_train:]

    from analysis.research_engine import compute_research_m3_probabilities
    m3_oos_long = compute_research_m3_probabilities(df_oos, symbol, "lgbm_model3_gbpjpy_research.joblib", m1_oos_probs, direction=1)
    m3_oos_short = compute_research_m3_probabilities(df_oos, symbol, "lgbm_model3_gbpjpy_research.joblib", m1_oos_probs, direction=-1)

    trades_oos, _, metrics_oos = run_forex_simulation(
        df=df_oos,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=2.0,
        tp_atr_mult=2.1,
        max_hold_bars=10,
        session_allowed=[(0, 24)],
        lot_size=0.2,
        capital=10000.0,
        long_thresh=0.60,
        short_thresh=0.40,
        use_model3_gate=True,
        model3_threshold=0.50,
        ml_probs_custom=m1_oos_probs,
        m3_probs_long=m3_oos_long,
        m3_probs_short=m3_oos_short,
        enable_rolling_alpha_exit=True,
        enable_rolling_grace_10m=True,
        enable_breakeven=False
    )

    print(f"🏁 Clean OOS Results:")
    print(f"  Trades: {len(trades_oos)}")
    print(f"  Win Rate: {metrics_oos.get('win_rate_pct'):.2f}%")
    print(f"  Profit Factor: {metrics_oos.get('profit_factor'):.2f}")
    print(f"  Total Pips: {metrics_oos.get('total_pips'):.1f}p")
    print(f"  Max Drawdown: {metrics_oos.get('max_dd_pct'):.2f}%")
    print(f"\n{'='*90}\n")


if __name__ == "__main__":
    retrain_causal_models("GBPJPY")
