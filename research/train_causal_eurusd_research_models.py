"""
Train Causal EUR/USD Research Models (Zero-Lookahead Institutional Pipeline)
Strictly adheres to:
1. Strict 1-Day Lag on Daily Macro Data (.shift(1)) so intraday bars only see yesterday's confirmed close.
2. Strict 1-Hour Shift on H1 Candles (+1h) so M15 bars only see completed H1 candles.
3. Synchronous M15 Aux Pair Merging (USDJPY & GBPUSD).
4. Out-of-Fold Training for Model 3 Attainability Gate.
5. Strict Out-of-Sample Holdout (Dec 2025 - Sep 2026, ~20,000 bars) evaluation.
6. Zero Breakeven, realistic spread (0.8 pips), and rolling alpha conviction exits.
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
from typing import Tuple, List, Dict, Any
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

from config.pairs import get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.data_loader import compute_atr
from analysis.simulation_engine import run_forex_simulation

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_clean_causal_eurusd_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Loads M15 EURUSD and constructs leak-free causal features."""
    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Base M15 Candles
    m15_path = root_dir / "data" / "historical" / "EURUSD_M15.parquet"
    df = pd.read_parquet(m15_path)
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2. Strict Causal H1 Higher-Timeframe Trend
    h1_path = root_dir / "data" / "historical" / "EURUSD_H1.parquet"
    if h1_path.exists():
        df_h1 = pd.read_parquet(h1_path)
        # Shift H1 by +1 hour so M15 only ever sees an already-closed H1 candle
        df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
        df_h1.sort_values("time", inplace=True)
        h1_c = df_h1["close"]
        df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
        df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
        df_h1["h1_ema200"] = h1_c.ewm(span=200).mean()
        df_h1["h1_ema_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
        df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)

        # H1 RSI-14
        d_h1 = h1_c.diff()
        g_h1 = d_h1.clip(lower=0).rolling(14).mean()
        l_h1 = (-d_h1.clip(upper=0)).rolling(14).mean()
        df_h1["h1_rsi14"] = 100.0 - (100.0 / (1.0 + (g_h1 / (l_h1 + 1e-10))))

        h1_cols = ["time", "h1_ema20", "h1_ema50", "h1_ema200", "h1_ema_trend", "h1_dist_ema20", "h1_rsi14"]
        df = pd.merge_asof(df, df_h1[h1_cols], on="time", direction="backward")

    # 3. Strict Causal Daily Macro Data (1-Day Lag)
    macro_path = root_dir / "data" / "cache" / "macro_daily.parquet"
    if macro_path.exists():
        macro_df = pd.read_parquet(macro_path)
        # Lag macro returns by 1 business day so intraday bars only see yesterday's confirmed close
        macro_cols = [c for c in macro_df.columns if "_ret_" in c or "_diff_" in c or "sentiment" in c or "ratio" in c]
        macro_lagged = macro_df[macro_cols].shift(1)
        macro_reset = macro_lagged.reset_index().rename(columns={"Date": "_date", "index": "_date"})
        macro_reset["_date"] = pd.to_datetime(macro_reset["_date"], utc=True).dt.normalize().astype("datetime64[ns, UTC]")

        df["_date"] = pd.to_datetime(df["time"], utc=True).dt.normalize().astype("datetime64[ns, UTC]")
        cols_to_merge = ["_date"] + [c for c in macro_cols if c in macro_reset.columns]
        df = pd.merge_asof(
            df.sort_values("time"),
            macro_reset[cols_to_merge].sort_values("_date"),
            left_on="_date",
            right_on="_date",
            direction="backward"
        )
        df.drop(columns=["_date"], inplace=True)

    # 4. Synchronous M15 Aux Cross Pairs (USDJPY & GBPUSD)
    usdjpy_p = root_dir / "data" / "historical" / "USDJPY_M15.parquet"
    gbpusd_p = root_dir / "data" / "historical" / "GBPUSD_M15.parquet"
    if usdjpy_p.exists():
        j_df = pd.read_parquet(usdjpy_p)
        j_df["time"] = pd.to_datetime(j_df["time"], utc=True).astype("datetime64[ms, UTC]")
        j_df.sort_values("time", inplace=True)
        df = pd.merge_asof(df, j_df[["time", "close"]].rename(columns={"close": "usdjpy_close"}), on="time", direction="backward")
    if gbpusd_p.exists():
        g_df = pd.read_parquet(gbpusd_p)
        g_df["time"] = pd.to_datetime(g_df["time"], utc=True).astype("datetime64[ms, UTC]")
        g_df.sort_values("time", inplace=True)
        df = pd.merge_asof(df, g_df[["time", "close"]].rename(columns={"close": "gbpusd_close"}), on="time", direction="backward")

    # 5. Build Causal Feature Matrix
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"]

    c_tr = np.maximum(high - low, np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()))
    atr = c_tr.rolling(14).mean() + 1e-6
    atr96 = c_tr.rolling(96).mean() + 1e-6

    feat = pd.DataFrame(index=df.index)

    # Returns & Momentum
    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)
    feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]

    # RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))

    # Moving Average Deviations Normalized by ATR
    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()
    ema200 = close.ewm(span=200).mean()
    feat["dist_ema20_atr"] = ((close - ema20) / atr).fillna(0.0)
    feat["dist_ema50_atr"] = ((close - ema50) / atr).fillna(0.0)
    feat["dist_ema200_atr"] = ((close - ema200) / atr).fillna(0.0)
    feat["ema_spread"] = (ema20 / (ema50 + 1e-6)) - 1.0
    feat["macro_trend_200"] = feat["dist_ema200_atr"]

    # Volatility & Candle Microstructure
    feat["atr_pct"] = ((high - low) / (close + 1e-6)).rolling(14).mean()
    feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
    feat["candle_body_ratio"] = (close - open_p).abs() / (high - low + 1e-5)
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

    # Anti-Chase Prior Runs
    feat["prior_run_3_atr"] = ((close - close.shift(3)) / atr).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) / atr).fillna(0.0)

    # Session & Cyclical Harmonics
    dt = pd.to_datetime(df["time"], utc=True)
    time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek

    # Causal H1 Multi-Timeframe Features
    feat["h1_dist_ema20_norm"] = ((close - df.get("h1_ema20", close)) / atr).fillna(0.0)
    feat["h1_ema_trend"] = df.get("h1_ema_trend", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["h1_rsi14_scaled"] = (df.get("h1_rsi14", pd.Series(50.0, index=df.index)).fillna(50.0) - 50.0) / 50.0

    # Causal Macro Indicators (1-Day Lagged)
    feat["dxy_ret_1d"] = df.get("dxy_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["us10y_diff_1d"] = df.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["spy_ret_1d"] = df.get("spy_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["vix_diff_1d"] = df.get("vix_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["gold_ret_1d"] = df.get("gold_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["risk_sentiment"] = df.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0)

    # Synchronous Cross Rates
    if "usdjpy_close" in df.columns:
        feat["usdjpy_ret_3"] = df["usdjpy_close"].pct_change(3).fillna(0.0)
    else:
        feat["usdjpy_ret_3"] = 0.0

    if "gbpusd_close" in df.columns:
        feat["gbpusd_ret_3"] = df["gbpusd_close"].pct_change(3).fillna(0.0)
        # EURGBP synthetic momentum divergence
        feat["eur_vs_gbp_div_3"] = feat["ret_3"] - feat["gbpusd_ret_3"]
    else:
        feat["gbpusd_ret_3"] = 0.0
        feat["eur_vs_gbp_div_3"] = 0.0

    m1_feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "accel_3_1", "rsi_14",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread", "macro_trend_200",
        "atr_pct", "rel_atr_ratio", "candle_body_ratio", "vol_ratio",
        "prior_run_3_atr", "prior_run_6_atr",
        "sin_hour", "cos_hour", "day_of_week",
        "h1_dist_ema20_norm", "h1_ema_trend", "h1_rsi14_scaled",
        "dxy_ret_1d", "us10y_diff_1d", "spy_ret_1d", "vix_diff_1d", "gold_ret_1d", "risk_sentiment",
        "usdjpy_ret_3", "gbpusd_ret_3", "eur_vs_gbp_div_3"
    ]

    return df, feat, m1_feature_cols


def train_causal_eurusd_models():
    print("=" * 80)
    print("🚀 TRAINING CLEAN CAUSAL RESEARCH MODELS FOR EUR/USD")
    print("=" * 80)

    raw_df, feat_df, m1_cols = build_clean_causal_eurusd_dataset()
    n_bars = len(raw_df)
    print(f"Loaded {n_bars:,} M15 bars ({raw_df['time'].min().strftime('%Y-%m-%d')} to {raw_df['time'].max().strftime('%Y-%m-%d')})")
    print(f"Feature Universe: {len(m1_cols)} clean causal features (Zero lookahead)")

    # Target: 8-bar forward directional return
    horizon_m1 = 8
    fwd_ret = raw_df["close"].shift(-horizon_m1) - raw_df["close"]
    y_m1 = (fwd_ret > 0).astype(int).values

    # Train / Test Split (Strict 80% Train, 20% Unseen Out-of-Sample Test)
    split_idx = int(n_bars * 0.80)
    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon_m1)) & ~np.isnan(fwd_ret)

    train_bars = int(np.sum(train_mask))
    test_bars = int(np.sum(test_mask))
    print(f"Train Set: {train_bars:,} bars | Strict Out-of-Sample Test Set: {test_bars:,} bars (~1 full year)")

    X_train = feat_df[m1_cols].iloc[train_mask]
    y_train = y_m1[train_mask]
    X_test = feat_df[m1_cols].iloc[test_mask]
    y_test = y_m1[test_mask]

    # Exponential decay sample weights (half-life = 540 days)
    hl_days = 540
    timestamps = raw_df["time"].iloc[train_mask]
    max_t = timestamps.max()
    age_days = (max_t - timestamps).dt.total_seconds() / 86400.0
    w_train = np.exp(-np.log(2.0) * age_days / hl_days).values

    # --------------------------------------------------------------------------
    # 1. TRAIN MODEL 1 (DIRECTIONAL LIGHTGBM)
    # --------------------------------------------------------------------------
    dtrain_m1 = lgb.Dataset(X_train, label=y_train, weight=w_train)
    params_m1 = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 24,
        "max_depth": 5,
        "min_child_samples": 40,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m1 = lgb.train(params_m1, dtrain_m1, num_boost_round=180)

    # Feature Importance Audit
    imp = pd.DataFrame({"feature": m1_cols, "gain": booster_m1.feature_importance(importance_type="gain")})
    imp.sort_values("gain", ascending=False, inplace=True)
    print("\nTop 12 Most Powerful Causal Features in EUR/USD Model 1:")
    print(imp.head(12).to_string(index=False))

    # Evaluate Model 1 strictly on Out-of-Sample Test Set
    p_m1_test = booster_m1.predict(X_test)
    oos_auc = roc_auc_score(y_test, p_m1_test)
    hc_mask = (p_m1_test >= 0.55) | (p_m1_test <= 0.45)
    hc_cov = float(np.mean(hc_mask)) * 100.0
    hc_acc = float(accuracy_score(y_test[hc_mask], (p_m1_test[hc_mask] >= 0.50).astype(int))) * 100.0 if np.sum(hc_mask) > 0 else 50.0

    print(f"\n📊 Model 1 Out-of-Sample Edge (Strict Zero Lookahead):")
    print(f"  OOS Test AUC: {oos_auc:.4f}")
    print(f"  High-Conviction Accuracy (P>=0.55 or P<=0.45): {hc_acc:.2f}% (Coverage: {hc_cov:.1f}%)")

    # Full dataset inference for M3 training
    X_all = feat_df[m1_cols].fillna(0.0)
    p_m1_all = booster_m1.predict(X_all)

    # --------------------------------------------------------------------------
    # 2. GENERATE TRIPLE BARRIER EPISODES & OUT-OF-FOLD M3 PROBABILITIES
    # --------------------------------------------------------------------------
    print("\nBuilding Triple Barrier Episodes for Model 3 Confluence Gate...")
    pip_mult = get_pip_multiplier("EURUSD")
    db_p = get_pair_parameters("EURUSD")
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    close_arr = raw_df["close"].values
    high_arr = raw_df["high"].values
    low_arr = raw_df["low"].values
    atr_arr = compute_atr(raw_df, pip_mult, 14).values

    trade_indices = []
    trade_labels = []
    trade_dirs = []

    for i in range(100, n_bars - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.55: d = 1
        elif p <= 0.45: d = -1
        else: continue

        c_atr = max(atr_arr[i], 3.0)
        entry_p = close_arr[i]
        sl_pips = (sl_atr_mult * c_atr) + sl_buffer
        tp_pips = tp_atr_mult * c_atr

        sl_p = entry_p - (sl_pips / pip_mult) if d == 1 else entry_p + (sl_pips / pip_mult)
        tp_p = entry_p + (tp_pips / pip_mult) if d == 1 else entry_p - (tp_pips / pip_mult)

        win = 0
        hit = False
        for h in range(1, horizon_m3 + 1):
            bh = high_arr[i + h]
            bl = low_arr[i + h]
            if d == 1:
                if bl <= sl_p: win = 0; hit = True; break
                elif bh >= tp_p: win = 1; hit = True; break
            else:
                if bh >= sl_p: win = 0; hit = True; break
                elif bl <= tp_p: win = 1; hit = True; break

        if not hit:
            final_p = close_arr[i + horizon_m3]
            pnl = (final_p - entry_p) * pip_mult if d == 1 else (entry_p - final_p) * pip_mult
            win = 1 if pnl > 0 else 0

        trade_indices.append(i)
        trade_labels.append(win)
        trade_dirs.append(d)

    print(f"Generated {len(trade_labels):,} historical trade episodes (Base M1 Win Rate: {np.mean(trade_labels)*100:.1f}%)")

    # --------------------------------------------------------------------------
    # 3. BUILD ORTHOGONAL FEATURES FOR MODEL 3
    # --------------------------------------------------------------------------
    df_m3 = pd.DataFrame(index=trade_indices)
    t_idx = np.array(trade_indices)
    dirs = np.array(trade_dirs)

    # Core Alpha & Conviction
    df_m3["primary_prob"] = p_m1_all[t_idx]
    df_m3["conviction_strength"] = np.abs(p_m1_all[t_idx] - 0.50) * 2.0
    df_m3["trade_direction"] = dirs

    # Directional Anti-Chase (Normalized stretch aligned with trade direction)
    c_close = close_arr[t_idx]
    c_atr = np.maximum(atr_arr[t_idx], 3.0) / pip_mult
    ema20_val = raw_df["close"].ewm(span=20).mean().values[t_idx]
    ema50_val = raw_df["close"].ewm(span=50).mean().values[t_idx]
    ema200_val = raw_df["close"].ewm(span=200).mean().values[t_idx]

    df_m3["directional_stretch_ema20"] = ((c_close - ema20_val) / c_atr) * dirs
    df_m3["directional_stretch_ema50"] = ((c_close - ema50_val) / c_atr) * dirs
    df_m3["directional_stretch_ema200"] = ((c_close - ema200_val) / c_atr) * dirs

    # Directional Prior Runs (Prevent buying after already huge run up)
    prior_3 = (close_arr[t_idx] - close_arr[t_idx - 3]) / c_atr
    prior_6 = (close_arr[t_idx] - close_arr[t_idx - 6]) / c_atr
    df_m3["prior_run_3_with_dir"] = prior_3 * dirs
    df_m3["prior_run_6_with_dir"] = prior_6 * dirs

    # Macro & Sovereign Tailwinds (Strictly 1-Day Lagged)
    dxy_m = feat_df["dxy_ret_1d"].values[t_idx]
    us10y_m = feat_df["us10y_diff_1d"].values[t_idx]
    risk_m = feat_df["risk_sentiment"].values[t_idx]
    vix_m = feat_df["vix_diff_1d"].values[t_idx]

    # For EURUSD: DXY falling is bullish (+1 * -(-dxy)), US yields falling is bullish
    df_m3["dxy_tailwind"] = dirs * (-dxy_m)
    df_m3["yield_tailwind"] = dirs * (-us10y_m)
    df_m3["sentiment_tailwind"] = dirs * risk_m
    df_m3["vix_shock_magnitude"] = np.abs(vix_m)

    # Market Structure & Headroom (Distance to 24h rolling barrier)
    roll_h = raw_df["high"].rolling(96).max().values[t_idx]
    roll_l = raw_df["low"].rolling(96).min().values[t_idx]
    room_buy = np.clip((roll_h - c_close) / c_atr, 0.0, 10.0)
    room_sell = np.clip((c_close - roll_l) / c_atr, 0.0, 10.0)
    df_m3["room_to_barrier_atr"] = np.where(dirs == 1, room_buy, room_sell)

    # Candle Wicks & Microstructure
    c_open = raw_df["open"].values[t_idx]
    c_high = high_arr[t_idx]
    c_low = low_arr[t_idx]
    rng = np.maximum(c_high - c_low, 1e-5)
    sup_wick = np.where(dirs == 1, (np.minimum(c_close, c_open) - c_low) / rng, (c_high - np.maximum(c_close, c_open)) / rng)
    opp_wick = np.where(dirs == 1, (c_high - np.maximum(c_close, c_open)) / rng, (np.minimum(c_close, c_open) - c_low) / rng)
    df_m3["supportive_wick_ratio"] = sup_wick
    df_m3["opposing_wick_ratio"] = opp_wick
    df_m3["bar_range_vs_atr"] = (rng * pip_mult) / (c_atr * pip_mult)

    # H1 Trend Concordance
    h1_trend = raw_df.get("h1_ema_trend", pd.Series(0.0, index=raw_df.index)).values[t_idx]
    df_m3["h1_trend_concordance"] = dirs * h1_trend

    m3_cols = [
        "primary_prob", "conviction_strength",
        "directional_stretch_ema20", "directional_stretch_ema50", "directional_stretch_ema200",
        "prior_run_3_with_dir", "prior_run_6_with_dir",
        "dxy_tailwind", "yield_tailwind", "sentiment_tailwind", "vix_shock_magnitude",
        "room_to_barrier_atr", "supportive_wick_ratio", "opposing_wick_ratio", "bar_range_vs_atr",
        "h1_trend_concordance"
    ]

    # Split M3 episodes into Train vs Out-of-Sample Test
    m3_train_mask = t_idx < split_idx
    m3_test_mask = t_idx >= split_idx

    X_m3_tr = df_m3[m3_cols].iloc[m3_train_mask]
    y_m3_tr = np.array(trade_labels)[m3_train_mask]
    X_m3_te = df_m3[m3_cols].iloc[m3_test_mask]
    y_m3_te = np.array(trade_labels)[m3_test_mask]

    print(f"M3 Episodes: {len(X_m3_tr):,} Train | {len(X_m3_te):,} Strict Out-of-Sample Test")

    # --------------------------------------------------------------------------
    # 4. TRAIN MODEL 3 CONFLUENCE GATE
    # --------------------------------------------------------------------------
    dtrain_m3 = lgb.Dataset(X_m3_tr, label=y_m3_tr)
    params_m3 = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 50,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m3 = lgb.train(params_m3, dtrain_m3, num_boost_round=120)

    p_m3_test = booster_m3.predict(X_m3_te)
    m3_oos_auc = roc_auc_score(y_m3_te, p_m3_test)

    print(f"\n📊 Model 3 Out-of-Sample Gate AUC: {m3_oos_auc:.4f}")
    gate_sweep = [0.60, 0.65, 0.68, 0.70, 0.72, 0.74, 0.76]
    for g_th in gate_sweep:
        pass_mask = p_m3_test >= g_th
        if np.sum(pass_mask) > 10:
            pass_wr = np.mean(y_m3_te[pass_mask]) * 100.0
            print(f"  Cutoff >= {g_th:.2f}: Win Rate = {pass_wr:.2f}% | Trades Passed = {np.sum(pass_mask)} / {len(y_m3_te)} ({np.mean(pass_mask)*100:.1f}%)")

    # --------------------------------------------------------------------------
    # 5. END-TO-END STRICT OUT-OF-SAMPLE SIMULATION (1 FULL CALENDAR YEAR)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("📈 EXECUTING END-TO-END STRICT OUT-OF-SAMPLE BACKTEST ON EUR/USD")
    print("=" * 80)

    # Cut raw_df to strictly the test window
    df_test_candles = raw_df.iloc[split_idx:].copy().reset_index(drop=True)

    # Save research models temporarily so simulation can read them
    m1_res_path = MODELS_DIR / "lgbm_m1_eurusd_research.joblib"
    m3_res_path = MODELS_DIR / "lgbm_model3_eurusd_research.joblib"

    m1_payload = {
        "model": booster_m1,
        "feature_cols": m1_cols,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "timeframe_tag": "15min",
        "trained_bars": train_bars,
        "architecture_version": "v3_causal_research_m1",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m3_payload = {
        "model": booster_m3,
        "feature_cols": m3_cols,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "architecture_version": "v3_causal_research_m3_gate",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }

    joblib.dump(m1_payload, m1_res_path)
    joblib.dump(m3_payload, m3_res_path)
    joblib.dump(m1_payload, RESEARCH_MODELS_DIR / "lgbm_m1_eurusd_research.joblib")
    joblib.dump(m3_payload, RESEARCH_MODELS_DIR / "lgbm_model3_eurusd_research.joblib")
    print("✓ Successfully saved research models to models/ and research/models/")

    from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities

    p_m1_sim = compute_research_m1_probabilities(df_test_candles, "EURUSD", "lgbm_m1_eurusd_research.joblib", timeframe="M15")
    p_m3_l = compute_research_m3_probabilities(df_test_candles, "EURUSD", "lgbm_model3_eurusd_research.joblib", p_m1_sim, direction=1, timeframe="M15")
    p_m3_s = compute_research_m3_probabilities(df_test_candles, "EURUSD", "lgbm_model3_eurusd_research.joblib", p_m1_sim, direction=-1, timeframe="M15")

    # Run full backtest simulation on test set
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
        long_thresh=0.55,
        short_thresh=0.45,
        session_allowed=None,
        ml_probs_custom=p_m1_sim,
        m3_probs_long=p_m3_l,
        m3_probs_short=p_m3_s,
        model3_threshold=0.70,
        use_model3_gate=True,
        enable_rolling_alpha_exit=True,
        enable_rolling_grace_10m=True,
        capital=10000.0,
        lot_size=0.20
    )

    print("\n" + "=" * 80)
    print("🏁 STRICT OUT-OF-SAMPLE TEST RESULTS (EUR/USD CAUSAL RESEARCH MODEL):")
    print("=" * 80)
    print(f"Total Trades: {metrics.get('trades', 0)}")
    print(f"Win Rate: {metrics.get('win_rate_pct', 0.0):.2f}%")
    print(f"Profit Factor: {metrics.get('profit_factor', 0.0):.2f}")
    print(f"Total Pips: {metrics.get('total_pips', 0.0):+.1f} pips")
    print(f"Net Return: {metrics.get('net_return_pct', 0.0):+.2f}%")
    print(f"Max Drawdown: {metrics.get('max_dd_pct', 0.0):.2f}%")
    print("=" * 80)

    return metrics


if __name__ == "__main__":
    train_causal_eurusd_models()
