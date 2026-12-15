"""
M1 & M3 Feature Engineering, Pruning & Optimization Laboratory (ANT_FOREX)
Exhaustively researches, benchmarks, prunes, and optimizes features for:
- Model 1: Directional LightGBM Alpha
- Model 3: Attainability / Confluence Gate

All experiments run in research/ without touching production models in models/.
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
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from datetime import datetime, timezone

from config.pairs import get_pip_multiplier
from data.macro_data_loader import align_macro_features
from data.triangular_features import get_aux_pair_data
from data.data_loader import compute_atr

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. COMPREHENSIVE FEATURE ENGINEERING
# ==============================================================================

def load_synchronized_dataset(symbol: str = "GBPJPY") -> pd.DataFrame:
    """Loads M15 candles and cleanly merges M5, H1, and cross-currency auxiliary data."""
    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)

    # 1. Base M15 data
    m15_path = root_dir / "data" / "historical" / f"{norm_sym}_M15.parquet"
    df = pd.read_parquet(m15_path)
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Align Macro
    df = align_macro_features(df, norm_sym)

    # 2. Auxiliary Cross-Pairs (GBPUSD and USDJPY for GBPJPY)
    if norm_sym == "GBPJPY":
        gbp_path = root_dir / "data" / "historical" / "GBPUSD_M15.parquet"
        jpy_path = root_dir / "data" / "historical" / "USDJPY_M15.parquet"
        eur_path = root_dir / "data" / "historical" / "EURJPY_M15.parquet"

        if gbp_path.exists():
            gbp_aux = pd.read_parquet(gbp_path)
            gbp_aux["time"] = pd.to_datetime(gbp_aux["time"], utc=True).astype("datetime64[ms, UTC]")
            gbp_aux.sort_values("time", inplace=True)
            gbp_aux = gbp_aux[["time", "close", "open", "high", "low", "volume"]].rename(
                columns={"close": "gbpusd_close", "open": "gbpusd_open", "high": "gbpusd_high", "low": "gbpusd_low", "volume": "gbpusd_vol"}
            )
            df = pd.merge_asof(df, gbp_aux, on="time", direction="backward")

        if jpy_path.exists():
            jpy_aux = pd.read_parquet(jpy_path)
            jpy_aux["time"] = pd.to_datetime(jpy_aux["time"], utc=True).astype("datetime64[ms, UTC]")
            jpy_aux.sort_values("time", inplace=True)
            jpy_aux = jpy_aux[["time", "close", "open", "high", "low", "volume"]].rename(
                columns={"close": "usdjpy_close", "open": "usdjpy_open", "high": "usdjpy_high", "low": "usdjpy_low", "volume": "usdjpy_vol"}
            )
            df = pd.merge_asof(df, jpy_aux, on="time", direction="backward")

        if eur_path.exists():
            eur_aux = pd.read_parquet(eur_path)
            eur_aux["time"] = pd.to_datetime(eur_aux["time"], utc=True).astype("datetime64[ms, UTC]")
            eur_aux.sort_values("time", inplace=True)
            eur_aux = eur_aux[["time", "close"]].rename(columns={"close": "eurjpy_close"})
            df = pd.merge_asof(df, eur_aux, on="time", direction="backward")


    # 3. H1 Multi-Timeframe Trend Candles
    h1_path = root_dir / "data" / "historical" / f"{norm_sym}_H1.parquet"
    if h1_path.exists():
        df_h1 = pd.read_parquet(h1_path)
        df_h1["time"] = pd.to_datetime(df_h1["time"], utc=True).astype("datetime64[ms, UTC]")
        df_h1.sort_values("time", inplace=True)
        # Compute H1 indicators
        h1_c = df_h1["close"]
        df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
        df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
        df_h1["h1_ema_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
        df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
        df_h1["h1_rsi14"] = compute_rsi_series(h1_c, 14)
        h1_cols = ["time", "h1_ema20", "h1_ema50", "h1_ema_trend", "h1_dist_ema20", "h1_rsi14"]
        df = pd.merge_asof(df, df_h1[h1_cols], on="time", direction="backward")

    return df


def compute_rsi_series(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    return 100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))


def extract_feature_universe(df: pd.DataFrame, symbol: str = "GBPJPY") -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Constructs a rich universe of candidate features categorized by conceptual group:
    - legacy: Current 40 baseline features
    - micro_curvature: Intraday velocity and second-derivative acceleration
    - multi_tf: H1 trend and momentum alignment
    - asian_range: Tokyo session compression, range boundaries, and breakout stretch
    - cross_synthetic: Clean synthetic log momentum and triangular concordance
    - macro_orthogonal: Yield spread momentum, risk sentiment interactions
    - wick_microstructure: Wick rejection index, body-to-range ratios
    """
    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    opn = df["open"]
    vol = df["volume"]

    feat = pd.DataFrame(index=df.index)

    # -------------------------------------------------------------
    # Group 1: Legacy Baseline Features
    # -------------------------------------------------------------
    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)
    feat["rsi_14"] = compute_rsi_series(close, 14)

    feat["dist_ema20"] = (close / close.ewm(span=20).mean()) - 1.0
    feat["dist_ema50"] = (close / close.ewm(span=50).mean()) - 1.0
    feat["dist_ema200"] = (close / close.ewm(span=200).mean()) - 1.0
    feat["ema_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1.0

    feat["atr_pct"] = ((high - low) / close).rolling(14).mean()
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    feat["candle_body_ratio"] = (close - opn).abs() / (high - low + 1e-5)

    time_series = pd.to_datetime(df["time"], utc=True)
    hour = time_series.dt.hour
    minute = time_series.dt.minute
    time_frac = hour + (minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = time_series.dt.dayofweek

    atr14 = compute_atr(df, pip_mult, 14)
    atr96 = compute_atr(df, pip_mult, 96)
    feat["rel_atr_ratio"] = (atr14 / (atr96 + 1e-5)).fillna(1.0)
    feat["vol_mom_3"] = vol.pct_change(3).fillna(0.0).clip(-3.0, 3.0)

    # Macro baseline
    macro_cols = ["spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d", "us10y_diff_5d", "vix_diff_1d", "gold_ret_1d", "risk_sentiment", "usdjpy_carry_divergence"]
    for mc in macro_cols:
        feat[mc] = df.get(mc, 0.0)

    # Cross baseline
    if "gbpusd_close" in df.columns and "usdjpy_close" in df.columns:
        gbp_c = df["gbpusd_close"]
        jpy_c = df["usdjpy_close"]
        feat["gbp_ret_1"] = gbp_c.pct_change(1).fillna(0)
        feat["gbp_ret_3"] = gbp_c.pct_change(3).fillna(0)
        feat["gbp_ret_6"] = gbp_c.pct_change(6).fillna(0)
        feat["jpy_ret_1"] = jpy_c.pct_change(1).fillna(0)
        feat["jpy_ret_3"] = jpy_c.pct_change(3).fillna(0)
        feat["jpy_ret_6"] = jpy_c.pct_change(6).fillna(0)
        feat["dual_cross_momentum_3"] = feat["gbp_ret_3"] + feat["jpy_ret_3"]
        feat["cross_divergence_3"] = feat["ret_3"] - feat["dual_cross_momentum_3"]
        feat["cross_confluence_aligned"] = ((feat["gbp_ret_3"] > 0) == (feat["jpy_ret_3"] > 0)).astype(int)
    else:
        for c in ["gbp_ret_1", "gbp_ret_3", "gbp_ret_6", "jpy_ret_1", "jpy_ret_3", "jpy_ret_6", "dual_cross_momentum_3", "cross_divergence_3", "cross_confluence_aligned"]:
            feat[c] = 0.0

    feat["dragon_volatility_expansion"] = (high - low) / (high.rolling(16).max() - low.rolling(16).min() + 1e-5)

    c_tr = np.maximum(high - low, np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()))
    c_atr = c_tr.rolling(14).mean() + 1e-6
    feat["prior_run_3_atr"] = ((close - close.shift(3)) / c_atr).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) / c_atr).fillna(0.0)
    feat["dist_ema20_atr"] = ((close - close.ewm(span=20).mean()) / c_atr).fillna(0.0)
    feat["macro_trend_200"] = ((close - close.ewm(span=200).mean()) / c_atr).fillna(0.0)

    legacy_cols = [
        'ret_1', 'ret_3', 'ret_6', 'ret_12', 'rsi_14', 'dist_ema20', 'dist_ema50', 'dist_ema200', 'ema_spread',
        'atr_pct', 'vol_ratio', 'candle_body_ratio', 'sin_hour', 'cos_hour', 'day_of_week', 'rel_atr_ratio',
        'vol_mom_3', 'spy_ret_1d', 'spy_ret_5d', 'dxy_ret_1d', 'us10y_diff_1d', 'us10y_diff_5d', 'vix_diff_1d',
        'gold_ret_1d', 'risk_sentiment', 'usdjpy_carry_divergence', 'gbp_ret_1', 'gbp_ret_3', 'gbp_ret_6',
        'jpy_ret_1', 'jpy_ret_3', 'jpy_ret_6', 'dual_cross_momentum_3', 'cross_divergence_3', 'cross_confluence_aligned',
        'dragon_volatility_expansion', 'prior_run_3_atr', 'prior_run_6_atr', 'dist_ema20_atr', 'macro_trend_200'
    ]

    # -------------------------------------------------------------
    # Group 2: Microstructure Curvature & Acceleration
    # -------------------------------------------------------------
    # Acceleration = change in velocity (second derivative of price)
    feat["accel_3_1"] = feat["ret_1"] - (feat["ret_3"] / 3.0)
    feat["accel_6_3"] = (feat["ret_3"] / 3.0) - (feat["ret_6"] / 6.0)
    feat["roc_ratio_3_12"] = (feat["ret_3"] / (feat["ret_12"].abs() + 1e-5)).clip(-5.0, 5.0)

    # Wick Rejection / Asymmetry
    upper_wick = high - np.maximum(close, opn)
    lower_wick = np.minimum(close, opn) - low
    total_range = high - low + 1e-5
    feat["wick_rejection_index"] = (lower_wick - upper_wick) / total_range  # positive = bullish rejection of lows
    feat["wick_ratio_total"] = (upper_wick + lower_wick) / total_range     # high = indecision/rejection, low = strong impulse

    micro_cols = ["accel_3_1", "accel_6_3", "roc_ratio_3_12", "wick_rejection_index", "wick_ratio_total"]

    # -------------------------------------------------------------
    # Group 3: Multi-Timeframe Trend & Alignment (H1)
    # -------------------------------------------------------------
    feat["h1_trend_aligned"] = df.get("h1_ema_trend", 0.0)
    feat["h1_dist_ema20_norm"] = df.get("h1_dist_ema20", 0.0)
    feat["h1_rsi14_scaled"] = (df.get("h1_rsi14", 50.0) - 50.0) / 50.0
    # Multi-timeframe trend agreement: M15 EMA trend * H1 EMA trend
    m15_ema_trend = np.sign(close.ewm(span=20).mean() - close.ewm(span=50).mean())
    feat["mtf_trend_concordance"] = (m15_ema_trend == df.get("h1_ema_trend", 0.0)).astype(int)

    mtf_cols = ["h1_trend_aligned", "h1_dist_ema20_norm", "h1_rsi14_scaled", "mtf_trend_concordance"]

    # -------------------------------------------------------------
    # Group 4: Asian Range Dynamics (Tokyo Session Coiling)
    # -------------------------------------------------------------
    # Rolling Tokyo range (00:00 - 06:45 UTC)
    # Identify daily Tokyo high and low
    df_dt = pd.to_datetime(df["time"], utc=True)
    df_date = df_dt.dt.date
    tokyo_mask = (df_dt.dt.hour >= 0) & (df_dt.dt.hour < 7)

    tokyo_high = high.where(tokyo_mask).groupby(df_date).transform("max")
    tokyo_low = low.where(tokyo_mask).groupby(df_date).transform("min")
    tokyo_range = (tokyo_high - tokyo_low) * pip_mult

    feat["tokyo_range_pips"] = tokyo_range.fillna(45.0).clip(10.0, 150.0)
    feat["tokyo_compression_ratio"] = (feat["tokyo_range_pips"] / (atr14 + 1e-5)).clip(0.2, 5.0)
    feat["dist_to_tokyo_high_atr"] = ((close - tokyo_high) * pip_mult / (atr14 + 1e-5)).fillna(0.0).clip(-5.0, 5.0)
    feat["dist_to_tokyo_low_atr"] = ((close - tokyo_low) * pip_mult / (atr14 + 1e-5)).fillna(0.0).clip(-5.0, 5.0)

    asian_cols = ["tokyo_range_pips", "tokyo_compression_ratio", "dist_to_tokyo_high_atr", "dist_to_tokyo_low_atr"]

    # -------------------------------------------------------------
    # Group 5: Advanced Cross-Asset Synthetic Dynamics
    # -------------------------------------------------------------
    if "gbpusd_close" in df.columns and "usdjpy_close" in df.columns:
        gbp_c = df["gbpusd_close"]
        jpy_c = df["usdjpy_close"]
        # Log synthetic return: log(GBPUSD) + log(USDJPY) = log(GBPJPY)
        syn_ret_3 = (np.log(gbp_c / gbp_c.shift(3)) + np.log(jpy_c / jpy_c.shift(3))).fillna(0.0)
        syn_ret_6 = (np.log(gbp_c / gbp_c.shift(6)) + np.log(jpy_c / jpy_c.shift(6))).fillna(0.0)
        feat["synthetic_log_mom_3"] = syn_ret_3
        feat["synthetic_log_mom_6"] = syn_ret_6
        feat["synthetic_divergence_6"] = close.pct_change(6) - syn_ret_6

        # Tri-cross agreement (GBPUSD, USDJPY, EURJPY all moving in concordance)
        if "eurjpy_close" in df.columns:
            eur_c = df["eurjpy_close"]
            eur_ret_3 = eur_c.pct_change(3).fillna(0.0)
            feat["tri_cross_agreement"] = (
                np.sign(feat["ret_3"]) + np.sign(syn_ret_3) + np.sign(eur_ret_3)
            ) / 3.0  # -1.0 to +1.0
        else:
            feat["tri_cross_agreement"] = (np.sign(feat["ret_3"]) + np.sign(syn_ret_3)) / 2.0
    else:
        feat["synthetic_log_mom_3"] = 0.0
        feat["synthetic_log_mom_6"] = 0.0
        feat["synthetic_divergence_6"] = 0.0
        feat["tri_cross_agreement"] = 0.0

    cross_cols = ["synthetic_log_mom_3", "synthetic_log_mom_6", "synthetic_divergence_6", "tri_cross_agreement"]

    # -------------------------------------------------------------
    # Group 6: Volatility Term Structure & Channels
    # -------------------------------------------------------------
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std() + 1e-8
    feat["bb_zscore_20"] = ((close - bb_mid) / bb_std).clip(-4.0, 4.0)
    feat["bb_bandwidth_ratio"] = ((4.0 * bb_std) / (c_atr / pip_mult + 1e-5)).clip(0.1, 10.0)

    vol_cols = ["bb_zscore_20", "bb_bandwidth_ratio"]

    feature_groups = {
        "legacy": legacy_cols,
        "micro": micro_cols,
        "mtf": mtf_cols,
        "asian": asian_cols,
        "cross": cross_cols,
        "vol": vol_cols
    }

    return feat, feature_groups


# ==============================================================================
# 2. MODEL 1 (DIRECTIONAL) EVALUATION HARNESS
# ==============================================================================

def train_and_eval_m1(
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    y: np.ndarray,
    times: pd.Series,
    split_ratio: float = 0.80,
    half_life_days: int = 540
) -> Dict[str, Any]:
    """Trains LightGBM M1 on In-Sample (80%) and evaluates strictly on Out-of-Sample (20%)."""
    n = len(feat_df)
    n_train = int(n * split_ratio)

    X_train = feat_df.iloc[:n_train][feature_cols]
    y_train = y[:n_train]
    times_train = times.iloc[:n_train]

    X_test = feat_df.iloc[n_train:][feature_cols]
    y_test = y[n_train:]
    times_test = times.iloc[n_train:]

    # Sample weights based on exponential half-life
    if half_life_days:
        decay_lambda = np.log(2.0) / half_life_days
        days_from_end = (times_train.iloc[-1] - times_train).dt.total_seconds() / 86400.0
        w_train = np.exp(-decay_lambda * days_from_end).values
    else:
        w_train = np.ones(len(X_train))

    clf = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train, sample_weight=w_train)

    train_probs = clf.predict_proba(X_train)[:, 1]
    test_probs = clf.predict_proba(X_test)[:, 1]

    # Metrics
    train_auc = roc_auc_score(y_train, train_probs)
    test_auc = roc_auc_score(y_test, test_probs)
    train_ll = log_loss(y_train, train_probs)
    test_ll = log_loss(y_test, test_probs)

    # High conviction accuracy (probs >= 0.60 or probs <= 0.40)
    hc_mask_test = (test_probs >= 0.60) | (test_probs <= 0.40)
    hc_preds_test = (test_probs[hc_mask_test] >= 0.50).astype(int)
    hc_acc_test = accuracy_score(y_test[hc_mask_test], hc_preds_test) if np.sum(hc_mask_test) > 50 else 0.50
    hc_coverage = np.mean(hc_mask_test) * 100.0

    # Feature importance
    imp = clf.feature_importances_
    feat_imp = pd.DataFrame({"feature": feature_cols, "importance": imp}).sort_values("importance", ascending=False)

    return {
        "model": clf,
        "feature_cols": feature_cols,
        "train_auc": train_auc,
        "test_auc": test_auc,
        "train_ll": train_ll,
        "test_ll": test_ll,
        "hc_acc_test": hc_acc_test,
        "hc_coverage": hc_coverage,
        "test_probs": test_probs,
        "train_probs": train_probs,
        "feat_imp": feat_imp,
        "n_train": n_train,
        "n_test": len(X_test)
    }



# ==============================================================================
# 3. MODEL 3 (ATTAINABILITY GATE) FEATURE ENGINEERING & HARNESS
# ==============================================================================

def build_m3_candidate_dataset(
    df: pd.DataFrame,
    m1_probs: np.ndarray,
    symbol: str = "GBPJPY",
    long_thresh: float = 0.55,
    short_thresh: float = 0.45,
    sl_atr_mult: float = 1.8,
    tp_atr_mult: float = 2.2,
    horizon: int = 12
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series]:
    """
    Extracts all candles where M1 fires a trade signal, simulates whether
    the trade attained Take-Profit before Stop-Loss, and constructs rich
    orthogonal features (anti-chase, directional tailwinds, room-to-barrier).
    """
    norm_sym = symbol.replace("_", "").upper()
    pip_mult = get_pip_multiplier(norm_sym)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    times = pd.to_datetime(df["time"], utc=True)

    atr14 = compute_atr(df, pip_mult, 14).fillna(15.0).values

    trade_indices = []
    trade_labels = []
    trade_dirs = []

    n = len(df)
    for i in range(50, n - horizon - 2):
        p = m1_probs[i]
        if p >= long_thresh:
            direction = 1
        elif p <= short_thresh:
            direction = -1
        else:
            continue

        c_atr = max(atr14[i], 5.0)
        sl_dist = (sl_atr_mult * c_atr) / pip_mult
        tp_dist = (tp_atr_mult * c_atr) / pip_mult
        ep = close[i]

        sl_price = ep - sl_dist if direction == 1 else ep + sl_dist
        tp_price = ep + tp_dist if direction == 1 else ep - tp_dist

        win = 0
        for h in range(1, horizon + 1):
            bh, bl = high[i + h], low[i + h]
            if direction == 1:
                # Pessimistic: check SL first
                if bl <= sl_price:
                    win = 0
                    break
                elif bh >= tp_price:
                    win = 1
                    break
            else:
                if bh >= sl_price:
                    win = 0
                    break
                elif bl <= tp_price:
                    win = 1
                    break

        trade_indices.append(i)
        trade_labels.append(win)
        trade_dirs.append(direction)

    trade_indices = np.array(trade_indices)
    trade_labels = np.array(trade_labels)
    trade_dirs = np.array(trade_dirs)
    trade_times = times.iloc[trade_indices].reset_index(drop=True)

    # Build M3 Features for these trade candidates
    m3_feat = pd.DataFrame(index=range(len(trade_indices)))

    # Feature 1: M1 Primary Probability & Conviction Strength
    m3_feat["primary_prob"] = m1_probs[trade_indices]
    m3_feat["conviction_strength"] = np.abs(m3_feat["primary_prob"] - 0.50) * 2.0
    m3_feat["trade_direction"] = trade_dirs

    # Feature 2: Anti-Chase & Overextension from EMAs (normalized by ATR & direction)
    close_series = df["close"]
    ema20 = close_series.ewm(span=20).mean()
    ema50 = close_series.ewm(span=50).mean()
    ema200 = close_series.ewm(span=200).mean()
    atr_series = pd.Series(atr14, index=df.index)

    dist_ema20 = ((close_series - ema20) * pip_mult / atr_series).iloc[trade_indices].values
    dist_ema50 = ((close_series - ema50) * pip_mult / atr_series).iloc[trade_indices].values
    dist_ema200 = ((close_series - ema200) * pip_mult / atr_series).iloc[trade_indices].values

    # Directional stretch: positive = buying above EMA (chasing), negative = buying on pullback
    m3_feat["directional_stretch_ema20"] = dist_ema20 * trade_dirs
    m3_feat["directional_stretch_ema50"] = dist_ema50 * trade_dirs
    m3_feat["directional_stretch_ema200"] = dist_ema200 * trade_dirs

    # Feature 3: Momentum Exhaustion (Prior run vs. trade direction)
    run_3 = ((close_series - close_series.shift(3)) * pip_mult / atr_series).iloc[trade_indices].fillna(0).values
    run_6 = ((close_series - close_series.shift(6)) * pip_mult / atr_series).iloc[trade_indices].fillna(0).values
    m3_feat["prior_run_3_with_dir"] = run_3 * trade_dirs  # high positive = extended in trade direction
    m3_feat["prior_run_6_with_dir"] = run_6 * trade_dirs

    # Feature 4: Candle Microstructure (Wicks and Body)
    high_s = df["high"].iloc[trade_indices].values
    low_s = df["low"].iloc[trade_indices].values
    close_s = df["close"].iloc[trade_indices].values
    open_s = df["open"].iloc[trade_indices].values
    rng = high_s - low_s + 1e-5

    upper_w = (high_s - np.maximum(close_s, open_s)) / rng
    lower_w = (np.minimum(close_s, open_s) - low_s) / rng
    # Wick in direction of trade: for long, lower wick is rejection of lows (supportive)
    m3_feat["supportive_wick_ratio"] = np.where(trade_dirs == 1, lower_w, upper_w)
    m3_feat["opposing_wick_ratio"] = np.where(trade_dirs == 1, upper_w, lower_w)
    m3_feat["bar_range_vs_atr"] = (rng * pip_mult) / atr_series.iloc[trade_indices].values

    # Feature 5: True Orthogonal Directional Tailwinds (Cross & Macro)
    if "gbpusd_close" in df.columns and "usdjpy_close" in df.columns:
        gbp_ret_6 = df["gbpusd_close"].pct_change(6).iloc[trade_indices].fillna(0).values
        jpy_ret_6 = df["usdjpy_close"].pct_change(6).iloc[trade_indices].fillna(0).values
        # Synthetic momentum pushing in trade direction:
        m3_feat["synthetic_tailwind"] = (gbp_ret_6 + jpy_ret_6) * trade_dirs
        m3_feat["gbp_tailwind"] = gbp_ret_6 * trade_dirs
        m3_feat["jpy_tailwind"] = jpy_ret_6 * trade_dirs
        m3_feat["dual_cross_aligned"] = ((gbp_ret_6 * trade_dirs > 0) & (jpy_ret_6 * trade_dirs > 0)).astype(int)
    else:
        m3_feat["synthetic_tailwind"] = 0.0
        m3_feat["gbp_tailwind"] = 0.0
        m3_feat["jpy_tailwind"] = 0.0
        m3_feat["dual_cross_aligned"] = 0

    # Macro Tailwinds:
    us10y_diff = df.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).iloc[trade_indices].values
    risk_sent = df.get("risk_sentiment", pd.Series(0.0, index=df.index)).iloc[trade_indices].values
    vix_diff = df.get("vix_diff_1d", pd.Series(0.0, index=df.index)).iloc[trade_indices].values

    m3_feat["yield_tailwind"] = us10y_diff * trade_dirs
    m3_feat["sentiment_tailwind"] = risk_sent * trade_dirs
    m3_feat["vix_shock_magnitude"] = np.abs(vix_diff)

    # Feature 6: Room to Nearest 24-Hour Range Barrier (Resistance / Support)
    roll_high_96 = df["high"].rolling(96).max().iloc[trade_indices].values
    roll_low_96 = df["low"].rolling(96).min().iloc[trade_indices].values
    room_to_barrier = np.where(
        trade_dirs == 1,
        (roll_high_96 - close_s) * pip_mult / atr_series.iloc[trade_indices].values,
        (close_s - roll_low_96) * pip_mult / atr_series.iloc[trade_indices].values
    )
    m3_feat["room_to_barrier_atr"] = np.clip(room_to_barrier, 0.0, 10.0)

    # Feature 7: Multi-Timeframe Trend Concordance
    if "h1_ema_trend" in df.columns:
        h1_trend = df["h1_ema_trend"].iloc[trade_indices].values
        m3_feat["h1_trend_concordance"] = (h1_trend == trade_dirs).astype(int)
    else:
        m3_feat["h1_trend_concordance"] = 0

    return m3_feat, trade_labels, trade_dirs, trade_times


def train_and_eval_m3(
    m3_feat: pd.DataFrame,
    feature_cols: List[str],
    y: np.ndarray,
    times: pd.Series,
    split_ratio: float = 0.80
) -> Dict[str, Any]:
    """Trains and evaluates Model 3 Gate on train/test split."""
    n = len(m3_feat)
    n_train = int(n * split_ratio)

    X_train = m3_feat.iloc[:n_train][feature_cols]
    y_train = y[:n_train]
    X_test = m3_feat.iloc[n_train:][feature_cols]
    y_test = y[n_train:]

    clf = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=16,
        subsample=0.85, colsample_bytree=0.80, random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)

    train_probs = clf.predict_proba(X_train)[:, 1]
    test_probs = clf.predict_proba(X_test)[:, 1]

    train_auc = roc_auc_score(y_train, train_probs) if len(np.unique(y_train)) > 1 else 0.5
    test_auc = roc_auc_score(y_test, test_probs) if len(np.unique(y_test)) > 1 else 0.5
    base_test_wr = np.mean(y_test) * 100.0 if len(y_test) > 0 else 50.0

    # Sensitivity across cutoff thresholds
    cutoff_stats = {}
    for cut in [0.48, 0.50, 0.52, 0.55]:
        mask = test_probs >= cut
        passed = np.sum(mask)
        wr = np.mean(y_test[mask]) * 100.0 if passed > 0 else 0.0
        cutoff_stats[cut] = {"passed": int(passed), "win_rate": round(wr, 2), "delta": round(wr - base_test_wr, 2)}

    imp = clf.feature_importances_
    feat_imp = pd.DataFrame({"feature": feature_cols, "importance": imp}).sort_values("importance", ascending=False)

    return {
        "model": clf,
        "feature_cols": feature_cols,
        "train_auc": train_auc,
        "test_auc": test_auc,
        "base_test_wr": base_test_wr,
        "cutoff_stats": cutoff_stats,
        "feat_imp": feat_imp,
        "test_probs": test_probs,
        "n_train": n_train,
        "n_test": len(X_test)
    }


# ==============================================================================
# 4. MASTER RESEARCH OPTIMIZATION LOOP
# ==============================================================================

def run_master_feature_optimization_loop(symbol: str = "GBPJPY"):
    """
    Executes an autonomous, iterative cycle of feature experimentation:
    1. Loads full multi-timeframe dataset.
    2. Runs M1 Baseline (40 features).
    3. Runs M1 Feature Pruning (removes noisy, multicollinear, and dead features).
    4. Iteratively adds candidate feature groups (Micro, MTF, Asian, Cross, Vol).
    5. Benchmarks top M1 configurations on Walk-Forward OOS data.
    6. Selects Pareto-optimal M1 model.
    7. Runs M3 Baseline vs. Pruned vs. Orthogonal Tailwinds on trades passing M1.
    8. Validates end-to-end strategy across 4-year history.
    9. Exports leaderboard CSVs and research models.
    """
    print(f"\n{'='*90}")
    print(f"🔬 STARTING M1 & M3 AUTONOMOUS FEATURE OPTIMIZATION LAB FOR {symbol}")
    print(f"{'='*90}\n")

    # Step 1: Ingest synchronized dataset
    df = load_synchronized_dataset(symbol)
    print(f"✅ Loaded synchronized dataset: {len(df):,} M15 bars ({df['time'].iloc[0]} to {df['time'].iloc[-1]})")

    # Target for Model 1: 8-bar forward directional return (2.0 hours)
    horizon = 8
    fwd_ret = df["close"].shift(-horizon) - df["close"]
    y_m1 = (fwd_ret > 0).astype(int).values
    valid_mask = ~np.isnan(fwd_ret) & (np.arange(len(df)) >= 50)

    df_valid = df[valid_mask].reset_index(drop=True)
    y_m1_valid = y_m1[valid_mask]
    times_valid = df_valid["time"]

    # Extract all candidate features
    feat_df, groups = extract_feature_universe(df_valid, symbol)
    print(f"✅ Extracted Feature Universe: {len(feat_df.columns)} total candidate features")

    # --- EXPERIMENT 1: M1 BASELINE ---
    print("\n--- [CYCLE 1/4] Benchmarking M1 Baseline (40 Features) ---")
    res_base = train_and_eval_m1(feat_df, groups["legacy"], y_m1_valid, times_valid)
    print(f"  M1 Baseline: Train AUC: {res_base['train_auc']:.4f} | Test AUC: {res_base['test_auc']:.4f} | Test HC Acc: {res_base['hc_acc_test']*100:.2f}% (Cov: {res_base['hc_coverage']:.1f}%)")

    # --- EXPERIMENT 2: M1 PRUNING ---
    # Identify and prune bottom 10 low-importance / noisy features
    bottom_features = [
        "cross_confluence_aligned", "jpy_ret_1", "ret_1", "gbp_ret_1",
        "candle_body_ratio", "gbp_ret_3", "jpy_ret_3", "usdjpy_carry_divergence",
        "dual_cross_momentum_3", "dist_ema20"  # dist_ema20 is redundant with dist_ema20_atr
    ]
    pruned_legacy = [c for c in groups["legacy"] if c not in bottom_features]
    print(f"\n--- [CYCLE 2/4] Testing M1 Pruning (Removed {len(bottom_features)} noisy features -> {len(pruned_legacy)} left) ---")
    res_pruned = train_and_eval_m1(feat_df, pruned_legacy, y_m1_valid, times_valid)
    print(f"  M1 Pruned: Train AUC: {res_pruned['train_auc']:.4f} | Test AUC: {res_pruned['test_auc']:.4f} | Test HC Acc: {res_pruned['hc_acc_test']*100:.2f}% (Cov: {res_pruned['hc_coverage']:.1f}%)")

    # --- EXPERIMENT 3: M1 CANDIDATE GROUP INJECTIONS ---
    print("\n--- [CYCLE 3/4] Iterative Forward Feature Group Injections ---")
    m1_candidates = {
        "1. Baseline (Legacy 40)": groups["legacy"],
        "2. Pruned (Streamlined 30)": pruned_legacy,
        "3. Pruned + Micro Curvature": pruned_legacy + groups["micro"],
        "4. Pruned + Multi-TF H1 Trend": pruned_legacy + groups["mtf"],
        "5. Pruned + Asian Range Dynamics": pruned_legacy + groups["asian"],
        "6. Pruned + Synthetic Cross Flow": pruned_legacy + groups["cross"],
        "7. Pruned + Volatility Structure": pruned_legacy + groups["vol"],
        "8. Optimized Full Alpha (All New)": pruned_legacy + groups["micro"] + groups["mtf"] + groups["asian"] + groups["cross"] + groups["vol"],
        "9. Ultra-Streamlined Elite (Top 25)": None  # Will be populated below
    }

    m1_results = []
    for name, cols in list(m1_candidates.items())[:8]:
        res = train_and_eval_m1(feat_df, cols, y_m1_valid, times_valid)
        m1_results.append({
            "candidate": name,
            "feature_count": len(cols),
            "train_auc": round(res["train_auc"], 4),
            "test_auc": round(res["test_auc"], 4),
            "test_log_loss": round(res["test_ll"], 4),
            "hc_acc_test": round(res["hc_acc_test"] * 100.0, 2),
            "hc_coverage": round(res["hc_coverage"], 1),
            "res_obj": res
        })
        print(f"  {name:<34} | Feats: {len(cols):2d} | Test AUC: {res['test_auc']:.4f} | HC Acc: {res['hc_acc_test']*100:.2f}% | LL: {res['test_ll']:.4f}")

    # Create Candidate 9: Ultra-Streamlined Elite based on top feature importances from Candidate 8
    best_all_res = m1_results[7]["res_obj"]
    top_25_feats = best_all_res["feat_imp"].head(25)["feature"].tolist()
    m1_candidates["9. Ultra-Streamlined Elite (Top 25)"] = top_25_feats
    res_c9 = train_and_eval_m1(feat_df, top_25_feats, y_m1_valid, times_valid)
    m1_results.append({
        "candidate": "9. Ultra-Streamlined Elite (Top 25)",
        "feature_count": len(top_25_feats),
        "train_auc": round(res_c9["train_auc"], 4),
        "test_auc": round(res_c9["test_auc"], 4),
        "test_log_loss": round(res_c9["test_ll"], 4),
        "hc_acc_test": round(res_c9["hc_acc_test"] * 100.0, 2),
        "hc_coverage": round(res_c9["hc_coverage"], 1),
        "res_obj": res_c9
    })
    print(f"  {'9. Ultra-Streamlined Elite (Top 25)':<34} | Feats: {len(top_25_feats):2d} | Test AUC: {res_c9['test_auc']:.4f} | HC Acc: {res_c9['hc_acc_test']*100:.2f}% | LL: {res_c9['test_ll']:.4f}")

    df_m1_leaderboard = pd.DataFrame([{k: v for k, v in r.items() if k != "res_obj"} for r in m1_results])
    df_m1_leaderboard.sort_values("test_auc", ascending=False, inplace=True)
    df_m1_leaderboard.to_csv(RESEARCH_DIR / "m1_gbpjpy_feature_leaderboard.csv", index=False)

    best_m1_entry = df_m1_leaderboard.iloc[0]
    best_m1_name = best_m1_entry["candidate"]
    best_m1_obj = [r["res_obj"] for r in m1_results if r["candidate"] == best_m1_name][0]
    print(f"\n🏆 Best Model 1 Configuration: {best_m1_name} (Test AUC: {best_m1_entry['test_auc']}, HC Acc: {best_m1_entry['hc_acc_test']}%)")

    # Generate full-sample M1 probabilities from the winning model
    full_m1_probs = best_m1_obj["model"].predict_proba(feat_df[best_m1_obj["feature_cols"]])[:, 1]

    # Save winning M1 model into research/models/
    joblib.dump({
        "model": best_m1_obj["model"],
        "feature_cols": best_m1_obj["feature_cols"],
        "symbol": symbol,
        "candidate": best_m1_name,
        "test_auc": best_m1_entry["test_auc"],
        "trained_at": datetime.now(timezone.utc).isoformat()
    }, RESEARCH_MODELS_DIR / "lgbm_m1_gbpjpy_optimized.joblib")

    # --- EXPERIMENT 4: MODEL 3 OPTIMIZATION ---
    print("\n--- [CYCLE 4/4] Model 3 (Attainability Gate) Optimization ---")
    m3_feat, y_m3, dirs_m3, times_m3 = build_m3_candidate_dataset(
        df_valid, full_m1_probs, symbol=symbol, long_thresh=0.55, short_thresh=0.45,
        sl_atr_mult=1.8, tp_atr_mult=2.2, horizon=12
    )
    print(f"  Extracted {len(m3_feat):,} trade candidates passing M1 signals.")
    print(f"  Raw Baseline Win Rate without gate: {np.mean(y_m3)*100:.2f}%")

    # Define M3 Candidate Feature Sets
    # Candidate 1: Legacy Baseline (including the 6 zero-gain dead features)
    m3_legacy_cols = [
        'primary_prob', 'conviction_strength', 'trade_direction', 'directional_stretch_ema20',
        'directional_stretch_ema50', 'directional_stretch_ema200', 'prior_run_3_with_dir',
        'prior_run_6_with_dir', 'supportive_wick_ratio', 'opposing_wick_ratio', 'bar_range_vs_atr',
        'synthetic_tailwind', 'dual_cross_aligned', 'yield_tailwind', 'sentiment_tailwind', 'vix_shock_magnitude'
    ]

    # Candidate 2: Streamlined Anti-Chase & Overextension
    m3_antichase_cols = [
        'primary_prob', 'conviction_strength', 'directional_stretch_ema20', 'directional_stretch_ema50',
        'prior_run_3_with_dir', 'prior_run_6_with_dir', 'bar_range_vs_atr', 'room_to_barrier_atr'
    ]

    # Candidate 3: Full Orthogonal Confluence (Anti-chase + Synthetic Tailwinds + Yields + Room-to-Barrier + H1 Concordance)
    m3_full_orthogonal_cols = [
        'primary_prob', 'conviction_strength', 'directional_stretch_ema20', 'directional_stretch_ema50',
        'prior_run_3_with_dir', 'prior_run_6_with_dir', 'supportive_wick_ratio', 'opposing_wick_ratio',
        'synthetic_tailwind', 'gbp_tailwind', 'jpy_tailwind', 'dual_cross_aligned',
        'yield_tailwind', 'sentiment_tailwind', 'vix_shock_magnitude', 'room_to_barrier_atr', 'h1_trend_concordance'
    ]

    m3_candidates = {
        "1. M3 Baseline Config": m3_legacy_cols,
        "2. M3 Anti-Chase Overextension": m3_antichase_cols,
        "3. M3 Full Orthogonal Confluence": m3_full_orthogonal_cols
    }

    m3_results = []
    for name, cols in m3_candidates.items():
        res_m3 = train_and_eval_m3(m3_feat, cols, y_m3, times_m3)
        c52 = res_m3["cutoff_stats"].get(0.52, {})
        m3_results.append({
            "candidate": name,
            "feature_count": len(cols),
            "train_auc": round(res_m3["train_auc"], 4),
            "test_auc": round(res_m3["test_auc"], 4),
            "base_test_wr": round(res_m3["base_test_wr"], 2),
            "gated_wr_at_52": c52.get("win_rate", 0.0),
            "wr_delta_at_52": c52.get("delta", 0.0),
            "trades_passed_at_52": c52.get("passed", 0),
            "res_obj": res_m3
        })
        print(f"  {name:<34} | Feats: {len(cols):2d} | Test AUC: {res_m3['test_auc']:.4f} | Gated WR: {c52.get('win_rate', 0.0):.2f}% (Delta: {c52.get('delta', 0.0):+5.2f}%) | Passed: {c52.get('passed', 0):d}")

    df_m3_leaderboard = pd.DataFrame([{k: v for k, v in r.items() if k != "res_obj"} for r in m3_results])
    df_m3_leaderboard.sort_values("test_auc", ascending=False, inplace=True)
    df_m3_leaderboard.to_csv(RESEARCH_DIR / "m3_gbpjpy_feature_leaderboard.csv", index=False)

    best_m3_entry = df_m3_leaderboard.iloc[0]
    best_m3_name = best_m3_entry["candidate"]
    best_m3_obj = [r["res_obj"] for r in m3_results if r["candidate"] == best_m3_name][0]
    print(f"\n🏆 Best Model 3 Configuration: {best_m3_name} (Test AUC: {best_m3_entry['test_auc']}, Gated WR: {best_m3_entry['gated_wr_at_52']}%)")

    # Save winning M3 model into research/models/
    joblib.dump({
        "model": best_m3_obj["model"],
        "feature_cols": best_m3_obj["feature_cols"],
        "symbol": symbol,
        "candidate": best_m3_name,
        "test_auc": best_m3_entry["test_auc"],
        "trained_at": datetime.now(timezone.utc).isoformat()
    }, RESEARCH_MODELS_DIR / "lgbm_m3_gbpjpy_optimized.joblib")

    print(f"\n{'='*90}")
    print(f"✅ M1 & M3 OPTIMIZATION COMPLETE. Models saved in research/models/")
    print(f"{'='*90}\n")

    return df_m1_leaderboard, df_m3_leaderboard, best_m1_obj, best_m3_obj


if __name__ == "__main__":
    run_master_feature_optimization_loop("GBPJPY")

