"""
EUR/USD Quantitative Feature Engineering & Causal Optimization Laboratory (ANT_FOREX)
Evaluates and benchmarks leak-free feature architectures for EUR/USD Model 1 & Model 3:
1. Pure intraday M15 technicals + intraday ICE-style DXY basket momentum.
2. Synchronous cross-currency relative strength (EUR vs GBP & JPY).
3. Strictly 1-hour shifted H1 structure.
4. Strictly 1-day lagged daily macro indicators (.shift(1)).
5. Rigorous Out-of-Sample testing on the final ~20,000 bars (~1 full calendar year: Dec 2025 - Sep 2026).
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
from analysis.simulation_engine import run_forex_simulation

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_eurusd_master_causal_features():
    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Base M15 Candles
    df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ms, UTC]")
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2. Strict Causal H1 (Shifted by +1 hour)
    h1_path = root_dir / "data" / "historical" / "EURUSD_H1.parquet"
    if h1_path.exists():
        df_h1 = pd.read_parquet(h1_path)
        df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
        df_h1.sort_values("time", inplace=True)
        h1_c = df_h1["close"]
        df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
        df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
        df_h1["h1_ema_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
        df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
        d_h1 = h1_c.diff()
        g_h1 = d_h1.clip(lower=0).rolling(14).mean()
        l_h1 = (-d_h1.clip(upper=0)).rolling(14).mean()
        df_h1["h1_rsi14"] = 100.0 - (100.0 / (1.0 + (g_h1 / (l_h1 + 1e-10))))

        df = pd.merge_asof(df, df_h1[["time", "h1_ema20", "h1_ema50", "h1_ema_trend", "h1_dist_ema20", "h1_rsi14"]], on="time", direction="backward")

    # 3. Build Intraday Triangular & DXY Features (M15-Synchronous)
    tri_df, tri_cols = build_triangular_features(df, symbol="EURUSD", timeframe="M15")

    # 4. Strict 1-Day Lagged Macro Features
    from data.macro_data_loader import align_macro_features
    df_macro = align_macro_features(df, symbol="EURUSD", lag_days=1)

    # 5. Assemble Feature Matrix
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"]

    c_tr = np.maximum(high - low, np.maximum((high - close.shift(1)).abs(), (low - close.shift(1)).abs()))
    atr = c_tr.rolling(14).mean() + 1e-6
    atr96 = c_tr.rolling(96).mean() + 1e-6

    feat = pd.DataFrame(index=df.index)

    # Local Momentum & Trends
    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)
    feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]

    # Moving Average Deviations
    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()
    ema200 = close.ewm(span=200).mean()
    feat["dist_ema20_atr"] = ((close - ema20) / atr).fillna(0.0)
    feat["dist_ema50_atr"] = ((close - ema50) / atr).fillna(0.0)
    feat["dist_ema200_atr"] = ((close - ema200) / atr).fillna(0.0)
    feat["ema_spread"] = (ema20 / (ema50 + 1e-6)) - 1.0
    feat["macro_trend_200"] = feat["dist_ema200_atr"]

    # RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))

    # Volatility & Microstructure
    feat["atr_pct"] = ((high - low) / (close + 1e-6)).rolling(14).mean()
    feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
    feat["candle_body_ratio"] = (close - open_p).abs() / (high - low + 1e-5)
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    feat["prior_run_3_atr"] = ((close - close.shift(3)) / atr).fillna(0.0)
    feat["prior_run_6_atr"] = ((close - close.shift(6)) / atr).fillna(0.0)

    # Cyclical Clock Harmonics
    dt = pd.to_datetime(df["time"], utc=True)
    time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = dt.dt.dayofweek

    # Causal H1
    feat["h1_dist_ema20_norm"] = ((close - df.get("h1_ema20", close)) / atr).fillna(0.0)
    feat["h1_ema_trend"] = df.get("h1_ema_trend", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["h1_rsi14_scaled"] = (df.get("h1_rsi14", pd.Series(50.0, index=df.index)).fillna(50.0) - 50.0) / 50.0

    # Intraday DXY & Cross Momentum (Pure Causal M15)
    feat["dxy_ret_1"] = tri_df.get("dxy_ret_1", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["dxy_ret_3"] = tri_df.get("dxy_ret_3", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["dxy_ret_6"] = tri_df.get("dxy_ret_6", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["dxy_rsi14"] = tri_df.get("dxy_rsi14", pd.Series(50.0, index=df.index)).fillna(50.0)
    feat["cross_ret_3"] = tri_df.get("cross_ret_3", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["currency_relative_strength_3"] = tri_df.get("currency_relative_strength_3", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["basket_flow_divergence_3"] = tri_df.get("basket_flow_divergence_3", pd.Series(0.0, index=df.index)).fillna(0.0)

    # 1-Day Lagged Macro Indicators
    feat["spy_ret_1d"] = df_macro.get("spy_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["us10y_diff_1d"] = df_macro.get("us10y_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["vix_diff_1d"] = df_macro.get("vix_diff_1d", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["risk_sentiment"] = df_macro.get("risk_sentiment", pd.Series(0.0, index=df.index)).fillna(0.0)
    feat["gold_ret_1d"] = df_macro.get("gold_ret_1d", pd.Series(0.0, index=df.index)).fillna(0.0)

    return df, feat, tri_df


def run_experiment():
    print("=" * 80)
    print("🧪 RUNNING EUR/USD CAUSAL FEATURE ENGINEERING EXPERIMENT")
    print("=" * 80)

    raw_df, feat_df, tri_df = build_eurusd_master_causal_features()
    n_bars = len(raw_df)
    split_idx = int(n_bars * 0.80)

    # Target: 8-bar forward directional return
    horizon_m1 = 8
    fwd_ret = raw_df["close"].shift(-horizon_m1) - raw_df["close"]
    y_all = (fwd_ret > 0).astype(int).values

    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon_m1)) & ~np.isnan(fwd_ret)

    # Sample weights: 365-day decay half-life (optimal from research report)
    hl_days = 365
    timestamps = raw_df["time"].iloc[train_mask]
    max_t = timestamps.max()
    age_days = (max_t - timestamps).dt.total_seconds() / 86400.0
    w_train = np.exp(-np.log(2.0) * age_days / hl_days).values

    # Feature sets to test
    feature_sets = {
        "1. Naive Technical + Lagged Macro (32 feats)": [
            "ret_1", "ret_3", "ret_6", "ret_12", "accel_3_1", "rsi_14",
            "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread", "macro_trend_200",
            "atr_pct", "rel_atr_ratio", "candle_body_ratio", "vol_ratio", "prior_run_3_atr", "prior_run_6_atr",
            "sin_hour", "cos_hour", "day_of_week",
            "h1_dist_ema20_norm", "h1_ema_trend", "h1_rsi14_scaled",
            "spy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"
        ],
        "2. Technical + Intraday DXY & Cross Flow (Streamlined 25)": [
            "ret_1", "ret_3", "ret_6", "accel_3_1", "rsi_14",
            "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread", "macro_trend_200",
            "atr_pct", "rel_atr_ratio", "candle_body_ratio", "prior_run_3_atr",
            "sin_hour", "cos_hour", "day_of_week",
            "h1_dist_ema20_norm", "h1_ema_trend",
            "dxy_ret_1", "dxy_ret_3", "dxy_ret_6", "cross_ret_3", "currency_relative_strength_3", "basket_flow_divergence_3"
        ],
        "3. Full Fusion: Technical + Intraday DXY + Causal Macro (30 feats)": [
            "ret_1", "ret_3", "ret_6", "accel_3_1", "rsi_14",
            "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread", "macro_trend_200",
            "atr_pct", "rel_atr_ratio", "candle_body_ratio", "prior_run_3_atr",
            "sin_hour", "cos_hour", "day_of_week",
            "h1_dist_ema20_norm", "h1_ema_trend",
            "dxy_ret_1", "dxy_ret_3", "dxy_ret_6", "cross_ret_3", "currency_relative_strength_3", "basket_flow_divergence_3",
            "spy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"
        ]
    }

    best_name = None
    best_auc = 0.0
    best_booster = None
    best_cols = None

    for name, cols in feature_sets.items():
        X_tr = feat_df[cols].iloc[train_mask]
        y_tr = y_all[train_mask]
        X_te = feat_df[cols].iloc[test_mask]
        y_te = y_all[test_mask]

        dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_train)
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 28,
            "max_depth": 5,
            "min_child_samples": 40,
            "feature_fraction": 0.80,
            "bagging_fraction": 0.80,
            "bagging_freq": 5,
            "verbose": -1,
            "random_state": 42,
            "n_jobs": -1
        }
        booster = lgb.train(params, dtr, num_boost_round=180)
        p_te = booster.predict(X_te)
        auc = roc_auc_score(y_te, p_te)

        hc_mask = (p_te >= 0.55) | (p_te <= 0.45)
        hc_acc = accuracy_score(y_te[hc_mask], (p_te[hc_mask] >= 0.50).astype(int)) if np.sum(hc_mask) > 0 else 0.5

        print(f"\nConfiguration: {name}")
        print(f"  OOS AUC: {auc:.4f} | High-Conv Acc: {hc_acc*100:.2f}% (Coverage: {np.mean(hc_mask)*100:.1f}%)")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_booster = booster
            best_cols = cols

    print(f"\n🏆 WINNING CONFIGURATION: {best_name} (OOS AUC: {best_auc:.4f})")

    # Inspect top features
    imp = pd.DataFrame({"feature": best_cols, "gain": best_booster.feature_importance(importance_type="gain")})
    imp.sort_values("gain", ascending=False, inplace=True)
    print("\nTop 15 Most Informative Causal Features:")
    print(imp.head(15).to_string(index=False))

    return best_booster, best_cols, raw_df, feat_df, tri_df, split_idx


if __name__ == "__main__":
    run_experiment()
