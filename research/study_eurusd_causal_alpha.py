import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score
from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.macro_data_loader import align_macro_features
from data.triangular_features import build_triangular_features
from models.train_pair_ecosystem import compute_sample_weights

print("=" * 80)
print("🔬 EUR/USD CAUSAL ALPHA DISCOVERY ENGINE")
print("=" * 80)

# Load M15 raw data
raw_df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True).astype("datetime64[ms, UTC]")
raw_df.sort_values("time", inplace=True)
raw_df.reset_index(drop=True, inplace=True)
n_bars = len(raw_df)
split_idx = int(n_bars * 0.80)
pip_mult = get_pip_multiplier("EURUSD")

# 1. H1 Candles (+1h shift for strict causality)
df_h1 = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_H1.parquet")
df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
df_h1.sort_values("time", inplace=True)
h1_c = df_h1["close"]
df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
df_h1["h1_ema200"] = h1_c.ewm(span=200).mean()
df_h1["h1_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
df_h1["h1_trend_fast"] = np.sign(h1_c - df_h1["h1_ema20"])
df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
d_h1 = h1_c.diff()
g_h1 = d_h1.clip(lower=0).rolling(14).mean()
l_h1 = (-d_h1.clip(upper=0)).rolling(14).mean()
df_h1["h1_rsi14"] = 100.0 - (100.0 / (1.0 + (g_h1 / (l_h1 + 1e-10))))

df_time = pd.DataFrame({"time": raw_df["time"]})
h1_cols = ["time", "h1_ema20", "h1_ema50", "h1_ema200", "h1_trend", "h1_trend_fast", "h1_dist_ema20", "h1_rsi14"]
m_h1 = pd.merge_asof(df_time, df_h1[h1_cols], on="time", direction="backward")

# 2. Strict 1-day lagged macro
macro_df = align_macro_features(raw_df, "EURUSD", lag_days=1)

# 3. M15 Triangular & DXY Dynamics
tri_df, _ = build_triangular_features(raw_df, "EURUSD", timeframe="M15")

# 4. Feature Engineering
close = raw_df["close"]
high = raw_df["high"]
low = raw_df["low"]
open_p = raw_df["open"]
vol = raw_df["volume"]
atr = compute_atr(raw_df, pip_mult, 14) + 1e-6
atr96 = compute_atr(raw_df, pip_mult, 96) + 1e-6

feat = pd.DataFrame(index=raw_df.index)

# Returns & momentum
for w in [1, 2, 3, 5, 6, 8, 12, 16, 24]:
    feat[f"ret_{w}"] = close.pct_change(w)

feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]
feat["accel_6_3"] = feat["ret_6"] - feat["ret_12"]

# Moving average distances (normalized by ATR pips)
for span in [10, 20, 50, 100, 200]:
    ema = close.ewm(span=span).mean()
    feat[f"dist_ema{span}_atr"] = ((close - ema) * pip_mult / atr).fillna(0.0)

feat["ema20_50_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1.0
feat["ema50_200_spread"] = (close.ewm(span=50).mean() / close.ewm(span=200).mean()) - 1.0

# RSI & Oscillators
delta = close.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain / (loss + 1e-10))))

# Prior runs in ATR
feat["prior_run_3_atr"] = ((close - close.shift(3)) * pip_mult / atr).fillna(0.0)
feat["prior_run_6_atr"] = ((close - close.shift(6)) * pip_mult / atr).fillna(0.0)
feat["prior_run_12_atr"] = ((close - close.shift(12)) * pip_mult / atr).fillna(0.0)

# Candle geometry
rng = high - low + 1e-5
feat["body_ratio"] = (close - open_p).abs() / rng
feat["upper_wick_ratio"] = (high - np.maximum(close, open_p)) / rng
feat["lower_wick_ratio"] = (np.minimum(close, open_p) - low) / rng
feat["candle_direction"] = np.sign(close - open_p)
feat["atr_pct"] = (rng / close).rolling(14).mean()
feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

# Cyclical clock
dt = raw_df["time"]
time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
feat["day_of_week"] = dt.dt.dayofweek
feat["is_london"] = dt.dt.hour.between(7, 15).astype(int)
feat["is_ny_overlap"] = dt.dt.hour.between(12, 16).astype(int)
feat["is_asian"] = dt.dt.hour.isin([0, 1, 2, 3, 4, 5, 6, 22, 23]).astype(int)

# H1 structure (causal)
feat["h1_trend"] = m_h1["h1_trend"].fillna(0.0).values
feat["h1_trend_fast"] = m_h1["h1_trend_fast"].fillna(0.0).values
feat["h1_dist_ema20_atr"] = ((close - m_h1["h1_ema20"]) * pip_mult / atr).fillna(0.0)
feat["h1_rsi14_scaled"] = (m_h1["h1_rsi14"].fillna(50.0).values - 50.0) / 50.0

# Intraday M15 DXY & Cross (Pure causal M15 alpha)
feat["dxy_ret_1"] = tri_df.get("dxy_ret_1", 0.0)
feat["dxy_ret_3"] = tri_df.get("dxy_ret_3", 0.0)
feat["dxy_ret_6"] = tri_df.get("dxy_ret_6", 0.0)
feat["dxy_dist_ema20"] = tri_df.get("dxy_dist_ema20", 0.0)
feat["cross_ret_1"] = tri_df.get("cross_ret_1", 0.0)
feat["cross_ret_3"] = tri_df.get("cross_ret_3", 0.0)
feat["currency_relative_strength_3"] = tri_df.get("currency_relative_strength_3", 0.0)
feat["basket_flow_divergence_3"] = tri_df.get("basket_flow_divergence_3", 0.0)

# Causal intraday divergence: EUR/USD ret vs inverse DXY ret
feat["fx_vs_dxy_m15_div_1"] = feat["ret_1"] - (-feat["dxy_ret_1"])
feat["fx_vs_dxy_m15_div_3"] = feat["ret_3"] - (-feat["dxy_ret_3"])
feat["fx_vs_dxy_m15_div_6"] = feat["ret_6"] - (-feat["dxy_ret_6"])

# Strict 1-day lagged macro
feat["us10y_diff_1d"] = macro_df.get("us10y_diff_1d", 0.0)
feat["vix_diff_1d"] = macro_df.get("vix_diff_1d", 0.0)
feat["risk_sentiment"] = macro_df.get("risk_sentiment", 0.0)
feat["gold_ret_1d"] = macro_df.get("gold_ret_1d", 0.0)
feat["spy_ret_1d"] = macro_df.get("spy_ret_1d", 0.0)

# Clean nulls
feat = feat.ffill().bfill().fillna(0.0)
all_cols = list(feat.columns)
print(f"Total engineered features: {len(all_cols)}")

# Test across different forward prediction horizons
print("\n" + "=" * 80)
print("TESTING PREDICTIVE EDGE ACROSS DIFFERENT FORWARD HORIZONS")
print("=" * 80)

for horizon in [4, 6, 8, 12, 16, 20]:
    fwd = close.shift(-horizon) - close
    y = (fwd > 0).astype(int).values
    
    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon)) & ~np.isnan(fwd)
    
    # 540d decay sample weights
    w_train = compute_sample_weights(raw_df["time"].iloc[train_mask], 540.0)
    
    X_tr = feat.iloc[train_mask]
    y_tr = y[train_mask]
    X_te = feat.iloc[test_mask]
    y_te = y[test_mask]
    
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_train)
    params = {
        "objective": "binary",
        "metric": "auc",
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
    booster = lgb.train(params, dtrain, num_boost_round=150)
    p_te = booster.predict(X_te)
    auc = roc_auc_score(y_te, p_te)
    
    # Check accuracy at various cutoffs
    for cut in [0.53, 0.55]:
        mask = (p_te >= cut) | (p_te <= (1.0 - cut))
        cov = np.mean(mask) * 100.0
        acc = accuracy_score(y_te[mask], (p_te[mask] >= 0.50).astype(int)) * 100.0 if np.sum(mask) > 0 else 50.0
        print(f"Horizon={horizon:2d} bars ({horizon*15:3d}m) | AUC={auc:.4f} | Cutoff={cut:.2f}: Acc={acc:.2f}% (Cov={cov:4.1f}%, N={np.sum(mask):,})")
