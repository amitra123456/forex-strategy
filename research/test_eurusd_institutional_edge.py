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
from data.triangular_features import build_triangular_features
from models.train_pair_ecosystem import compute_sample_weights
from analysis.simulation_engine import run_forex_simulation

print("=" * 80)
print("🔬 EUR/USD INSTITUTIONAL EDGE: SESSION + TRIANGULAR BASKET AUDIT")
print("=" * 80)

# Load M15 raw data
raw_df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True).astype("datetime64[ms, UTC]")
raw_df.sort_values("time", inplace=True)
raw_df.reset_index(drop=True, inplace=True)
n_bars = len(raw_df)
split_idx = int(n_bars * 0.80)
pip_mult = get_pip_multiplier("EURUSD")

# 1. Load multi-currency M15 data to build true institutional EUR and USD basket flows
eurjpy_p = root_dir / "data" / "historical" / "EURJPY_M15.parquet"
eurgbp_p = root_dir / "data" / "historical" / "EURGBP_M15.parquet"
gbpusd_p = root_dir / "data" / "historical" / "GBPUSD_M15.parquet"
usdjpy_p = root_dir / "data" / "historical" / "USDJPY_M15.parquet"

df_time = pd.DataFrame({"time": raw_df["time"]})
if eurjpy_p.exists() and eurgbp_p.exists() and gbpusd_p.exists() and usdjpy_p.exists():
    df_ej = pd.read_parquet(eurjpy_p)
    df_eg = pd.read_parquet(eurgbp_p)
    df_gu = pd.read_parquet(gbpusd_p)
    df_uj = pd.read_parquet(usdjpy_p)
    
    for d in [df_ej, df_eg, df_gu, df_uj]:
        d["time"] = pd.to_datetime(d["time"], utc=True).astype("datetime64[ms, UTC]")
    
    m_ej = pd.merge_asof(df_time, df_ej[["time", "close"]].rename(columns={"close": "ej_c"}), on="time", direction="backward")
    m_eg = pd.merge_asof(df_time, df_eg[["time", "close"]].rename(columns={"close": "eg_c"}), on="time", direction="backward")
    m_gu = pd.merge_asof(df_time, df_gu[["time", "close"]].rename(columns={"close": "gu_c"}), on="time", direction="backward")
    m_uj = pd.merge_asof(df_time, df_uj[["time", "close"]].rename(columns={"close": "uj_c"}), on="time", direction="backward")

    # Pure M15 returns across the major currency matrix
    ret_eu_3 = raw_df["close"].pct_change(3).fillna(0.0)
    ret_ej_3 = m_ej["ej_c"].pct_change(3).fillna(0.0)
    ret_eg_3 = m_eg["eg_c"].pct_change(3).fillna(0.0)
    ret_gu_3 = m_gu["gu_c"].pct_change(3).fillna(0.0)
    ret_uj_3 = m_uj["uj_c"].pct_change(3).fillna(0.0)

    # Synthetic EUR Basket Return: (EURUSD + EURJPY + EURGBP) / 3
    eur_basket_3 = (ret_eu_3 + ret_ej_3 + ret_eg_3) / 3.0
    # Synthetic USD Basket Return: (-EURUSD + -GBPUSD + USDJPY) / 3
    usd_basket_3 = (-ret_eu_3 - ret_gu_3 + ret_uj_3) / 3.0

    # True institutional relative strength: EUR strength minus USD strength
    eur_vs_usd_flow_3 = eur_basket_3 - usd_basket_3
    
    # 6-bar flows
    ret_eu_6 = raw_df["close"].pct_change(6).fillna(0.0)
    ret_ej_6 = m_ej["ej_c"].pct_change(6).fillna(0.0)
    ret_eg_6 = m_eg["eg_c"].pct_change(6).fillna(0.0)
    ret_gu_6 = m_gu["gu_c"].pct_change(6).fillna(0.0)
    ret_uj_6 = m_uj["uj_c"].pct_change(6).fillna(0.0)
    eur_basket_6 = (ret_eu_6 + ret_ej_6 + ret_eg_6) / 3.0
    usd_basket_6 = (-ret_eu_6 - ret_gu_6 + ret_uj_6) / 3.0
    eur_vs_usd_flow_6 = eur_basket_6 - usd_basket_6
    
    # Concordance: Do all 3 EUR pairs point in the same direction?
    eur_concordance_3 = ((ret_eu_3 > 0) & (ret_ej_3 > 0) & (ret_eg_3 > 0)).astype(int) - ((ret_eu_3 < 0) & (ret_ej_3 < 0) & (ret_eg_3 < 0)).astype(int)
else:
    eur_vs_usd_flow_3 = pd.Series(0.0, index=raw_df.index)
    eur_vs_usd_flow_6 = pd.Series(0.0, index=raw_df.index)
    eur_concordance_3 = pd.Series(0.0, index=raw_df.index)

# 2. Strict Causal H1 candle
df_h1 = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_H1.parquet")
df_h1["time"] = (pd.to_datetime(df_h1["time"], utc=True) + pd.Timedelta(hours=1)).astype("datetime64[ms, UTC]")
df_h1.sort_values("time", inplace=True)
h1_c = df_h1["close"]
df_h1["h1_ema20"] = h1_c.ewm(span=20).mean()
df_h1["h1_ema50"] = h1_c.ewm(span=50).mean()
df_h1["h1_trend"] = np.sign(df_h1["h1_ema20"] - df_h1["h1_ema50"])
df_h1["h1_dist_ema20"] = (h1_c - df_h1["h1_ema20"]) / (h1_c + 1e-5)
m_h1 = pd.merge_asof(df_time, df_h1[["time", "h1_trend", "h1_dist_ema20"]], on="time", direction="backward")

# 3. Assemble Feature Matrix
close = raw_df["close"]
high = raw_df["high"]
low = raw_df["low"]
open_p = raw_df["open"]
vol = raw_df["volume"]
atr = compute_atr(raw_df, pip_mult, 14) + 1e-6
atr96 = compute_atr(raw_df, pip_mult, 96) + 1e-6

feat = pd.DataFrame(index=raw_df.index)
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
feat["dist_ema20"] = (close / ema20) - 1.0
feat["dist_ema50"] = (close / ema50) - 1.0
feat["dist_ema200"] = (close / ema200) - 1.0
feat["ema_spread"] = (ema20 / (ema50 + 1e-6)) - 1.0

feat["atr_pct"] = ((high - low) / close).rolling(14).mean()
feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
feat["candle_body_ratio"] = (close - open_p).abs() / (high - low + 1e-5)
feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

dt = raw_df["time"]
time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
feat["day_of_week"] = dt.dt.dayofweek

# Session filters
feat["is_london"] = dt.dt.hour.between(7, 15).astype(int)
feat["is_ny_overlap"] = dt.dt.hour.between(12, 16).astype(int)

# H1 Structure
feat["h1_trend"] = m_h1["h1_trend"].fillna(0.0).values
feat["h1_dist_ema20"] = m_h1["h1_dist_ema20"].fillna(0.0).values

# Pure Causal Institutional Multi-Currency Basket Flows
feat["eur_vs_usd_flow_3"] = eur_vs_usd_flow_3.values
feat["eur_vs_usd_flow_6"] = eur_vs_usd_flow_6.values
feat["eur_concordance_3"] = eur_concordance_3.values

feat = feat.ffill().bfill().fillna(0.0)
feat_cols = list(feat.columns)
print(f"Total Features: {len(feat_cols)}")

# Target: 8-bar forward return
horizon = 8
fwd = close.shift(-horizon) - close
y = (fwd > 0).astype(int).values

train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd)
test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon)) & ~np.isnan(fwd)

# Filter test set by session: London & NY Overlap only (07:00 - 16:00 UTC)
session_test_mask = test_mask & dt.dt.hour.between(7, 16)

w_train = compute_sample_weights(raw_df["time"].iloc[train_mask], 540.0)

dtrain = lgb.Dataset(feat.iloc[train_mask], label=y[train_mask], weight=w_train)
params = {
    "objective": "binary",
    "metric": "auc",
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
booster = lgb.train(params, dtrain, num_boost_round=180)

# Feature importance
imp = pd.DataFrame({"feature": feat_cols, "gain": booster.feature_importance(importance_type="gain")}).sort_values("gain", ascending=False)
print("\n--- TOP 10 INSTITUTIONAL CAUSAL FEATURES ---")
print(imp.head(10).to_string(index=False))

p_test = booster.predict(feat.iloc[session_test_mask])
auc = roc_auc_score(y[session_test_mask], p_test)
print(f"\n📊 OOS AUC on Active London/NY Sessions (07:00-16:00 UTC): {auc:.4f}")

for cut in [0.53, 0.54, 0.55]:
    mask = (p_test >= cut) | (p_test <= (1.0 - cut))
    acc = accuracy_score(y[session_test_mask][mask], (p_test[mask] >= 0.50).astype(int)) * 100.0 if np.sum(mask) > 0 else 50.0
    print(f"Cutoff={cut:.2f}: Acc={acc:.2f}% | Trades={np.sum(mask):,} ({np.mean(mask)*100:.1f}% coverage)")
