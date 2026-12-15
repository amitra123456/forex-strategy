"""
Institutional Causal Alpha Engine for EUR/USD (ANT_FOREX Research)
Incorporates:
1. Transatlantic Sovereign Yield Spread (German Bund vs US 10Y Yield, strictly 1-day lagged)
2. European vs US Equity Momentum (Stoxx 50 vs S&P 500 spread, strictly 1-day lagged)
3. Asian Session (Tokyo Fix) Liquidity Range & Sweep Traps
4. Prior Day High/Low (PDH / PDL) Structural Boundaries
5. Multi-Currency Synthetic Basket Flows (EUR Basket vs USD Basket)
6. CatBoost + LightGBM Ensemble with 540-day Exponential Decay
7. London & NY Session Execution (07:00 - 16:00 UTC)
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score

from config.pairs import get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.data_loader import compute_atr
from data.macro_data_loader import fetch_europe_macro_history, fetch_macro_history
from models.train_pair_ecosystem import compute_sample_weights
from analysis.simulation_engine import run_forex_simulation

print("=" * 85)
print("🚀 TRAINING INSTITUTIONAL TRANSATLANTIC CAUSAL ENGINE FOR EUR/USD")
print("=" * 85)

symbol = "EURUSD"
pip_mult = get_pip_multiplier(symbol)

# 1. Load Data
raw_df = pd.read_parquet(root_dir / "data" / "historical" / f"{symbol}_M15.parquet")
raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True).astype("datetime64[ms, UTC]")
raw_df.sort_values("time", inplace=True)
raw_df.reset_index(drop=True, inplace=True)
n_bars = len(raw_df)
split_idx = int(n_bars * 0.80)

print(f"Loaded {n_bars:,} bars ({raw_df['time'].min().strftime('%Y-%m-%d')} to {raw_df['time'].max().strftime('%Y-%m-%d')})")
print(f"Train Set: {split_idx:,} bars | Strict Holdout Test Set: {n_bars - split_idx:,} bars (~1 full year)")

# 2. Transatlantic Macro Merge (Strict 1-Day Lag: lag_days=1)
print("\nAligning Transatlantic Sovereign Yield & Macro Drivers (lag_days=1)...")
eu_macro = fetch_europe_macro_history()
us_macro = fetch_macro_history()
macro_comb = eu_macro.join(us_macro[["us10y_diff_1d", "us10y_diff_5d", "spy_ret_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"]], how="inner")
macro_comb["bund_vs_us10y_1d"] = macro_comb["bund_ret_1d"] - (macro_comb["us10y_diff_1d"] / 100.0)
macro_comb["bund_vs_us10y_5d"] = macro_comb["bund_ret_5d"] - (macro_comb["us10y_diff_5d"] / 100.0)
macro_comb["stoxx_vs_spy_1d"] = macro_comb["stoxx_ret_1d"] - macro_comb["spy_ret_1d"]

# Apply strict 1-day lag to all macro features
macro_lagged = macro_comb.shift(1).copy()
macro_reset = macro_lagged.reset_index().rename(columns={"Date": "_date", "index": "_date"})
macro_reset["_date"] = pd.to_datetime(macro_reset["_date"], utc=True).dt.normalize().astype("datetime64[ns, UTC]")

raw_df["_date"] = pd.to_datetime(raw_df["time"], utc=True).dt.normalize().astype("datetime64[ns, UTC]")
cols_to_merge = ["_date", "bund_vs_us10y_1d", "bund_vs_us10y_5d", "stoxx_vs_spy_1d", "bund_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d", "spy_ret_1d"]
cols_avail = [c for c in cols_to_merge if c in macro_reset.columns]
df_macro_merged = pd.merge_asof(raw_df.sort_values("time"), macro_reset[cols_avail].sort_values("_date"), on="_date", direction="backward")

# 3. Multi-Currency M15 Auxiliary Parquets for Synthetic Currency Baskets
hist_dir = root_dir / "data" / "historical"
df_t = pd.DataFrame({"time": raw_df["time"]})
m_ej = pd.merge_asof(df_t, pd.read_parquet(hist_dir / "EURJPY_M15.parquet")[["time", "close"]].rename(columns={"close": "c_ej"}), on="time", direction="backward")
m_eg = pd.merge_asof(df_t, pd.read_parquet(hist_dir / "EURGBP_M15.parquet")[["time", "close"]].rename(columns={"close": "c_eg"}), on="time", direction="backward")
m_gu = pd.merge_asof(df_t, pd.read_parquet(hist_dir / "GBPUSD_M15.parquet")[["time", "close"]].rename(columns={"close": "c_gu"}), on="time", direction="backward")
m_uj = pd.merge_asof(df_t, pd.read_parquet(hist_dir / "USDJPY_M15.parquet")[["time", "close"]].rename(columns={"close": "c_uj"}), on="time", direction="backward")

c_eu = raw_df["close"]
c_ej = m_ej["c_ej"]
c_eg = m_eg["c_eg"]
c_gu = m_gu["c_gu"]
c_uj = m_uj["c_uj"]

eur_b_3 = (c_eu.pct_change(3) + c_ej.pct_change(3) + c_eg.pct_change(3)) / 3.0
usd_b_3 = (-c_eu.pct_change(3) - c_gu.pct_change(3) + c_uj.pct_change(3)) / 3.0
eur_b_6 = (c_eu.pct_change(6) + c_ej.pct_change(6) + c_eg.pct_change(6)) / 3.0
usd_b_6 = (-c_eu.pct_change(6) - c_gu.pct_change(6) + c_uj.pct_change(6)) / 3.0

# 4. Asian Range & Prior Day High/Low
print("Extracting Asian Liquidity Range, Sweeps, and Prior Day Boundaries...")
dt = raw_df["time"]
df_date_only = dt.dt.date

# Prior Day High / Low
daily_hl = raw_df.groupby(df_date_only).agg({"high": "max", "low": "min", "close": "last"}).shift(1)
daily_hl.columns = ["pdh", "pdl", "pdc"]
df_daily_merged = pd.DataFrame({"_d": df_date_only}).merge(daily_hl, left_on="_d", right_index=True, how="left")

# Asian Range (00:00 - 06:45 UTC)
asian_mask = dt.dt.hour.between(0, 6)
asian_h = raw_df[asian_mask].groupby(df_date_only)["high"].max().rename("ah")
asian_l = raw_df[asian_mask].groupby(df_date_only)["low"].min().rename("al")
df_asian = pd.DataFrame({"_d": df_date_only}).merge(pd.concat([asian_h, asian_l], axis=1), left_on="_d", right_index=True, how="left")
ah = df_asian["ah"].ffill()
al = df_asian["al"].ffill()

# 5. Assemble Feature Matrix
close = raw_df["close"]
high = raw_df["high"]
low = raw_df["low"]
open_p = raw_df["open"]
vol = raw_df["volume"]
atr = compute_atr(raw_df, pip_mult, 14) + 1e-6
atr96 = compute_atr(raw_df, pip_mult, 96) + 1e-6

feat = pd.DataFrame(index=raw_df.index)

# Momentum & Velocity
for w in [1, 2, 3, 5, 6, 8, 12, 16]:
    feat[f"ret_{w}"] = close.pct_change(w)
feat["accel_3_1"] = feat["ret_3"] - feat["ret_6"]

delta = close.diff()
gain14 = delta.clip(lower=0).rolling(14).mean()
loss14 = (-delta.clip(upper=0)).rolling(14).mean()
feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain14 / (loss14 + 1e-10))))

# Trend & Extension
for s in [20, 50, 100, 200]:
    ema_v = close.ewm(span=s).mean()
    feat[f"dist_ema{s}_atr"] = ((close - ema_v) * pip_mult / atr).fillna(0.0)
feat["ema_spread_20_50"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1.0
feat["ema_spread_50_200"] = (close.ewm(span=50).mean() / close.ewm(span=200).mean()) - 1.0

feat["prior_run_3_atr"] = ((close - close.shift(3)) * pip_mult / atr).fillna(0.0)
feat["prior_run_6_atr"] = ((close - close.shift(6)) * pip_mult / atr).fillna(0.0)

# Microstructure & Geometry
rng = high - low + 1e-5
feat["atr_pct"] = (rng / close).rolling(14).mean()
feat["rel_atr_ratio"] = (atr / atr96).fillna(1.0)
feat["candle_body_ratio"] = (close - open_p).abs() / rng
feat["upper_wick_ratio"] = (high - np.maximum(close, open_p)) / rng
feat["lower_wick_ratio"] = (np.minimum(close, open_p) - low) / rng
feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)

# Cyclical Clocks
time_frac = dt.dt.hour + (dt.dt.minute / 60.0)
feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
feat["day_of_week"] = dt.dt.dayofweek

# Asian Range & Sweeps
feat["asian_range_vs_atr"] = ((ah - al) * pip_mult / atr).fillna(1.5)
feat["dist_to_asian_high_atr"] = ((close - ah) * pip_mult / atr).fillna(0.0)
feat["dist_to_asian_low_atr"] = ((close - al) * pip_mult / atr).fillna(0.0)
# Sweep trap: Pierced Asian High but closed below it
feat["asian_high_sweep"] = ((high > ah) & (close < ah)).astype(int)
feat["asian_low_sweep"] = ((low < al) & (close > al)).astype(int)

# Prior Day High / Low
pdh = df_daily_merged["pdh"].ffill()
pdl = df_daily_merged["pdl"].ffill()
feat["dist_to_pdh_atr"] = ((close - pdh) * pip_mult / atr).fillna(0.0)
feat["dist_to_pdl_atr"] = ((close - pdl) * pip_mult / atr).fillna(0.0)

# Bollinger Band %b & Bandwidth
bb_mid = close.rolling(20).mean()
bb_std = close.rolling(20).std() + 1e-8
bb_upper = bb_mid + (2.0 * bb_std)
bb_lower = bb_mid - (2.0 * bb_std)
feat["bb_bandwidth"] = (bb_upper - bb_lower) / (bb_mid + 1e-5)
feat["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-8)

# Multi-Currency Basket Net Flows
feat["eur_vs_usd_flow_3"] = (eur_b_3 - usd_b_3).fillna(0.0).values
feat["eur_vs_usd_flow_6"] = (eur_b_6 - usd_b_6).fillna(0.0).values
feat["dxy_m15_ret_3"] = usd_b_3.fillna(0.0).values

# Transatlantic Sovereign Yield & Macro Drivers (Strict 1-Day Lag)
for col_m in ["bund_vs_us10y_1d", "bund_vs_us10y_5d", "stoxx_vs_spy_1d", "bund_ret_1d", "us10y_diff_1d", "vix_diff_1d", "risk_sentiment", "gold_ret_1d"]:
    feat[col_m] = df_macro_merged[col_m].fillna(0.0).values

feat = feat.ffill().bfill().fillna(0.0)
feature_cols = list(feat.columns)
print(f"Total Institutional Causal Features: {len(feature_cols)}")

# Target: 10-bar forward return with magnitude weights
horizon = 10
fwd_ret = (close.shift(-horizon) - close).values
y = (fwd_ret > 0).astype(int)

train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - horizon)) & ~np.isnan(fwd_ret)

# Magnitude-adjusted decay weights
w_all = compute_sample_weights(raw_df["time"], 540.0)
mag_weight = np.clip(np.abs(fwd_ret[train_mask]) * pip_mult / atr.values[train_mask], 0.5, 2.5)
w_train = w_all[train_mask] * mag_weight

X_tr = feat.iloc[train_mask]
y_tr = y[train_mask]
X_te = feat.iloc[test_mask]
y_te = y[test_mask]

# Train LightGBM
print("\nTraining LightGBM on Institutional Feature Pool...")
dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_train)
params_lgb = {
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
booster_lgb = lgb.train(params_lgb, dtrain, num_boost_round=200)

# Feature Importance
imp = pd.DataFrame({"feature": feature_cols, "gain": booster_lgb.feature_importance(importance_type="gain")}).sort_values("gain", ascending=False)
print("\n--- TOP 20 INSTITUTIONAL FEATURES ---")
print(imp.head(20).to_string(index=False))

# Train CatBoost
print("\nTraining CatBoost Classifier on Institutional Feature Pool...")
cb_model = CatBoostClassifier(
    iterations=350,
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=5.0,
    random_seed=42,
    verbose=0,
    thread_count=-1
)
cb_model.fit(X_tr, y_tr, sample_weight=w_train)

# Evaluate Models OOS
p_lgb_te = booster_lgb.predict(X_te)
p_cb_te = cb_model.predict_proba(X_te)[:, 1]
p_ens_te = (0.50 * p_lgb_te) + (0.50 * p_cb_te)

auc_lgb = roc_auc_score(y_te, p_lgb_te)
auc_cb = roc_auc_score(y_te, p_cb_te)
auc_ens = roc_auc_score(y_te, p_ens_te)

print(f"\n📊 Strict Out-of-Sample Performance (Dec 2025 - Sep 2026):")
print(f"   LightGBM OOS AUC : {auc_lgb:.4f}")
print(f"   CatBoost OOS AUC : {auc_cb:.4f}")
print(f"   Ensemble OOS AUC : {auc_ens:.4f}")

# Full predictions
p_ens_all = (0.50 * booster_lgb.predict(feat)) + (0.50 * cb_model.predict_proba(feat)[:, 1])

# -----------------------------------------------------------------------------
# Train Confluence Model 3 Gate
# -----------------------------------------------------------------------------
print("\nGenerating Triple-Barrier Episodes for Model 3 Gate...")
db_p = get_pair_parameters(symbol)
sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
horizon_m3 = int(db_p.get("max_hold_bars", 16))

high_arr = raw_df["high"].values
low_arr = raw_df["low"].values
close_arr = raw_df["close"].values

trade_idx, trade_lbls, trade_dirs = [], [], []
for i in range(100, split_idx - horizon_m3 - 5):
    p = p_ens_all[i]
    if p >= 0.53: d = 1
    elif p <= 0.47: d = -1
    else: continue

    c_atr_val = max(atr.values[i], 3.0)
    entry_p = close_arr[i]
    sl_d = (sl_atr_mult * c_atr_val + sl_buffer) / pip_mult
    tp_d = (tp_atr_mult * c_atr_val) / pip_mult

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

t_idx = np.array(trade_idx)
dirs = np.array(trade_dirs)

df_m3 = pd.DataFrame(index=t_idx)
df_m3["primary_prob"] = p_ens_all[t_idx]
df_m3["conviction_strength"] = np.abs(p_ens_all[t_idx] - 0.50) * 2.0
df_m3["trade_direction"] = dirs

c_close_ep = close_arr[t_idx]
c_atr_ep = atr.values[t_idx] / pip_mult
for s in [20, 50, 200]:
    e_val = raw_df["close"].ewm(span=s).mean().values[t_idx]
    df_m3[f"directional_stretch_ema{s}"] = ((c_close_ep - e_val) / c_atr_ep) * dirs

df_m3["prior_run_3_with_dir"] = feat["prior_run_3_atr"].values[t_idx] * dirs
df_m3["prior_run_6_with_dir"] = feat["prior_run_6_atr"].values[t_idx] * dirs
df_m3["eur_vs_usd_flow_3_tail"] = feat["eur_vs_usd_flow_3"].values[t_idx] * dirs

# Microstructure wicks
c_open_ep = raw_df["open"].values[t_idx]
rng_ep = np.maximum(high_arr[t_idx] - low_arr[t_idx], 1e-5)
sup_w = np.where(dirs == 1, (np.minimum(c_close_ep, c_open_ep) - low_arr[t_idx]) / rng_ep, (high_arr[t_idx] - np.maximum(c_close_ep, c_open_ep)) / rng_ep)
opp_w = np.where(dirs == 1, (high_arr[t_idx] - np.maximum(c_close_ep, c_open_ep)) / rng_ep, (np.minimum(c_close_ep, c_open_ep) - low_arr[t_idx]) / rng_ep)
df_m3["supportive_wick_ratio"] = sup_w
df_m3["opposing_wick_ratio"] = opp_w
df_m3["bar_range_vs_atr"] = (rng_ep * pip_mult) / (c_atr_ep * pip_mult)

# Macro & Sovereign Tailwinds
df_m3["bund_vs_us10y_tailwind"] = feat["bund_vs_us10y_1d"].values[t_idx] * dirs
df_m3["stoxx_vs_spy_tailwind"] = feat["stoxx_vs_spy_1d"].values[t_idx] * dirs
df_m3["yield_tailwind"] = feat["us10y_diff_1d"].values[t_idx] * (-dirs)
df_m3["sentiment_tailwind"] = feat["risk_sentiment"].values[t_idx] * dirs
df_m3["vix_shock_magnitude"] = np.abs(feat["vix_diff_1d"].values[t_idx])

# Volatility Spike & Microstructure Exhaustion Armor
df_m3["vol_ratio"] = feat["vol_ratio"].values[t_idx]
df_m3["vol_spike_exhaustion"] = feat["vol_ratio"].values[t_idx] * df_m3["bar_range_vs_atr"].values
df_m3["dxy_tailwind"] = feat["dxy_m15_ret_3"].values[t_idx] * (-dirs)
df_m3["asian_sweep_trap"] = np.where(dirs == 1, feat["asian_high_sweep"].values[t_idx], feat["asian_low_sweep"].values[t_idx])

m3_cols = list(df_m3.columns)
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
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR = root_dir / "research" / "models"

m1_payload = {
    "model": booster_lgb,
    "cb_model": cb_model,
    "feature_cols": feature_cols,
    "symbol": symbol,
    "timeframe": "M15",
    "timeframe_tag": "15min",
    "architecture_version": "v5_institutional_ensemble_m1",
    "best_half_life": 540,
    "horizon_bars": horizon,
    "trained_bars": int(np.sum(train_mask)),
    "oos_auc": auc_ens,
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

# -----------------------------------------------------------------------------
# End-to-End Simulation on Test Set
# -----------------------------------------------------------------------------
print("\n" + "=" * 85)
print("📈 END-TO-END STRICT OOS BACKTEST ON 1-YEAR TEST SET (LONDON & NY SESSIONS: 07:00-16:00 UTC)")
print("=" * 85)

df_test_candles = raw_df.iloc[split_idx:].copy().reset_index(drop=True)
n_te = len(df_test_candles)
c_close_te = df_test_candles["close"].values
c_atr_te = atr.values[split_idx:] / pip_mult

# Predict across full 20,121 test candles
feat_test_full = feat.iloc[split_idx:].copy().reset_index(drop=True)
p_ens_full_test = (0.50 * booster_lgb.predict(feat_test_full)) + (0.50 * cb_model.predict_proba(feat_test_full)[:, 1])

def make_m3_test(d_val):
    d_m3 = pd.DataFrame(index=np.arange(n_te))
    d_m3["primary_prob"] = p_ens_full_test
    d_m3["conviction_strength"] = np.abs(p_ens_full_test - 0.50) * 2.0
    d_m3["trade_direction"] = d_val

    for s in [20, 50, 200]:
        e_val = raw_df["close"].ewm(span=s).mean().values[split_idx:]
        d_m3[f"directional_stretch_ema{s}"] = ((c_close_te - e_val) / c_atr_te) * d_val

    d_m3["prior_run_3_with_dir"] = feat.iloc[split_idx:]["prior_run_3_atr"].values * d_val
    d_m3["prior_run_6_with_dir"] = feat.iloc[split_idx:]["prior_run_6_atr"].values * d_val
    d_m3["eur_vs_usd_flow_3_tail"] = feat.iloc[split_idx:]["eur_vs_usd_flow_3"].values * d_val

    c_open_te = df_test_candles["open"].values
    h_arr_te = df_test_candles["high"].values
    l_arr_te = df_test_candles["low"].values
    rng_te = np.maximum(h_arr_te - l_arr_te, 1e-5)
    sup_w_te = np.where(d_val == 1, (np.minimum(c_close_te, c_open_te) - l_arr_te) / rng_te, (h_arr_te - np.maximum(c_close_te, c_open_te)) / rng_te)
    opp_w_te = np.where(d_val == 1, (h_arr_te - np.maximum(c_close_te, c_open_te)) / rng_te, (np.minimum(c_close_te, c_open_te) - l_arr_te) / rng_te)
    d_m3["supportive_wick_ratio"] = sup_w_te
    d_m3["opposing_wick_ratio"] = opp_w_te
    d_m3["bar_range_vs_atr"] = (rng_te * pip_mult) / (c_atr_te * pip_mult)

    d_m3["bund_vs_us10y_tailwind"] = feat.iloc[split_idx:]["bund_vs_us10y_1d"].values * d_val
    d_m3["stoxx_vs_spy_tailwind"] = feat.iloc[split_idx:]["stoxx_vs_spy_1d"].values * d_val
    d_m3["yield_tailwind"] = feat.iloc[split_idx:]["us10y_diff_1d"].values * (-d_val)
    d_m3["sentiment_tailwind"] = feat.iloc[split_idx:]["risk_sentiment"].values * d_val
    d_m3["vix_shock_magnitude"] = np.abs(feat.iloc[split_idx:]["vix_diff_1d"].values)

    d_m3["vol_ratio"] = feat.iloc[split_idx:]["vol_ratio"].values
    d_m3["vol_spike_exhaustion"] = d_m3["vol_ratio"].values * d_m3["bar_range_vs_atr"].values
    d_m3["dxy_tailwind"] = feat.iloc[split_idx:]["dxy_m15_ret_3"].values * (-d_val)
    d_m3["asian_sweep_trap"] = np.where(d_val == 1, feat.iloc[split_idx:]["asian_high_sweep"].values, feat.iloc[split_idx:]["asian_low_sweep"].values)

    return d_m3[m3_cols].ffill().bfill().fillna(0.0)

p3_te_l = booster_m3.predict(make_m3_test(1))
p3_te_s = booster_m3.predict(make_m3_test(-1))

for m3_th in [0.65, 0.68, 0.70, 0.72, 0.74, 0.76]:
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
        session_allowed=[(7, 16)],
        ml_probs_custom=p_ens_full_test,
        m3_probs_long=p3_te_l,
        m3_probs_short=p3_te_s,
        model3_threshold=m3_th,
        use_model3_gate=True,
        enable_rolling_alpha_exit=True,
        enable_rolling_grace_10m=True,
        capital=10000.0,
        lot_size=0.20
    )
    tr = m.get('trades', 0)
    wr = m.get('win_rate_pct', 0.0)
    pf = m.get('profit_factor', 0.0)
    pips = m.get('total_pips', 0.0)
    dd = m.get('max_dd_pct', 0.0)
    print(f"M3 Cutoff >= {m3_th:.2f}: Trades={tr:3d} | Win Rate={wr:5.2f}% | PF={pf:4.2f} | Net Pips={pips:+7.1f}p | Max DD={dd:5.2f}%")
