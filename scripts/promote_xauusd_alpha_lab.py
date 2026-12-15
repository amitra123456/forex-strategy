"""
Promotes the winning XAU/USD (Gold) Alpha Lab & Dynamic ATR Champions into Production:
1. Stationary ATR-normalized + Gold Cross-Asset Divergence + d1/d2 + Adv Quant Model 1 (hl=180d)
2. 25-Feature Trade-Relative Orthogonal Model 3 trained on Out-of-Fold M1 probabilities (1.75x SL / 2.80x TP / 16b, hl=180d)
3. Upgraded SM1 Swing Sweep & 3-class M1/M3 models (trading/models/live/XAUUSD_{M1,SM1,M3,config}.pkl, hl=180d)
4. Upgraded EEI Early Expansion Ignition 3.5-ATR model with d1/d2 velocity/convexity (models/xauusd_3_5atr_early_detection_bundle.joblib, hl=365d)
"""

import shutil
import sys
from pathlib import Path
from datetime import datetime, timezone
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from models.train_pair_ecosystem import build_primary_features, compute_sample_weights
from research.causal_feature_pipeline import extract_causal_m3_features


def label_gold_dynamic_atr(c, h, l, atr_pips, sl_mult, tp_mult, max_hold, spread_pips=2.5):
    n = len(c)
    y_L = np.full(n, np.nan)
    y_S = np.full(n, np.nan)
    sp_px = spread_pips / 10.0
    for i in range(n - max_hold):
        atr_px = max(atr_pips[i] / 10.0, 0.50)
        sl_px = sl_mult * atr_px
        tp_px = tp_mult * atr_px
        entry_L = c[i] + 0.5 * sp_px
        entry_S = c[i] - 0.5 * sp_px
        res_L, res_S = 0.0, 0.0
        for j in range(1, max_hold + 1):
            if l[i + j] <= entry_L - sl_px:
                res_L = 0.0
                break
            if h[i + j] >= entry_L + tp_px:
                res_L = 1.0
                break
        for j in range(1, max_hold + 1):
            if h[i + j] >= entry_S + sl_px:
                res_S = 0.0
                break
            if l[i + j] <= entry_S - tp_px:
                res_S = 1.0
                break
        y_L[i] = res_L
        y_S[i] = res_S
    return y_L, y_S


def backup_existing_xauusd_models():
    backup_dir = PROJECT_ROOT / "models" / "backups_pre_alpha_lab" / "xauusd"
    backup_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        PROJECT_ROOT / "models" / "live" / "XAUUSD_M1.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd_m15_hl180d.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd_m15_hl365d.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd_m15_hl540d.joblib",
        PROJECT_ROOT / "models" / "lgbm_model3_xauusd_m15.joblib",
        PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib",
        PROJECT_ROOT / "trading" / "models" / "live" / "XAUUSD_M1.pkl",
        PROJECT_ROOT / "trading" / "models" / "live" / "XAUUSD_SM1.pkl",
        PROJECT_ROOT / "trading" / "models" / "live" / "XAUUSD_M3.pkl",
        PROJECT_ROOT / "trading" / "models" / "live" / "XAUUSD_config.pkl",
    ]
    copied = 0
    for t in targets:
        if t.exists():
            dst = backup_dir / t.name
            if not dst.exists():
                shutil.copy2(t, dst)
                copied += 1
    print(f"📦 Backed up {copied} existing XAU/USD model artifacts to {backup_dir}")


def promote_m1_and_orthogonal_m3():
    print("\n" + "=" * 75)
    print("🚀 STEP 1: Training Stationary XAU/USD M1 & OOF-Calibrated Orthogonal M3")
    print("=" * 75)
    df = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "XAUUSD_M15.parquet").tail(120000).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    feat_df, m1_cols = build_primary_features(df, "XAUUSD")
    fwd_8 = df["close"].shift(-8) - df["close"]
    y_m1 = (fwd_8 > 0).astype(int).values
    valid = ~np.isnan(fwd_8.values) & (np.arange(len(df)) >= 100)

    X_m1 = feat_df.loc[valid, m1_cols]
    y_m1_v = y_m1[valid]
    w_m1 = compute_sample_weights(df.loc[valid, "time"], 180)

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(X_m1, y_m1_v, sample_weight=w_m1)

    m1_payload = {
        "model": clf_m1,
        "feature_cols": m1_cols,
        "symbol": "XAUUSD",
        "timeframe": "M15",
        "half_life_days": 180,
        "architecture_version": "v6_stationary_gold_alpha_lab_hl180d",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    for p in [
        PROJECT_ROOT / "models" / "live" / "XAUUSD_M1.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd_m15_hl180d.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd_m15_hl365d.joblib",
        PROJECT_ROOT / "models" / "lgbm_xauusd_m15_hl540d.joblib",
    ]:
        joblib.dump(m1_payload, p)
    print(f"  ✅ Saved Stationary XAUUSD M1 ({len(m1_cols)} features, hl=180d) to live & models/")

    # Generate Out-of-Fold (OOF) M1 predictions so M3 is un-inflated and well-calibrated
    oof_p_m1 = np.full(len(df), 0.50)
    tscv = TimeSeriesSplit(n_splits=4)
    val_indices = np.where(valid)[0]
    for fold_tr, fold_val in tscv.split(val_indices):
        tr_idx = val_indices[fold_tr]
        vl_idx = val_indices[fold_val]
        w_f = compute_sample_weights(df.loc[tr_idx, "time"], 180)
        clf_f = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, max_depth=5, num_leaves=24,
            subsample=0.85, colsample_bytree=0.85, min_child_samples=50,
            random_state=42, n_jobs=-1, verbose=-1
        )
        clf_f.fit(feat_df.loc[tr_idx, m1_cols], y_m1[tr_idx], sample_weight=w_f)
        oof_p_m1[vl_idx] = clf_f.predict_proba(feat_df.loc[vl_idx, m1_cols])[:, 1]

    # Train 25-feature Trade-Relative Orthogonal M3 for SL=1.75x ATR / TP=2.80x ATR / Hold=16
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr_pips = pd.Series(tr).rolling(14).mean().bfill().values * 10.0

    y_L, y_S = label_gold_dynamic_atr(c, h, l, atr_pips, 1.75, 2.80, 16, 2.5)
    m3_df_L = extract_causal_m3_features(df, "XAUUSD", oof_p_m1, direction=1)
    m3_df_S = extract_causal_m3_features(df, "XAUUSD", oof_p_m1, direction=-1)
    m3_cols = list(m3_df_L.columns)

    valid_m3 = ~np.isnan(y_L) & ~np.isnan(y_S) & (np.arange(len(df)) >= val_indices[len(val_indices)//5])
    mask_L = valid_m3 & (oof_p_m1 >= 0.51)
    mask_S = valid_m3 & (oof_p_m1 <= 0.49)

    X_m3_tr = pd.concat([m3_df_L.loc[mask_L, m3_cols], m3_df_S.loc[mask_S, m3_cols]], ignore_index=True)
    y_m3_tr = np.concatenate([y_L[mask_L], y_S[mask_S]]).astype(int)
    t_m3_tr = pd.concat([df.loc[mask_L, "time"], df.loc[mask_S, "time"]], ignore_index=True)
    w_m3_tr = compute_sample_weights(t_m3_tr, 180)

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=15,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=60,
        reg_alpha=1.5, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3.fit(X_m3_tr, y_m3_tr, sample_weight=w_m3_tr)

    m3_payload = {
        "model": clf_m3,
        "feature_cols": m3_cols,
        "symbol": "XAUUSD",
        "timeframe": "M15",
        "half_life_days": 180,
        "sl_atr_mult": 1.75,
        "tp_atr_mult": 2.80,
        "max_hold_bars": 16,
        "architecture_version": "v6_orthogonal_m3_oof_calibrated_hl180d",
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    for p in [
        PROJECT_ROOT / "models" / "lgbm_model3_xauusd_m15.joblib",
        PROJECT_ROOT / "models" / "lgbm_model3_xauusd_m15_hl180d.joblib",
        PROJECT_ROOT / "models" / "live" / "XAUUSD_M3.joblib",
    ]:
        joblib.dump(m3_payload, p)
    print(f"  ✅ Saved OOF-Calibrated Trade-Relative Orthogonal M3 ({len(m3_cols)} features, 1.75x/2.80x ATR) to models/")


def promote_sm1_and_pkl_models():
    print("\n" + "=" * 75)
    print("🚀 STEP 2: Training Upgraded XAUUSD SM1 & Legacy PKL Models (hl=180d)")
    print("=" * 75)
    from features.common.time_session import add_time_and_session_features
    from features.common.structural import add_structural_features, add_asian_range_features
    from features.gbpusd.swing_features import add_swing_capture_features
    from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes

    df = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "XAUUSD_M15.parquet").tail(120000).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume", "time": "Time"}, inplace=True)
    df.set_index("Time", inplace=True)

    tr = np.maximum(df["High"] - df["Low"], np.maximum((df["High"] - df["Close"].shift(1)).abs(), (df["Low"] - df["Close"].shift(1)).abs()))
    df["atr_15"] = tr.rolling(14).mean().bfill()

    df = add_time_and_session_features(df)
    df = add_structural_features(df)
    df = add_asian_range_features(df, session_col="session")

    df["ema_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["ema_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["ema_200"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["dist_ema_20"] = (df["Close"] - df["ema_20"]) / (df["atr_15"] + 1e-6)
    df["dist_ema_50"] = (df["Close"] - df["ema_50"]) / (df["atr_15"] + 1e-6)
    df["dist_ema_200"] = (df["Close"] - df["ema_200"]) / (df["atr_15"] + 1e-6)
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df["atr_4h"] = df["High"].rolling(16).max() - df["Low"].rolling(16).min()
    df["volatility_ratio"] = df["atr_15"] / (df["atr_4h"] + 1e-6)

    if "asian_high" in df.columns and "asian_low" in df.columns:
        state = pd.Series(0, index=df.index)
        closed_above = df["Close"] > df["asian_high"]
        closed_below = df["Close"] < df["asian_low"]
        broke_above = df["High"] > df["asian_high"]
        broke_below = df["Low"] < df["asian_low"]
        state[closed_above] = 1
        state[closed_below] = -1
        state[broke_above & ~closed_above] = 2
        state[broke_below & ~closed_below] = -2
        if "session" in df.columns:
            state[df["session"] == "Asia"] = 0
        df["london_break_state"] = state

    if "session" in df.columns:
        df["session_idx"] = df["session"].astype("category").cat.codes

    df = add_swing_capture_features(df)
    df = add_xauusd_alpha_features(df)

    # Alpha Lab Differentiated Velocity (d1), Convexity (d2), FracDiff & Gold Cross-Asset Divergence
    df["d1_rsi_1b"] = df["rsi_14"].diff(1).fillna(0.0)
    df["d1_rsi_3b"] = df["rsi_14"].diff(3).fillna(0.0)
    df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
    df["d1_dist_ema20_1b"] = df["dist_ema_20"].diff(1).fillna(0.0)
    df["d2_price_atr_1b"] = ((df["Close"].diff(1).diff(1)) / (df["atr_15"] + 1e-6)).fillna(0.0)
    df["gold_thrust_4b_atr"] = ((df["Close"] - df["Close"].shift(4)) / (df["atr_15"] + 1e-6)).fillna(0.0)
    df["d1_gold_thrust_4b"] = df["gold_thrust_4b_atr"].diff(2).fillna(0.0)
    ret1_s = df["Close"].pct_change(1).fillna(0.0)
    ret16_s = df["Close"].pct_change(16).fillna(0.0)
    df["variance_ratio_16_1"] = (ret16_s.rolling(32).var() / (16.0 * ret1_s.rolling(32).var() + 1e-12)).clip(0.0, 5.0).fillna(1.0)
    log_p = np.log(df["Close"].clip(lower=1e-5)).values
    w_fd = [1.0]
    for k_fd in range(1, 16):
        w_fd.append(-w_fd[-1] * (0.40 - k_fd + 1) / k_fd)
    w_fd = np.array(w_fd[::-1])
    fd_arr = np.zeros(len(log_p))
    if len(log_p) >= 16:
        fd_arr[15:] = np.convolve(log_p, w_fd[::-1], mode="valid")
    df["frac_diff_04"] = fd_arr

    from data.triangular_features import get_aux_pair_data
    df_t = pd.DataFrame({"time": pd.to_datetime(df.index, utc=True).astype("datetime64[ms, UTC]")})
    eu_aux = get_aux_pair_data("EURUSD", "M15")
    gu_aux = get_aux_pair_data("GBPUSD", "M15")
    uj_aux = get_aux_pair_data("USDJPY", "M15")
    m_aux = pd.merge_asof(df_t, eu_aux, on="time", direction="backward")
    m_aux = pd.merge_asof(m_aux, gu_aux, on="time", direction="backward")
    m_aux = pd.merge_asof(m_aux, uj_aux, on="time", direction="backward")
    usd_b_4 = (-m_aux["eurusd_close"].pct_change(4) - m_aux["gbpusd_close"].pct_change(4) + m_aux["usdjpy_close"].pct_change(4)) / 3.0
    df["xau_vs_dxy_div_4"] = (df["Close"].pct_change(4).values + usd_b_4.values)
    df["xau_vs_dxy_div_4"] = df["xau_vs_dxy_div_4"].fillna(0.0)
    df["d1_xau_dxy_div_2b"] = df["xau_vs_dxy_div_4"].diff(2).fillna(0.0)

    # Strict 1-Day Lag Macro Merge
    macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "xauusd_macro_daily.csv"
    df_daily = pd.read_csv(macro_path, index_col="Date", parse_dates=True)
    df_daily = add_xauusd_gate_regimes(df_daily).shift(1)
    df_daily.index = pd.to_datetime(df_daily.index, utc=True).normalize()
    df["_date"] = pd.to_datetime(df.index, utc=True).normalize()
    df = df.merge(df_daily, left_on="_date", right_index=True, how="left")
    for col in df_daily.columns:
        df[col] = df[col].ffill().fillna(0.0)

    c_arr = df["Close"].values
    h_arr = df["High"].values
    l_arr = df["Low"].values
    a_arr = df["atr_15"].values
    n = len(df)
    m1_lbl = np.ones(n, dtype=int)
    m3_lbl = np.ones(n, dtype=int)
    sm1_lbl = np.ones(n, dtype=int)
    for i in range(n - 48):
        atr = a_arr[i]
        if np.isnan(atr) or atr <= 0:
            continue
        p0 = c_arr[i]
        # M1/M3: 1.75x SL, 2.80x TP, 16 bars
        tp_d = atr * 2.80
        sl_d = atr * 1.75
        hit_l, hit_s = 0, 0
        for j in range(1, 17):
            if h_arr[i + j] >= p0 + tp_d and l_arr[i + j] > p0 - sl_d:
                hit_l = 1
                break
            if l_arr[i + j] <= p0 - sl_d:
                break
        for j in range(1, 17):
            if l_arr[i + j] <= p0 - tp_d and h_arr[i + j] < p0 + sl_d:
                hit_s = 1
                break
            if h_arr[i + j] >= p0 + sl_d:
                break
        if hit_l == 1 and hit_s == 0:
            m1_lbl[i] = 2
            m3_lbl[i] = 2
        elif hit_s == 1 and hit_l == 0:
            m1_lbl[i] = 0
            m3_lbl[i] = 2

        # SM1: 1.0x SL, 3.0x TP, 48 bars
        tp_sm = atr * 3.0
        sl_sm = atr * 1.0
        sm_l, sm_s = 0, 0
        for j in range(1, 49):
            if h_arr[i + j] >= p0 + tp_sm and l_arr[i + j] > p0 - sl_sm:
                sm_l = 1
                break
            if l_arr[i + j] <= p0 - sl_sm:
                break
        for j in range(1, 49):
            if l_arr[i + j] <= p0 - tp_sm and h_arr[i + j] < p0 + sl_sm:
                sm_s = 1
                break
            if h_arr[i + j] >= p0 + sl_sm:
                break
        if sm_l == 1 and sm_s == 0:
            sm1_lbl[i] = 2
        elif sm_s == 1 and sm_l == 0:
            sm1_lbl[i] = 0

    df["m1_label"] = m1_lbl
    df["m3_label"] = m3_lbl
    df["sm1_label"] = sm1_lbl

    old_cfg = joblib.load(PROJECT_ROOT / "trading" / "models" / "live" / "XAUUSD_config.pkl")
    extra_cols = ["d1_rsi_1b", "d1_rsi_3b", "d2_rsi_1b", "d1_dist_ema20_1b", "d2_price_atr_1b", "variance_ratio_16_1", "frac_diff_04", "xau_vs_dxy_div_4", "d1_xau_dxy_div_2b"]
    m1_feats = list(dict.fromkeys([c for c in old_cfg["m1_feats"] if c in df.columns] + extra_cols))
    sm1_feats = list(dict.fromkeys([c for c in old_cfg["sm1_feats"] if c in df.columns] + extra_cols))
    m3_feats = list(dict.fromkeys([c for c in old_cfg["m3_feats"] if c in df.columns] + ["d1_rsi_1b", "d2_price_atr_1b", "variance_ratio_16_1", "xau_vs_dxy_div_4"]))

    valid_idx = np.arange(len(df)) >= 100
    valid_idx[-50:] = False
    w_tr = compute_sample_weights(pd.Series(df.index[valid_idx]), 180)

    params_mc = {
        "objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
        "boosting_type": "gbdt", "learning_rate": 0.03, "num_leaves": 31,
        "max_depth": 6, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 5, "verbose": -1, "random_state": 42, "n_jobs": -1
    }

    d_m1 = lgb.Dataset(df.loc[valid_idx, m1_feats].fillna(0.0), label=df.loc[valid_idx, "m1_label"].values, weight=w_tr)
    bst_m1 = lgb.train(params_mc, d_m1, num_boost_round=250)

    d_sm1 = lgb.Dataset(df.loc[valid_idx, sm1_feats].fillna(0.0), label=df.loc[valid_idx, "sm1_label"].fillna(1).astype(int).values, weight=w_tr)
    bst_sm1 = lgb.train(params_mc, d_sm1, num_boost_round=250)

    d_m3 = lgb.Dataset(df.loc[valid_idx, m3_feats].fillna(0.0), label=df.loc[valid_idx, "m3_label"].values, weight=w_tr)
    bst_m3 = lgb.train(params_mc, d_m3, num_boost_round=200)

    new_cfg = dict(old_cfg)
    new_cfg["m1_feats"] = m1_feats
    new_cfg["sm1_feats"] = sm1_feats
    new_cfg["m3_feats"] = m3_feats

    trad_live = PROJECT_ROOT / "trading" / "models" / "live"
    joblib.dump(bst_m1, trad_live / "XAUUSD_M1.pkl")
    joblib.dump(bst_sm1, trad_live / "XAUUSD_SM1.pkl")
    joblib.dump(bst_m3, trad_live / "XAUUSD_M3.pkl")
    joblib.dump(new_cfg, trad_live / "XAUUSD_config.pkl")
    print(f"  ✅ Saved Upgraded XAUUSD_M1.pkl ({len(m1_feats)}f), XAUUSD_SM1.pkl ({len(sm1_feats)}f), XAUUSD_M3.pkl ({len(m3_feats)}f), XAUUSD_config.pkl")


def promote_eei_model():
    print("\n" + "=" * 75)
    print("🚀 STEP 3: Training Upgraded XAUUSD 3.5-ATR EEI Detector with d1/d2 Features (hl=365d)")
    print("=" * 75)

    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet").copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["d1_rsi_1b"] = df["rsi_norm"].diff(1).fillna(0.0)
    df["d1_ema_sp_1b"] = df["norm_ema_spread_20_50"].diff(1).fillna(0.0)
    df["d2_ret_1b"] = df["norm_ret_1b"].diff(1).fillna(0.0)
    df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
    df["hour"] = df["time"].dt.hour
    df["dayofweek"] = df["time"].dt.dayofweek

    old_bundle = joblib.load(PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib")
    eei_cols = list(dict.fromkeys(old_bundle["feature_cols"] + ["d1_rsi_1b", "d1_ema_sp_1b", "d2_ret_1b", "d2_rsi_1b"]))
    dir_sens = list(dict.fromkeys(old_bundle["dir_sensitive_cols"] + ["d1_rsi_1b", "d1_ema_sp_1b", "d2_ret_1b", "d2_rsi_1b"]))

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_15"].values
    swings_list = []
    direction = 1
    start_idx = 0
    start_p = l[0]
    ext_idx = 0
    ext_p = h[0]
    for i in range(1, len(c)):
        cur_atr = atr[i] if atr[i] > 0.5 else 1.5
        retrace_dist = 1.5 * cur_atr
        if direction == 1:
            if h[i] > ext_p:
                ext_p = h[i]
                ext_idx = i
            elif (ext_p - l[i]) >= retrace_dist:
                move_atr = (ext_p - start_p) / max(atr[start_idx], 0.5)
                swings_list.append({"dir": "BULL", "start_idx": start_idx, "ext_idx": ext_idx, "start_p": start_p, "move_atr": move_atr})
                direction = -1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = l[i]
        else:
            if l[i] < ext_p:
                ext_p = l[i]
                ext_idx = i
            elif (h[i] - ext_p) >= retrace_dist:
                move_atr = (start_p - ext_p) / max(atr[start_idx], 0.5)
                swings_list.append({"dir": "BEAR", "start_idx": start_idx, "ext_idx": ext_idx, "start_p": start_p, "move_atr": move_atr})
                direction = 1
                start_idx = ext_idx
                start_p = ext_p
                ext_idx = i
                ext_p = h[i]
    swings_df = pd.DataFrame(swings_list)

    records = []
    for _, sw in swings_df.iterrows():
        s_idx = int(sw["start_idx"])
        e_idx = int(sw["ext_idx"])
        if s_idx < 100 or e_idx <= s_idx:
            continue
        s_dir = sw["dir"]
        s_p = float(sw["start_p"])
        target_hit = int(sw["move_atr"] >= 3.50)

        for k in range(s_idx + 1, min(e_idx + 1, s_idx + 9)):
            cur_atr = max(float(atr[k]), 0.50)
            dist_atr = (c[k] - s_p) / cur_atr if s_dir == "BULL" else (s_p - c[k]) / cur_atr
            if 0.35 <= dist_atr <= 1.20:
                row_raw = df.iloc[k]
                dir_mult = 1.0 if s_dir == "BULL" else -1.0
                rec = {"time": df["time"].iloc[k], "label": target_hit}
                for col in eei_cols:
                    val = float(row_raw.get(col, 0.0))
                    if np.isnan(val):
                        val = 0.0
                    if col in dir_sens:
                        val = val * dir_mult
                    elif col in ["rsi_norm", "h1_rsi_norm", "h4_rsi_norm", "d1_rsi_norm"]:
                        val = 50.0 + dir_mult * (val - 50.0)
                    elif col == "close_loc":
                        val = val if s_dir == "BULL" else (1.0 - val)
                    rec[col] = val
                records.append(rec)
                break

    ds = pd.DataFrame(records)
    w_eei = compute_sample_weights(ds["time"], 365)

    clf_eei = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, max_depth=4, num_leaves=15,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=40,
        random_state=42, n_jobs=-1, verbose=-1
    )
    clf_eei.fit(ds[eei_cols], ds["label"].values, sample_weight=w_eei)

    new_bundle = dict(old_bundle)
    new_bundle["model"] = clf_eei
    new_bundle["feature_cols"] = eei_cols
    new_bundle["dir_sensitive_cols"] = dir_sens
    new_bundle["trained_at"] = datetime.now(timezone.utc).isoformat()
    joblib.dump(new_bundle, PROJECT_ROOT / "models" / "xauusd_3_5atr_early_detection_bundle.joblib")
    print(f"  ✅ Saved Upgraded XAUUSD 3.5-ATR EEI Bundle ({len(eei_cols)} features, {len(ds):,} swings, hl=365d)")


if __name__ == "__main__":
    backup_existing_xauusd_models()
    promote_m1_and_orthogonal_m3()
    promote_sm1_and_pkl_models()
    promote_eei_model()
    print("\n🎉 ALL XAU/USD ALPHA LAB & DYNAMIC ATR CHAMPIONS PROMOTED TO PRODUCTION!")
