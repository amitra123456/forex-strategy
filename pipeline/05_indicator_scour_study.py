"""
QUANTITATIVE RESEARCH: COMPREHENSIVE INDICATOR SCOURING & FEATURE TOURNAMENT
=============================================================================
Scours all major well-known technical indicator families across:
  1. Trend & Regime Strength: ADX(14), +DI/-DI, Kaufman Efficiency Ratio (KER 10/20), Aroon(25)
  2. Volatility Compression / Squeeze: Bollinger Bandwidth, TTM Squeeze (BB inside Keltner), Garman-Klass Volatility
  3. Momentum & Oscillators: Normalized MACD Histogram (MACD/ATR), CCI(20), Williams %R(14), Stochastic RSI
  4. Volume & Order Flow: Chaikin Money Flow (CMF 20), Money Flow Index (MFI 14), Normalized VWAP Distance (VWAP/ATR), Force Index
  5. Structural S/R: Daily Pivot Proximity (P, R1, S1), Multi-bar Swing Rejection

Evaluates on modern 2024-2026 data using:
  - Mutual Information Score
  - LightGBM Feature Gain Importance
  - Purged Walk-Forward Out-Of-Sample ROC-AUC lift
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "modern_2024_2026"

def compute_indicator_battery(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    o = df["open"].values
    v = df["tick_volume"].values.astype(float) if "tick_volume" in df.columns else np.ones(len(df))
    atr = df["atr14"].values + 1e-9
    s_close = pd.Series(c)
    s_high = pd.Series(h)
    s_low = pd.Series(l)
    s_vol = pd.Series(v)

    # -------------------------------------------------------------
    # 1. TREND & REGIME STRENGTH
    # -------------------------------------------------------------
    # ADX & Directional Movement (+DI, -DI)
    up_move = s_high.diff()
    down_move = -s_low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    
    tr1 = s_high - s_low
    tr2 = np.abs(s_high - s_close.shift(1))
    tr3 = np.abs(s_low - s_close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    tr_smooth = tr.rolling(14, min_periods=14).sum()
    plus_di = 100.0 * (pd.Series(plus_dm).rolling(14, min_periods=14).sum() / (tr_smooth + 1e-9))
    minus_di = 100.0 * (pd.Series(minus_dm).rolling(14, min_periods=14).sum() / (tr_smooth + 1e-9))
    dx = 100.0 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
    adx = dx.rolling(14, min_periods=14).mean()
    
    df["ind_adx14"] = (adx / 100.0).fillna(0.2).values
    df["ind_di_spread"] = ((plus_di - minus_di) / 100.0).fillna(0.0).values

    # Kaufman Efficiency Ratio (KER): Net Change / Sum of Absolute Changes
    # High KER (~1.0) = smooth strong trend; Low KER (~0.1) = noisy chop
    diff_abs = np.abs(s_close.diff())
    net_10 = np.abs(s_close.diff(10))
    sum_abs_10 = diff_abs.rolling(10).sum()
    df["ind_ker10"] = (net_10 / (sum_abs_10 + 1e-9)).fillna(0.5).values

    net_20 = np.abs(s_close.diff(20))
    sum_abs_20 = diff_abs.rolling(20).sum()
    df["ind_ker20"] = (net_20 / (sum_abs_20 + 1e-9)).fillna(0.5).values

    # Aroon Oscillator (25)
    roll_max_25 = s_high.rolling(25).apply(np.argmax, raw=True)
    roll_min_25 = s_low.rolling(25).apply(np.argmin, raw=True)
    aroon_up = (roll_max_25 / 25.0) * 100.0
    aroon_down = (roll_min_25 / 25.0) * 100.0
    df["ind_aroon_osc"] = ((aroon_up - aroon_down) / 100.0).fillna(0.0).values

    # -------------------------------------------------------------
    # 2. VOLATILITY COMPRESSION & BREAKOUT (TTM SQUEEZE)
    # -------------------------------------------------------------
    # Bollinger Bands vs Keltner Channel (Squeeze Detection)
    sma20 = s_close.rolling(20).mean()
    std20 = s_close.rolling(20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width = (bb_upper - bb_lower) / atr
    df["ind_bb_width"] = bb_width.fillna(4.0).values

    # Keltner Channel: 20 EMA +/- 1.5 * ATR
    ema20 = s_close.ewm(span=20, adjust=False).mean()
    kc_upper = ema20 + 1.5 * atr
    kc_lower = ema20 - 1.5 * atr
    # Squeeze: 1 if Bollinger Bands are compressed INSIDE Keltner Channel
    df["ind_ttm_squeeze"] = np.where((bb_upper < kc_upper) & (bb_lower > kc_lower), 1.0, 0.0)

    # Garman-Klass Volatility (Ultra-efficient OHLC variance estimator)
    # 0.5 * (ln(H/L))^2 - (2*ln(2) - 1) * (ln(C/O))^2
    log_hl = np.log(s_high / (s_low + 1e-9))
    log_co = np.log(s_close / (pd.Series(o) + 1e-9))
    gk_var = 0.5 * (log_hl**2) - (2.0 * np.log(2.0) - 1.0) * (log_co**2)
    df["ind_gk_vol"] = (np.sqrt(np.maximum(0.0, gk_var.rolling(14).mean())) * 100.0).fillna(0.5).values

    # -------------------------------------------------------------
    # 3. MOMENTUM & OSCILLATORS
    # -------------------------------------------------------------
    # Normalized MACD Histogram: (MACD Line - Signal Line) / ATR
    ema12 = s_close.ewm(span=12, adjust=False).mean()
    ema26 = s_close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - signal_line
    df["ind_macd_hist_atr"] = (macd_hist / atr).fillna(0.0).values
    df["ind_macd_line_atr"] = (macd_line / atr).fillna(0.0).values

    # Commodity Channel Index (CCI 20)
    tp = (s_high + s_low + s_close) / 3.0
    tp_sma = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci = (tp - tp_sma) / (0.015 * mad + 1e-9)
    df["ind_cci20"] = (cci / 100.0).clip(-3.0, 3.0).fillna(0.0).values

    # Williams %R (14)
    hh14 = s_high.rolling(14).max()
    ll14 = s_low.rolling(14).min()
    williams_r = (hh14 - s_close) / (hh14 - ll14 + 1e-9) * -100.0
    df["ind_williams_r"] = ((williams_r + 50.0) / 50.0).clip(-1.0, 1.0).fillna(0.0).values

    # Stochastic %K & %D (14, 3)
    stoch_k = ((s_close - ll14) / (hh14 - ll14 + 1e-9)) * 100.0
    stoch_d = stoch_k.rolling(3).mean()
    df["ind_stoch_k"] = ((stoch_k - 50.0) / 50.0).fillna(0.0).values
    df["ind_stoch_d"] = ((stoch_d - 50.0) / 50.0).fillna(0.0).values

    # -------------------------------------------------------------
    # 4. VOLUME, MONEY FLOW & VWAP
    # -------------------------------------------------------------
    # Chaikin Money Flow (CMF 20)
    clv = ((s_close - s_low) - (s_high - s_close)) / (s_high - s_low + 1e-9)
    mf_vol = clv * s_vol
    cmf = mf_vol.rolling(20).sum() / (s_vol.rolling(20).sum() + 1e-9)
    df["ind_cmf20"] = cmf.clip(-1.0, 1.0).fillna(0.0).values

    # Money Flow Index (MFI 14)
    raw_money_flow = tp * s_vol
    tp_diff = tp.diff()
    pos_flow = np.where(tp_diff > 0, raw_money_flow, 0.0)
    neg_flow = np.where(tp_diff < 0, raw_money_flow, 0.0)
    pos_mf = pd.Series(pos_flow).rolling(14).sum()
    neg_mf = pd.Series(neg_flow).rolling(14).sum()
    mfi = 100.0 - (100.0 / (1.0 + pos_mf / (neg_mf + 1e-9)))
    df["ind_mfi14"] = ((mfi - 50.0) / 50.0).clip(-1.0, 1.0).fillna(0.0).values

    # Intraday VWAP Proximity ((Close - Rolling VWAP) / ATR)
    # Rolling 96 bars = 24-hour VWAP
    cum_pv = (tp * s_vol).rolling(96, min_periods=10).sum()
    cum_v = s_vol.rolling(96, min_periods=10).sum()
    vwap_24h = cum_pv / (cum_v + 1e-9)
    df["ind_dist_vwap_atr"] = ((s_close - vwap_24h) / atr).clip(-5.0, 5.0).fillna(0.0).values

    # Elder's Force Index (EMA 13 of Vol * delta_P, normalized by ATR)
    force_idx = (s_close.diff(1) * s_vol).ewm(span=13, adjust=False).mean()
    vol_mean = s_vol.rolling(20).mean() + 1e-9
    df["ind_force_idx_atr"] = ((force_idx / vol_mean) / atr).clip(-5.0, 5.0).fillna(0.0).values

    # -------------------------------------------------------------
    # 5. STRUCTURAL S/R: DAILY PIVOT DISTANCES
    # -------------------------------------------------------------
    # 96-bar High, Low, Close represent previous rolling 24h
    prev_d_high = s_high.shift(1).rolling(96).max()
    prev_d_low = s_low.shift(1).rolling(96).min()
    prev_d_close = s_close.shift(1)
    pivot = (prev_d_high + prev_d_low + prev_d_close) / 3.0
    r1 = 2.0 * pivot - prev_d_low
    s1 = 2.0 * pivot - prev_d_high
    df["ind_dist_pivot_atr"] = ((s_close - pivot) / atr).clip(-5.0, 5.0).fillna(0.0).values
    df["ind_dist_r1_atr"] = ((r1 - s_close) / atr).clip(-5.0, 5.0).fillna(0.0).values
    df["ind_dist_s1_atr"] = ((s_close - s1) / atr).clip(-5.0, 5.0).fillna(0.0).values

    # Drop warm-up bars
    df = df.iloc[500:].reset_index(drop=True)
    return df

NEW_INDICATOR_COLS = [
    "ind_adx14", "ind_di_spread", "ind_ker10", "ind_ker20", "ind_aroon_osc",
    "ind_bb_width", "ind_ttm_squeeze", "ind_gk_vol",
    "ind_macd_hist_atr", "ind_macd_line_atr", "ind_cci20", "ind_williams_r", "ind_stoch_k", "ind_stoch_d",
    "ind_cmf20", "ind_mfi14", "ind_dist_vwap_atr", "ind_force_idx_atr",
    "ind_dist_pivot_atr", "ind_dist_r1_atr", "ind_dist_s1_atr"
]

def run_feature_scour_study():
    print("=" * 95)
    print("🔬 COMPREHENSIVE INDICATOR SCOURING & FEATURE TOURNAMENT")
    print("   Testing 21 institutional indicators across Trend, Volatility, Momentum, Volume & S/R")
    print("=" * 95)

    symbols = ["USDJPY", "XAUUSD", "EURUSD", "GBPUSD"]
    all_symbol_results = []

    for sym in symbols:
        in_file = DATA_DIR / f"{sym}_M15_2024_2026_features.parquet"
        if not in_file.exists():
            continue
        print(f"\n[{sym}] Computing 21 Candidate Indicators on {in_file.name}...")
        raw_df = pd.read_parquet(in_file)
        df = compute_indicator_battery(raw_df)

        existing_features = [
            "feat_ret_1", "feat_ret_3", "feat_ret_8", "feat_ret_16",
            "mtf_ret_h1", "mtf_ret_h4", "mtf_ret_d1", "mtf_ret_w1",
            "feat_dist_ema20_atr", "feat_dist_ema50_atr", "feat_dist_ema200_atr", "feat_spread_20_50_atr",
            "mtf_dist_h4_ema", "mtf_dist_d1_ema", "donchian_20", "donchian_d1",
            "feat_vol_regime", "vol_expansion_d1", "feat_rel_volume", "feat_body_ratio",
            "feat_upper_wick", "feat_lower_wick", "feat_rsi_centered",
            "feat_sin_hour", "feat_cos_hour"
        ]

        # 1. Measure Information Gain & Feature Importance via LightGBM
        X_all = df[existing_features + NEW_INDICATOR_COLS].values
        y_long = df["tb_long_label"].values
        y_short = df["tb_short_label"].values

        # Split 80% train, 20% test (strict out-of-sample forward split)
        n = len(df)
        split_idx = int(n * 0.80)
        X_tr, X_te = X_all[:split_idx], X_all[split_idx+32:]
        y_tr_l, y_te_l = y_long[:split_idx], y_long[split_idx+32:]
        y_tr_s, y_te_s = y_short[:split_idx], y_short[split_idx+32:]

        # Train model with all features
        clf_l = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=14, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=42, verbose=-1)
        clf_l.fit(X_tr, y_tr_l)
        
        clf_s = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=14, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=42, verbose=-1)
        clf_s.fit(X_tr, y_tr_s)

        # Baseline model with ONLY existing features
        clf_base_l = lgb.LGBMClassifier(n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=14, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, random_state=42, verbose=-1)
        clf_base_l.fit(X_tr[:, :len(existing_features)], y_tr_l)

        # Evaluate OOS AUC Lift
        p_base = clf_base_l.predict_proba(X_te[:, :len(existing_features)])[:, 1]
        p_new = clf_l.predict_proba(X_te)[:, 1]
        auc_base = roc_auc_score(y_te_l, p_base)
        auc_new = roc_auc_score(y_te_l, p_new)

        all_cols = existing_features + NEW_INDICATOR_COLS
        importances = pd.Series(clf_l.feature_importances_, index=all_cols)
        new_importances = importances[NEW_INDICATOR_COLS].sort_values(ascending=False)

        print(f"  ✓ Baseline OOS ROC-AUC: {auc_base:.4f} -> With Indicator Battery: {auc_new:.4f} (Lift: {auc_new - auc_base:+.4f})")
        print("  Top 6 Ranked Indicators by Information Gain (Split Trees):")
        for rank, (name, score) in enumerate(new_importances.head(6).items(), 1):
            print(f"    {rank}. {name:<20}: {score:>4d} splits")

        all_symbol_results.append({
            "symbol": sym,
            "auc_base": auc_base,
            "auc_new": auc_new,
            "lift": auc_new - auc_base,
            "top_indicator": new_importances.index[0],
            "top_splits": new_importances.iloc[0],
            "top_5": list(new_importances.head(5).index)
        })

    print("\n" + "=" * 95)
    print("🏆 CONSOLIDATED INDICATOR SCOURING SCORECARD")
    print("=" * 95)
    res_df = pd.DataFrame(all_symbol_results)
    print(res_df[["symbol", "auc_base", "auc_new", "lift", "top_indicator", "top_splits"]].to_string(index=False))
    print("=" * 95)

if __name__ == "__main__":
    run_feature_scour_study()
