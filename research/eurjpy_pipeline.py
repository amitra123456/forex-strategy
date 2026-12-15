"""
EUR/JPY Dedicated Research Pipeline (M1 Momentum + M3 Triangular Macro Gate)
============================================================================
Implements:
1. Full Causal Feature Pipeline with Leg Decomposition (EUR/USD x USD/JPY),
   Tokyo Fix / Gotobi calendar, MoF intervention distance (160), European
   energy exposure (Brent/TTF), and cross-asset risk appetite (Nikkei/Euro Stoxx).
2. Clean In-Sample (Sep 2022 - May 2025) vs Out-of-Sample (Jun 2025 - Oct 2026) split.
3. Strictly causal: ZERO lookahead bias, all macro series shifted by 1 day.
4. M1 Directional LightGBM & M3 Triangular Confluence Gate training.
5. Backtesting with dynamic ATR TP/SL (no breakeven, as per project rules).
6. Hourly & session breakdown to identify problematic trading hours.
7. Grid optimization of M1/M3 threshold values and ATR multipliers.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IS_SPLIT_DATE = pd.Timestamp("2025-06-01", tz="UTC")
MACRO_CSV = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
EQUITY_CACHE = PROJECT_ROOT / "data" / "cache" / "eurjpy_macro.parquet"

def build_eurjpy_dataset() -> pd.DataFrame:
    """Loads and synchronizes EURJPY, EURUSD, USDJPY, GBPJPY, and macro daily data."""
    print("Loading and synchronizing EURJPY M15 datasets...")
    df_ej = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURJPY_M15.parquet")
    df_eu = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet")[["time", "close"]].rename(columns={"close": "eurusd_close"})
    df_uj = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "USDJPY_M15.parquet")[["time", "close"]].rename(columns={"close": "usdjpy_close"})
    df_gj = pd.read_parquet(PROJECT_ROOT / "data" / "historical" / "GBPJPY_M15.parquet")[["time", "close"]].rename(columns={"close": "gbpjpy_close"})

    if "volume" not in df_ej.columns and "tick_volume" in df_ej.columns:
        df_ej["volume"] = df_ej["tick_volume"]

    merged = pd.merge(df_ej, df_eu, on="time", how="inner")
    merged = pd.merge(merged, df_uj, on="time", how="inner")
    merged = pd.merge(merged, df_gj, on="time", how="inner")
    merged["time"] = pd.to_datetime(merged["time"], utc=True).astype("datetime64[us, UTC]")
    merged.sort_values("time", inplace=True)
    merged.reset_index(drop=True, inplace=True)

    print(f"Synchronized {len(merged):,} M15 bars from {merged['time'].min()} to {merged['time'].max()}.")
    return merged

def extract_eurjpy_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Extracts 100% causal features for EURJPY Model 1 and Model 3."""
    print("Computing causal features for EURJPY...")
    df = df.copy()
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]
    vol = df["volume"]
    
    # -------------------------------------------------------------
    # 1. Technical & Volatility Baseline
    # -------------------------------------------------------------
    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / (c + 1e-9)
    df["rel_atr_ratio"] = df["atr_14"] / (df["atr_14"].rolling(96).mean() + 1e-9)
    
    for p in [1, 2, 3, 4, 5, 8, 16]:
        df[f"ret_{p}"] = (c - c.shift(p)) / (c.shift(p) + 1e-9)
        
    for p in [20, 50, 100, 200]:
        ema = c.ewm(span=p, adjust=False).mean()
        df[f"dist_ema{p}_atr"] = (c - ema) / (df["atr_14"] + 1e-9)
        if p == 20: ema20 = ema
        elif p == 50: ema50 = ema
        elif p == 200: ema200 = ema
        
    df["ema_spread_20_50"] = (ema20 - ema50) / (df["atr_14"] + 1e-9)
    df["ema_spread_50_200"] = (ema50 - ema200) / (df["atr_14"] + 1e-9)
    
    # Run lengths
    df["prior_run_3_atr"] = (c - c.shift(3)) / (df["atr_14"] + 1e-9)
    df["prior_run_6_atr"] = (c - c.shift(6)) / (df["atr_14"] + 1e-9)
    
    # Candle wicks
    bar_range = (h - l).replace(0, 1e-9)
    df["bar_range_atr"] = bar_range / (df["atr_14"] + 1e-9)
    df["candle_body_ratio"] = abs(c - o) / bar_range
    df["upper_wick_ratio"] = (h - np.maximum(o, c)) / bar_range
    df["lower_wick_ratio"] = (np.minimum(o, c) - l) / bar_range
    df["vol_ratio"] = vol / (vol.rolling(96).mean() + 1e-9)
    
    # RSI
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # -------------------------------------------------------------
    # 2. Leg Decomposition & Triangular Dynamics
    # -------------------------------------------------------------
    df["eurusd_ret_1b"] = (df["eurusd_close"] - df["eurusd_close"].shift(1)) / (df["eurusd_close"].shift(1) + 1e-9)
    df["eurusd_ret_4b"] = (df["eurusd_close"] - df["eurusd_close"].shift(4)) / (df["eurusd_close"].shift(4) + 1e-9)
    df["eurusd_ret_16b"] = (df["eurusd_close"] - df["eurusd_close"].shift(16)) / (df["eurusd_close"].shift(16) + 1e-9)
    
    df["usdjpy_ret_1b"] = (df["usdjpy_close"] - df["usdjpy_close"].shift(1)) / (df["usdjpy_close"].shift(1) + 1e-9)
    df["usdjpy_ret_4b"] = (df["usdjpy_close"] - df["usdjpy_close"].shift(4)) / (df["usdjpy_close"].shift(4) + 1e-9)
    df["usdjpy_ret_16b"] = (df["usdjpy_close"] - df["usdjpy_close"].shift(16)) / (df["usdjpy_close"].shift(16) + 1e-9)
    
    df["gbpjpy_ret_4b"] = (df["gbpjpy_close"] - df["gbpjpy_close"].shift(4)) / (df["gbpjpy_close"].shift(4) + 1e-9)
    
    # Leg Driver: +1 if EUR leg dominates, -1 if JPY leg dominates
    df["leg_driver"] = np.where(abs(df["eurusd_ret_4b"]) > abs(df["usdjpy_ret_4b"]), 1.0, -1.0)
    
    # Broad JPY Return across USDJPY, GBPJPY, EURJPY
    df["jpy_broad_ret_4b"] = (df["usdjpy_ret_4b"] + df["gbpjpy_ret_4b"] + df["ret_4"]) / 3.0
    
    # Triangular Concordance (+1 dual tailwind, -1 opposing drag)
    df["triangular_concordance"] = np.sign(df["eurusd_ret_4b"]) * np.sign(df["usdjpy_ret_4b"])
    
    # Synthetic Mispricing Spread: EURJPY - (EURUSD * USDJPY)
    synth = df["eurusd_close"] * df["usdjpy_close"]
    df["triangular_mispricing"] = (c - synth) / (df["atr_14"] + 1e-9)

    # -------------------------------------------------------------
    # 3. Tokyo-Fix, European Fix, & Gotobi Features
    # -------------------------------------------------------------
    day = df["time"].dt.day
    df["gotobi_day"] = day.isin([5, 10, 15, 20, 25, 30]).astype(float)
    
    time_mins = df["time"].dt.hour * 60 + df["time"].dt.minute
    # Tokyo Fix: 00:55 UTC (55 mins into UTC day)
    df["mins_to_tokyo_fix"] = np.where(time_mins <= 55, 55 - time_mins, 1440 + 55 - time_mins)
    df["is_tokyo_fix_window"] = ((time_mins >= 30) & (time_mins <= 75)).astype(float)
    
    # Pre-Tokyo Fix return (22:00 UTC to current bar)
    df["pre_tokyo_fix_ret"] = (c - c.shift(8)) / (c.shift(8) + 1e-9)
    
    # ECB Fix: 13:15 UTC (795 mins into UTC day)
    df["mins_to_ecb_fix"] = abs(time_mins - 795)
    
    # London Fix: 16:00 UTC (960 mins into UTC day)
    df["mins_to_london_fix"] = abs(time_mins - 960)

    # -------------------------------------------------------------
    # 4. Intervention Risk Features
    # -------------------------------------------------------------
    df["usdjpy_dist_160"] = 160.0 - df["usdjpy_close"]
    df["jpy_spike_flag"] = np.where((df["ret_1"] <= -2.0 * df["atr_pct"]) | (df["usdjpy_ret_1b"] <= -2.0 * df["atr_pct"]), 1.0, 0.0)

    # -------------------------------------------------------------
    # 5. Macro & Cross-Asset Features (Lagged by 1 Day - Zero Lookahead)
    # -------------------------------------------------------------
    if MACRO_CSV.exists():
        macro_df = pd.read_csv(MACRO_CSV, index_col="Date", parse_dates=True)
        macro_df.index = pd.to_datetime(macro_df.index, utc=True)
        # Shift 1 day to guarantee zero lookahead
        macro_lag = macro_df.shift(1).copy()
        
        # German Bund vs US 10Y / BTP
        macro_lag["bund_diff_1d"] = macro_lag["bund_10y"].diff() if "bund_10y" in macro_lag.columns else 0.0
        macro_lag["btp_bund_10y"] = (macro_lag["btp_10y"] - macro_lag["bund_10y"]) if ("btp_10y" in macro_lag.columns and "bund_10y" in macro_lag.columns) else 0.0
        macro_lag["ttf_ret_1d"] = macro_lag["ttf_gas"].pct_change() if "ttf_gas" in macro_lag.columns else 0.0
        macro_lag["brent_ret_1d"] = macro_lag["brent"].pct_change() if "brent" in macro_lag.columns else 0.0
        macro_lag["dxy_ret_1d"] = macro_lag["dxy"].pct_change() if "dxy" in macro_lag.columns else 0.0
        macro_lag["us10y_diff_1d"] = macro_lag["ust10y"].diff() if "ust10y" in macro_lag.columns else 0.0
        macro_lag["vix_diff_1d"] = macro_lag["vix"].diff() if "vix" in macro_lag.columns else 0.0
        
        # Policy path gap: Euribor vs SOFR
        if "euribor_12m" in macro_lag.columns and "sofr_12m" in macro_lag.columns:
            macro_lag["policy_path_gap"] = macro_lag["euribor_12m"] - macro_lag["sofr_12m"]
        else:
            macro_lag["policy_path_gap"] = 0.0
            
        m_cols = ["bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d", "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "policy_path_gap"]
        macro_lag_clean = macro_lag[m_cols].ffill().fillna(0.0)
        macro_lag_clean.index = pd.to_datetime(macro_lag_clean.index, utc=True).astype("datetime64[us, UTC]")
        
        df_merged = pd.merge_asof(
            df.sort_values("time"),
            macro_lag_clean,
            left_on="time",
            right_index=True,
            direction="backward"
        )
        df = df_merged.copy()
    else:
        for mc in ["bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d", "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "policy_path_gap"]:
            df[mc] = 0.0

    # Equity Appetite from Cache (Nikkei & Euro Stoxx)
    if EQUITY_CACHE.exists():
        eq_df = pd.read_parquet(EQUITY_CACHE)
        eq_lag = eq_df.shift(1).copy()
        eq_cols = ["nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread"]
        eq_lag_clean = eq_lag[eq_cols].ffill().fillna(0.0)
        eq_lag_clean.index = pd.to_datetime(eq_lag_clean.index, utc=True).astype("datetime64[us, UTC]")
        
        df_merged = pd.merge_asof(
            df.sort_values("time"),
            eq_lag_clean,
            left_on="time",
            right_index=True,
            direction="backward"
        )
        df = df_merged.copy()
    else:
        df["nikkei_ret_1d"] = 0.0
        df["stoxx_ret_1d"] = 0.0
        df["risk_appetite_spread"] = 0.0

    # EURUSD Realized Volatility Percentile (Is the Euro leg compressed?)
    eu_ret_abs = abs(df["eurusd_ret_4b"])
    df["eurusd_rv_pctile"] = (eu_ret_abs.rolling(96 * 30).rank(pct=True)).fillna(0.50)

    # -------------------------------------------------------------
    # 6. Target Labeling for Model 1 (Directional 4-bar / 1h Return)
    # -------------------------------------------------------------
    fwd_ret_4 = (df["close"].shift(-4) - df["close"]) / (df["atr_14"] + 1e-9)
    df["m1_target"] = (fwd_ret_4 > 0.15).astype(int)

    feature_cols = [
        "ret_1", "ret_2", "ret_3", "ret_5", "ret_8", "ret_16",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema100_atr", "dist_ema200_atr",
        "ema_spread_20_50", "ema_spread_50_200", "prior_run_3_atr", "prior_run_6_atr",
        "atr_pct", "rel_atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "vol_ratio",
        "rsi_14", "eurusd_ret_1b", "eurusd_ret_4b", "eurusd_ret_16b",
        "usdjpy_ret_1b", "usdjpy_ret_4b", "usdjpy_ret_16b", "gbpjpy_ret_4b",
        "leg_driver", "jpy_broad_ret_4b", "triangular_concordance", "triangular_mispricing",
        "gotobi_day", "mins_to_tokyo_fix", "is_tokyo_fix_window", "pre_tokyo_fix_ret",
        "mins_to_ecb_fix", "mins_to_london_fix", "usdjpy_dist_160", "jpy_spike_flag",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d",
        "dxy_ret_1d", "us10y_diff_1d", "vix_diff_1d", "policy_path_gap",
        "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread", "eurusd_rv_pctile"
    ]

    df.dropna(subset=["atr_14"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df, feature_cols

def train_m1_model(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[lgb.Booster, np.ndarray]:
    """Trains Model 1 strictly on In-Sample data with 540-day exponential sample weighting."""
    print("\n[Step 1/3] Training EUR/JPY Model 1 (Directional LightGBM)...")
    
    is_mask = (df["time"] < IS_SPLIT_DATE) & (df["m1_target"].notna())
    df_is = df[is_mask].copy().reset_index(drop=True)
    
    # 540-day exponential decay sample weighting
    max_t = df_is["time"].max()
    days_diff = (max_t - df_is["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0)
    
    train_data = lgb.Dataset(df_is[feature_cols].values, label=df_is["m1_target"].values, weight=weights)
    
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "n_estimators": 140,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "max_depth": 5,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    
    model = lgb.train(params, train_data)
    print("Model 1 trained successfully on In-Sample.")
    
    # Predict probabilities across the full dataset
    p_m1 = model.predict(df[feature_cols].values)
    return model, p_m1

def train_m3_gate_model(df: pd.DataFrame, p_m1: np.ndarray) -> Tuple[lgb.Booster, List[str], np.ndarray, np.ndarray]:
    """
    Trains Model 3 (Macro Confluence & Triangular Gate).
    Labels whether an entry will reach TP (+2.5x ATR) before hitting SL (-1.8x ATR).
    Evaluated for both Bullish (direction=+1) and Bearish (direction=-1).
    """
    print("\n[Step 2/3] Training EUR/JPY Model 3 (Macro Confluence Gate)...")
    df = df.copy()
    df["p_m1"] = p_m1
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)
    
    # Compute attainable target label for training on In-Sample
    # Long trade: reach close + 2.5 ATR before close - 1.8 ATR within 16 bars
    # Short trade: reach close - 2.5 ATR before close + 1.8 ATR within 16 bars
    pip_mult = 100.0
    h, l, c, atr = df["high"], df["low"], df["close"], df["atr_14"]
    
    m3_feat_cols = [
        "p_m1", "conviction_strength", "trade_direction",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
        "prior_run_3_atr", "prior_run_6_atr", "rsi_14", "vol_ratio",
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
        "eurusd_ret_4b", "usdjpy_ret_4b", "leg_driver", "jpy_broad_ret_4b",
        "triangular_concordance", "triangular_mispricing",
        "gotobi_day", "mins_to_tokyo_fix", "is_tokyo_fix_window", "usdjpy_dist_160",
        "bund_diff_1d", "btp_bund_10y", "ttf_ret_1d", "brent_ret_1d",
        "nikkei_ret_1d", "stoxx_ret_1d", "risk_appetite_spread", "eurusd_rv_pctile"
    ]
    
    # We construct pairs of (Long Setup) and (Short Setup) on In-Sample
    is_mask = (df["time"] < IS_SPLIT_DATE).values
    train_rows = []
    
    # Downsample by taking bars with conviction P(M1) >= 0.53 or <= 0.47
    for idx in range(len(df) - 20):
        if not is_mask[idx]:
            continue
        p = p_m1[idx]
        cur_c = c.iloc[idx]
        cur_atr = atr.iloc[idx]
        
        # Test long if P >= 0.52
        if p >= 0.52:
            sl_p = cur_c - 1.8 * cur_atr
            tp_p = cur_c + 2.5 * cur_atr
            hit = 0
            for b in range(1, 17):
                if l.iloc[idx+b] <= sl_p:
                    hit = 0; break
                elif h.iloc[idx+b] >= tp_p:
                    hit = 1; break
            row = {col: df[col].iloc[idx] for col in m3_feat_cols if col != "trade_direction"}
            row["trade_direction"] = 1.0
            row["m3_target"] = hit
            row["time"] = df["time"].iloc[idx]
            train_rows.append(row)
            
        # Test short if P <= 0.48
        if p <= 0.48:
            sl_p = cur_c + 1.8 * cur_atr
            tp_p = cur_c - 2.5 * cur_atr
            hit = 0
            for b in range(1, 17):
                if h.iloc[idx+b] >= sl_p:
                    hit = 0; break
                elif l.iloc[idx+b] <= tp_p:
                    hit = 1; break
            row = {col: df[col].iloc[idx] for col in m3_feat_cols if col != "trade_direction"}
            row["trade_direction"] = -1.0
            row["m3_target"] = hit
            row["time"] = df["time"].iloc[idx]
            train_rows.append(row)
            
    m3_train_df = pd.DataFrame(train_rows)
    print(f"Model 3 In-Sample Training Samples: {len(m3_train_df):,} setups.")
    
    # 540-day decay weighting on M3
    max_t = m3_train_df["time"].max()
    days_diff = (max_t - m3_train_df["time"]).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2) * days_diff / 540.0)
    
    train_data = lgb.Dataset(m3_train_df[m3_feat_cols].values, label=m3_train_df["m3_target"].values, weight=weights)
    
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "n_estimators": 100,
        "learning_rate": 0.04,
        "num_leaves": 23,
        "max_depth": 4,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    
    m3_model = lgb.train(params, train_data)
    print("Model 3 trained successfully on In-Sample.")
    
    # Generate P(M3|Bull) and P(M3|Bear) across full dataset
    base_cols = [c for c in m3_feat_cols if c != "trade_direction"]
    df_bull = df[base_cols].copy()
    df_bull["trade_direction"] = 1.0
    p_m3_bull = m3_model.predict(df_bull[m3_feat_cols].values)
    
    df_bear = df[base_cols].copy()
    df_bear["trade_direction"] = -1.0
    p_m3_bear = m3_model.predict(df_bear[m3_feat_cols].values)
    
    return m3_model, m3_feat_cols, p_m3_bull, p_m3_bear

def simulate_m1_m3(
    df: pd.DataFrame,
    p_m1: np.ndarray,
    p_m3_bull: np.ndarray,
    p_m3_bear: np.ndarray,
    cfg: Dict[str, Any],
    start_date: pd.Timestamp = None,
    end_date: pd.Timestamp = None,
    hour_veto_list: List[int] = None
) -> Dict[str, Any]:
    """Runs realistic M1+M3 momentum backtest with ATR targets and zero lookahead."""
    pip_mult = 100.0
    m1_bull_thr = cfg.get("M1_BULL_THR", 0.55)
    m1_bear_thr = cfg.get("M1_BEAR_THR", 0.45)
    m3_thr = cfg.get("M3_THR", 0.40)
    sl_atr_mult = cfg.get("SL_ATR_MULT", 1.8)
    tp_atr_mult = cfg.get("TP_ATR_MULT", 2.5)
    max_hold_bars = cfg.get("MAX_HOLD_BARS", 16)
    spread_pips = cfg.get("SPREAD_PIPS", 1.2)
    hour_veto = hour_veto_list if hour_veto_list is not None else []
    
    h = df["high"]
    l = df["low"]
    c = df["close"]
    atr = df["atr_14"]
    times = df["time"]
    hours = times.dt.hour
    
    # Triggers
    long_triggers = (p_m1 >= m1_bull_thr) & (p_m3_bull >= m3_thr) & (~hours.isin(hour_veto))
    short_triggers = (p_m1 <= m1_bear_thr) & (p_m3_bear >= m3_thr) & (~hours.isin(hour_veto))
    
    if start_date is not None:
        long_triggers = long_triggers & (times >= start_date)
        short_triggers = short_triggers & (times >= start_date)
    if end_date is not None:
        long_triggers = long_triggers & (times < end_date)
        short_triggers = short_triggers & (times < end_date)
        
    signal_indices = df[long_triggers | short_triggers].index.tolist()
    
    trades = []
    last_exit_idx = 0
    
    for idx in signal_indices:
        if idx <= last_exit_idx or (idx + max_hold_bars + 1) >= len(df):
            continue
            
        is_buy = long_triggers.iloc[idx]
        entry_p = c.iloc[idx]
        cur_atr = atr.iloc[idx]
        entry_time = times.iloc[idx]
        entry_hour = hours.iloc[idx]
        
        sl_dist = sl_atr_mult * cur_atr
        tp_dist = tp_atr_mult * cur_atr
        
        sl_price = entry_p - sl_dist if is_buy else entry_p + sl_dist
        tp_price = entry_p + tp_dist if is_buy else entry_p - tp_dist
        
        hit_tp = False
        hit_sl = False
        exit_p = entry_p
        exit_time = entry_time
        bars_held = 0
        exit_reason = "EXPIRY"
        
        for b in range(1, max_hold_bars + 1):
            cur_idx = idx + b
            bar_h = h.iloc[cur_idx]
            bar_l = l.iloc[cur_idx]
            bars_held = b
            
            # Pessimistic resolution: Check SL before TP
            if is_buy:
                if bar_l <= sl_price:
                    hit_sl = True
                    exit_p = sl_price
                    exit_time = times.iloc[cur_idx]
                    exit_reason = "STOP_LOSS"
                    last_exit_idx = cur_idx
                    break
                elif bar_h >= tp_price:
                    hit_tp = True
                    exit_p = tp_price
                    exit_time = times.iloc[cur_idx]
                    exit_reason = "TAKE_PROFIT"
                    last_exit_idx = cur_idx
                    break
            else:
                if bar_h >= sl_price:
                    hit_sl = True
                    exit_p = sl_price
                    exit_time = times.iloc[cur_idx]
                    exit_reason = "STOP_LOSS"
                    last_exit_idx = cur_idx
                    break
                elif bar_l <= tp_price:
                    hit_tp = True
                    exit_p = tp_price
                    exit_time = times.iloc[cur_idx]
                    exit_reason = "TAKE_PROFIT"
                    last_exit_idx = cur_idx
                    break
                    
        if not (hit_tp or hit_sl):
            cur_idx = idx + max_hold_bars
            exit_p = c.iloc[cur_idx]
            exit_time = times.iloc[cur_idx]
            exit_reason = "EXPIRY"
            last_exit_idx = cur_idx
            
        gross_pips = (exit_p - entry_p) * pip_mult if is_buy else (entry_p - exit_p) * pip_mult
        net_pips = gross_pips - spread_pips # Deduct real spread
        r_mult = net_pips / (sl_dist * pip_mult)
        
        trades.append({
            "entry_time": entry_time,
            "exit_time": exit_time,
            "side": "BUY" if is_buy else "SELL",
            "entry_price": entry_p,
            "exit_price": exit_p,
            "net_pips": round(net_pips, 2),
            "r_mult": round(r_mult, 3),
            "bars_held": bars_held,
            "entry_hour": entry_hour,
            "exit_reason": exit_reason,
            "win": net_pips > 0
        })
        
    tdf = pd.DataFrame(trades)
    if len(tdf) == 0:
        return {"total_trades": 0, "win_rate": 0.0, "net_pips": 0.0, "profit_factor": 0.0, "trades_df": tdf}
        
    wr = float(tdf["win"].mean() * 100)
    net_pips = float(tdf["net_pips"].sum())
    total_r = float(tdf["r_mult"].sum())
    gw = float(tdf[tdf["net_pips"] > 0]["net_pips"].sum())
    gl = float(abs(tdf[tdf["net_pips"] < 0]["net_pips"].sum()))
    pf = round(gw / (gl + 1e-9), 3)
    
    return {
        "total_trades": len(tdf),
        "win_rate": round(wr, 1),
        "net_pips": round(net_pips, 1),
        "total_r": round(total_r, 2),
        "profit_factor": pf,
        "trades_df": tdf
    }

def analyze_hourly_forensics(tdf: pd.DataFrame) -> pd.DataFrame:
    """Analyzes trade win rate, net pips, and profit factor by entry hour of day (UTC)."""
    if len(tdf) == 0:
        return pd.DataFrame()
        
    hourly = tdf.groupby("entry_hour").agg(
        trades=("win", "count"),
        win_rate=("win", lambda s: round(s.mean() * 100, 1)),
        net_pips=("net_pips", lambda s: round(s.sum(), 1)),
        profit_factor=("net_pips", lambda s: round(s[s > 0].sum() / (abs(s[s < 0].sum()) + 1e-9), 2))
    ).reset_index()
    
    hourly["status"] = np.where(hourly["profit_factor"] >= 1.2, "PROFITABLE",
                       np.where(hourly["profit_factor"] <= 0.8, "PROBLEMATIC (VETO CANDIDATE)", "NEUTRAL"))
    return hourly

def run_eurjpy_investigation():
    print("=" * 80)
    print("EUR/JPY DEEP INVESTIGATION: M1/M3 MOMENTUM ENGINE & TIME FORENSICS")
    print("=" * 80)
    
    # 1. Dataset & Features
    df = build_eurjpy_dataset()
    df, feat_cols = extract_eurjpy_features(df)
    print(f"Total features engineered: {len(feat_cols)}")
    
    # 2. Train Models Strictly on In-Sample
    m1_model, p_m1 = train_m1_model(df, feat_cols)
    m3_model, m3_feat_cols, p_m3_bull, p_m3_bear = train_m3_gate_model(df, p_m1)
    
    # 3. Initial Baseline Backtest on In-Sample (All 24 Hours)
    base_cfg = {
        "M1_BULL_THR": 0.55,
        "M1_BEAR_THR": 0.45,
        "M3_THR": 0.40,
        "SL_ATR_MULT": 1.8,
        "TP_ATR_MULT": 2.5,
        "MAX_HOLD_BARS": 16,
        "SPREAD_PIPS": 1.2
    }
    
    print("\n[Step 3/3] Running Baseline In-Sample Backtest (All 24 Hours)...")
    res_is_base = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, base_cfg, end_date=IS_SPLIT_DATE)
    print(f"Baseline In-Sample: Trades={res_is_base['total_trades']} | WR={res_is_base['win_rate']}% | Net={res_is_base['net_pips']:+6.1f}p | R={res_is_base['total_r']:+5.1f}R | PF={res_is_base['profit_factor']}")
    
    # 4. Hourly Forensics to Find Problematic Times
    print("\n--- HOURLY PERFORMANCE FORENSICS (IN-SAMPLE) ---")
    hourly_df = analyze_hourly_forensics(res_is_base["trades_df"])
    print(hourly_df.to_string(index=False))
    
    # Identify Problematic Hours (PF <= 0.85 and Net Pips < 0)
    veto_hours = hourly_df[(hourly_df["profit_factor"] <= 0.85) & (hourly_df["net_pips"] < 0)]["entry_hour"].tolist()
    print(f"\nIdentified Problematic Trading Hours to Veto: {veto_hours} UTC")
    
    # 5. Backtest In-Sample with Problematic Hours Vetoed
    print(f"\nRe-testing In-Sample with Vetoed Hours {veto_hours}...")
    res_is_filtered = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, base_cfg, end_date=IS_SPLIT_DATE, hour_veto_list=veto_hours)
    print(f"Filtered In-Sample: Trades={res_is_filtered['total_trades']} | WR={res_is_filtered['win_rate']}% | Net={res_is_filtered['net_pips']:+6.1f}p | R={res_is_filtered['total_r']:+5.1f}R | PF={res_is_filtered['profit_factor']}")
    
    # 6. Grid Search Optimization of M1/M3 Thresholds & ATR Multipliers on In-Sample
    print("\n--- GRID OPTIMIZATION OF M1/M3 THRESHOLDS & ATR MULTIPLIERS (IN-SAMPLE) ---")
    grid = [
        {"M1_BULL_THR": 0.54, "M1_BEAR_THR": 0.46, "M3_THR": 0.38, "SL_ATR_MULT": 1.5, "TP_ATR_MULT": 2.2, "MAX_HOLD_BARS": 16},
        {"M1_BULL_THR": 0.55, "M1_BEAR_THR": 0.45, "M3_THR": 0.40, "SL_ATR_MULT": 1.6, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 16},
        {"M1_BULL_THR": 0.56, "M1_BEAR_THR": 0.44, "M3_THR": 0.42, "SL_ATR_MULT": 1.8, "TP_ATR_MULT": 2.8, "MAX_HOLD_BARS": 16},
        {"M1_BULL_THR": 0.55, "M1_BEAR_THR": 0.45, "M3_THR": 0.45, "SL_ATR_MULT": 1.5, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 20},
        {"M1_BULL_THR": 0.57, "M1_BEAR_THR": 0.43, "M3_THR": 0.45, "SL_ATR_MULT": 1.5, "TP_ATR_MULT": 2.5, "MAX_HOLD_BARS": 16},
    ]
    
    opt_results = []
    for i, gcfg in enumerate(grid):
        gcfg["SPREAD_PIPS"] = 1.2
        res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, gcfg, end_date=IS_SPLIT_DATE, hour_veto_list=veto_hours)
        res["candidate_id"] = i + 1
        res["cfg"] = gcfg
        opt_results.append(res)
        print(f"  Option {i+1}: M1=[{gcfg['M1_BEAR_THR']:.2f}/{gcfg['M1_BULL_THR']:.2f}], M3>={gcfg['M3_THR']:.2f}, SL={gcfg['SL_ATR_MULT']}x, TP={gcfg['TP_ATR_MULT']}x | Trades={res['total_trades']} | WR={res['win_rate']}% | Net={res['net_pips']:+6.1f}p | PF={res['profit_factor']}")
        
    opt_results.sort(key=lambda x: (x["profit_factor"], x["net_pips"]), reverse=True)
    champ = opt_results[0]
    print(f"\nChampion In-Sample Configuration: Option {champ['candidate_id']} (PF: {champ['profit_factor']}, Net: {champ['net_pips']:+.1f}p)")
    
    # 7. UNTOUCHED OUT-OF-SAMPLE VALIDATION (Jun 2025 - Oct 2026)
    print("\n=========================================================================")
    print("BLIND OUT-OF-SAMPLE (OOS) VALIDATION (June 2025 - October 2026)")
    print("=========================================================================")
    oos_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, champ["cfg"], start_date=IS_SPLIT_DATE, hour_veto_list=veto_hours)
    print(f"Untouched OOS Result: Trades={oos_res['total_trades']} | WR={oos_res['win_rate']}% | Net={oos_res['net_pips']:+6.1f}p | R={oos_res['total_r']:+5.1f}R | PF={oos_res['profit_factor']}")
    
    # 8. Full 4-Year Performance
    full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, champ["cfg"], hour_veto_list=veto_hours)
    print(f"\nFull 4-Year Performance: Trades={full_res['total_trades']} | WR={full_res['win_rate']}% | Net={full_res['net_pips']:+6.1f}p | R={full_res['total_r']:+5.1f}R | PF={full_res['profit_factor']}")
    
    # Save Models and Analysis Output
    out_dir = PROJECT_ROOT / "research" / "eurjpy"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    summary_data = {
        "pair": "EURJPY",
        "champion_cfg": champ["cfg"],
        "veto_hours_utc": veto_hours,
        "hourly_breakdown": hourly_df.to_dict(orient="records"),
        "in_sample": {
            "trades": champ["total_trades"],
            "win_rate": champ["win_rate"],
            "net_pips": champ["net_pips"],
            "total_r": champ["total_r"],
            "profit_factor": champ["profit_factor"]
        },
        "out_of_sample": {
            "trades": oos_res["total_trades"],
            "win_rate": oos_res["win_rate"],
            "net_pips": oos_res["net_pips"],
            "total_r": oos_res["total_r"],
            "profit_factor": oos_res["profit_factor"]
        },
        "full_4y": {
            "trades": full_res["total_trades"],
            "win_rate": full_res["win_rate"],
            "net_pips": full_res["net_pips"],
            "total_r": full_res["total_r"],
            "profit_factor": full_res["profit_factor"]
        }
    }
    
    with open(out_dir / "eurjpy_m1_m3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4)
        
    print(f"\nResearch summary and diagnostics saved to: {out_dir / 'eurjpy_m1_m3_summary.json'}")

if __name__ == "__main__":
    run_eurjpy_investigation()
