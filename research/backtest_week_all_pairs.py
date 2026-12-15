"""
Master 5-Day Weekly Backtest Audit (ANT_FOREX)
==============================================
Evaluates the 5 trading days of current week:
  Monday 2026-09-28 00:00:00 UTC to Friday 2026-10-02 20:00:00 UTC
across all active production pairs and sub-engines:
  1. GBPUSD (M1+M3, SM1, M15 Sniper)
  2. EURUSD (M1+M3, SM1, M15 Sniper)
  3. USDJPY (M1+M3, SM1+SM3, M15 Sniper)
  4. XAUUSD (M1+M3, SM1)
  5. GBPJPY (M1+M3, SM1, M15 Sniper)

Directives Enforced:
  - Breakeven Protection: PERMANENTLY DISABLED BY DESIGN (Rule GEMINI.md)
  - XAUUSD Conforming Scale: $1.00 = 1.0 pip for standard cross-pair comparison
  - Capital Base: $10,000.00 standard account equity reference
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import joblib
import pickle
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features
from features.common.structural import add_structural_features, add_asian_range_features
from features.gbpusd.swing_features import add_swing_capture_features
from features.pairs.xauusd_features import add_xauusd_alpha_features, add_xauusd_gate_regimes

START_WEEK = pd.Timestamp("2026-09-28 00:00:00", tz="UTC")
END_WEEK = pd.Timestamp("2026-10-02 23:59:59", tz="UTC")
WARMUP_START = pd.Timestamp("2026-09-15 00:00:00", tz="UTC")
CAPITAL_BASE = 10000.0

def get_rates(symbol: str) -> pd.DataFrame:
    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
    if rates is None or len(rates) == 0:
        raise ValueError(f"No rates returned for {symbol}")
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s', utc=True) - pd.Timedelta(hours=3) # MT5 UTC+3 to UTC
    if 'volume' not in df.columns and 'tick_volume' in df.columns:
        df['volume'] = df['tick_volume']
    df.sort_values('time', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# =============================================================================
# 1. USDJPY SIMULATION
# =============================================================================
def simulate_usdjpy():
    print("  • Simulating USD/JPY (M1+M3, SM1+SM3, M15 Sniper)...")
    df_raw = get_rates("USDJPY")
    models_dir = PROJECT_ROOT / "models" / "live"
    m1_dict = joblib.load(models_dir / "USDJPY_M1.joblib")
    m3_dict = joblib.load(models_dir / "USDJPY_M3.joblib")
    sm1_long = joblib.load(models_dir / "USDJPY_SM1_LONG.pkl")
    sm1_short = joblib.load(models_dir / "USDJPY_SM1_SHORT.pkl")
    sm3_model = joblib.load(models_dir / "USDJPY_SM3.pkl")
    mtf_bundle = joblib.load(models_dir / "USDJPY_MTF_models.joblib")

    parquet_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_m15_features.parquet"
    base_df = pd.read_parquet(parquet_path)
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
    
    last_base_t = base_df["time"].iloc[-1]
    new_bars = df_raw[df_raw["time"] > last_base_t].copy()
    if len(new_bars) > 0:
        for _, r in new_bars.iterrows():
            last_row = base_df.iloc[-1].copy()
            last_row["time"] = r["time"]
            last_row["open"] = r["open"]
            last_row["high"] = r["high"]
            last_row["low"] = r["low"]
            last_row["close"] = r["close"]
            last_row["volume"] = r["volume"]
            base_df = pd.concat([base_df, pd.DataFrame([last_row])], ignore_index=True)
            
    df = base_df.copy()
    
    # Resample HTF Indicators
    h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
    h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = h1_macd - h1_macd.ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

    h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
    h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = h4_macd - h4_macd.ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

    d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
    d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = d1_macd - d1_macd.ewm(span=9, adjust=False).mean()
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
    d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

    h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

    cols_to_drop = [c for c in (h1_cols + h4_cols + d1_cols) if c in df.columns and c != "time"]
    df = df.drop(columns=cols_to_drop, errors="ignore")

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    c = merged["close"].values
    merged["dist_h1_ema50_atr"] = (c - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)
    merged["dist_h1_ema200_atr"] = (c - merged["h1_ema200"].values) / (merged["h1_atr14"].values + 1e-6)
    merged["h1_ema_spread_20_50"] = (merged["h1_ema20"].values - merged["h1_ema50"].values) / (merged["h1_atr14"].values + 1e-6)

    merged["dist_h4_ema50_atr"] = (c - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)
    merged["dist_h4_ema200_atr"] = (c - merged["h4_ema200"].values) / (merged["h4_atr14"].values + 1e-6)
    merged["h4_ema_spread_20_50"] = (merged["h4_ema20"].values - merged["h4_ema50"].values) / (merged["h4_atr14"].values + 1e-6)

    merged["dist_d1_ema50_atr"] = (c - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["dist_d1_ema200_atr"] = (c - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["d1_ema_spread_20_50"] = (merged["d1_ema20"].values - merged["d1_ema50"].values) / (merged["d1_atr14"].values + 1e-6)
    merged["d1_ema_spread_50_200"] = (merged["d1_ema50"].values - merged["d1_ema200"].values) / (merged["d1_atr14"].values + 1e-6)

    week_mask = (merged["time"] >= START_WEEK) & (merged["time"] <= END_WEEK)
    test_df = merged[week_mask].copy().reset_index(drop=True)
    N = len(test_df)

    m1_cols = m1_dict["feature_cols"]
    m3_cols = m3_dict["feature_cols"]
    for col in m1_cols:
        if col not in test_df.columns: test_df[col] = 0.0
    for col in m3_cols:
        if col not in test_df.columns: test_df[col] = 0.0

    test_df["p_m1"] = m1_dict["model"].predict_proba(test_df[m1_cols].values)[:, 1]
    
    test_df_m3_l = test_df.copy(); test_df_m3_l["trade_direction"] = 1
    test_df["p_m3_long"] = m3_dict["model"].predict_proba(test_df_m3_l[m3_cols].values)[:, 1]
    test_df_m3_s = test_df.copy(); test_df_m3_s["trade_direction"] = -1
    test_df["p_m3_short"] = m3_dict["model"].predict_proba(test_df_m3_s[m3_cols].values)[:, 1]

    sm1_cols = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc", "atr_ratio",
        "sweep_high_reject", "sweep_low_reject",
        "tokyo_fix_reversal_short", "gotobi_pre_fix_long", "zone_short_setup",
        "dist_ema50_atr", "dist_ema200_atr", "round_number_dist", "dist_to_zone", "zone_regime",
        "pre_tokyo_fix_ret", "mins_to_tokyo_fix", "gotobi_day"
    ]
    sm3_cols = [
        "us_10y", "yield_curve_2_10", "us10y_diff_1d", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "sofr_12m", "us_surprise",
        "atr_ratio", "zone_regime", "mins_since_spike", "jpy_broad_ret_4b"
    ]
    for col in sm1_cols + sm3_cols:
        if col not in test_df.columns: test_df[col] = 0.0

    test_df["p_sm1_l"] = sm1_long.predict_proba(test_df[sm1_cols].values)[:, 1]
    test_df["p_sm1_s"] = sm1_short.predict_proba(test_df[sm1_cols].values)[:, 1]
    test_df["p_sm3"] = sm3_model.predict_proba(test_df[sm3_cols].values)[:, 1]

    b = mtf_bundle
    test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
    test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
    test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
    test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)

    hours = test_df["time"].dt.hour
    minutes = test_df["time"].dt.minute
    weekdays = test_df["time"].dt.weekday
    test_df["is_london_fix"] = (hours == 14) | (hours == 15) | ((hours == 16) & (minutes < 45))
    test_df["is_tokyo_postfix"] = (hours == 1) | ((hours == 2) & (minutes <= 30))
    test_df["is_friday_derisk"] = (weekdays == 4) & (hours >= 12)

    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = test_df["atr"].values if "atr" in test_df else (test_df["atr_ratio"].values * 0.15)
    dist_ema200 = test_df["dist_ema200_atr"].values

    p_m1 = test_df["p_m1"].values
    p_m3_l = test_df["p_m3_long"].values
    p_m3_s = test_df["p_m3_short"].values
    p_sm1_l = test_df["p_sm1_l"].values
    p_sm1_s = test_df["p_sm1_s"].values
    p_sm3 = test_df["p_sm3"].values
    zone_regimes = test_df["zone_regime"].values
    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values
    is_london_fix = test_df["is_london_fix"].values
    is_tokyo_postfix = test_df["is_tokyo_postfix"].values
    is_friday_derisk = test_df["is_friday_derisk"].values

    trades = []

    # 1. M1+M3
    last_exit_m1m3 = -1
    sl_mult_m1 = 2.0; tp_mult_m1 = 2.8; max_hold_m1 = 16

    for i in range(N - 1):
        if i <= last_exit_m1m3: continue
        if is_london_fix[i] or is_friday_derisk[i]: continue

        sig = None
        if p_m1[i] >= 0.58 and p_m3_l[i] >= 0.50:
            if not is_tokyo_postfix[i]: sig = "BUY"
        elif p_m1[i] <= 0.42 and p_m3_s[i] >= 0.50:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 0.15
        sl_dist = (sl_mult_m1 * atr_val) + 0.015
        tp_dist = tp_mult_m1 * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h = highs[k]; l = lows[k]; c = closes[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (c - entry_p) / sl_dist
                if float_r >= 0.8 and p_m1[k] < 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (entry_p - c) / sl_dist
                if float_r >= 0.8 and p_m1[k] > 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
        pnl_r = pnl_pips / (sl_dist * 100.0)
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "USDJPY",
            "strategy": "M1_M3_MOMENTUM",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_dist * 100.0,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_m1m3 = exit_idx + 1

    # 2. SM1 + SM3
    last_exit_sm = -1
    sl_mult_sm = 1.5; tp_mult_sm = 2.0; max_hold_sm = 36

    for i in range(N - 1):
        if i <= last_exit_sm: continue
        if is_london_fix[i] or is_friday_derisk[i]: continue
        if abs(dist_ema200[i]) > 13.0: continue

        sig = None
        if p_sm3[i] >= 0.55 and zone_regimes[i] == 0:
            if p_sm1_l[i] >= 0.70: sig = "BUY"
            elif p_sm1_s[i] >= 0.70: sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 0.15
        sl_dist = (sl_mult_sm * atr_val) + 0.045
        tp_dist = tp_mult_sm * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_sm, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
        pnl_r = pnl_pips / (sl_dist * 100.0)
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "USDJPY",
            "strategy": "SM1_SWING_ALPHA",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_dist * 100.0,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_sm = exit_idx + 1

    # 3. M15 Sniper
    last_exit_sn = -1
    sl_pips_mkt = 35.0; tp_pips_mkt = 120.0
    sl_pips_lmt = 30.0; tp_pips_lmt = 125.0
    lmt_offset = 5.0; max_hold_sn = 96

    for i in range(1, N - 1):
        if i <= last_exit_sn: continue
        if is_london_fix[i] or is_friday_derisk[i]: continue
        if abs(dist_ema200[i]) > 13.0: continue

        c1_l = (prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL")
        c2_l = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")
        c1_s = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR")
        c2_s = (prev_states[i] == "BEAR_BEAR_BULL_BULL" and states[i] == "BEAR_BEAR_BULL_BEAR")

        sig = None
        if c1_l or c2_l:
            if p_m1[i] >= 0.55 and p_sm1_l[i] >= 0.50: sig = "BUY"
        elif c1_s or c2_s:
            if p_m1[i] <= 0.45 and p_sm1_s[i] >= 0.50: sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        p0 = opens[entry_idx]
        is_buy = (sig == "BUY")

        sl_p_mkt = p0 - (sl_pips_mkt / 100.0) if is_buy else p0 + (sl_pips_mkt / 100.0)
        tp_p_mkt = p0 + (tp_pips_mkt / 100.0) if is_buy else p0 - (tp_pips_mkt / 100.0)

        exit_p1 = None; exit_r1 = None; exit_idx1 = None
        for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
            h = highs[k]; l = lows[k]
            if is_buy:
                if l <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif h >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
            else:
                if h >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif l <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

        if exit_p1 is None:
            exit_idx1 = min(entry_idx + max_hold_sn - 1, N - 1)
            exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

        pnl_p1 = (exit_p1 - p0) * 100.0 if is_buy else (p0 - exit_p1) * 100.0
        pnl_r1 = pnl_p1 / sl_pips_mkt
        pnl_d1 = pnl_r1 * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "USDJPY",
            "strategy": "M15_SNIPER_PULLBACK",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx1]),
            "direction": sig,
            "entry_price": p0,
            "exit_price": exit_p1,
            "sl_price": sl_p_mkt,
            "tp_price": tp_p_mkt,
            "sl_pips": sl_pips_mkt,
            "pnl_pips": pnl_p1,
            "pnl_dollar": pnl_d1,
            "pnl_r": pnl_r1,
            "exit_reason": f"MKT_{exit_r1}",
            "bars_held": exit_idx1 - entry_idx + 1
        })

        lmt_p = p0 - (lmt_offset / 100.0) if is_buy else p0 + (lmt_offset / 100.0)
        sl_p_lmt = p0 - (sl_pips_mkt / 100.0) if is_buy else p0 + (sl_pips_mkt / 100.0)
        tp_p_lmt = p0 + (tp_pips_mkt / 100.0) if is_buy else p0 - (tp_pips_mkt / 100.0)

        filled = False; fill_idx = None
        for k in range(entry_idx, min(entry_idx + 16, N)):
            if is_buy and lows[k] <= lmt_p:
                filled = True; fill_idx = k; break
            elif (not is_buy) and highs[k] >= lmt_p:
                filled = True; fill_idx = k; break

        if filled:
            exit_p2 = None; exit_r2 = None; exit_idx2 = None
            for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
                h = highs[k]; l = lows[k]
                if is_buy:
                    if l <= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif h >= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break
                else:
                    if h >= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif l <= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break

            if exit_p2 is None:
                exit_idx2 = min(fill_idx + max_hold_sn - 1, N - 1)
                exit_p2 = closes[exit_idx2]; exit_r2 = "EXPIRY"

            pnl_p2 = (exit_p2 - lmt_p) * 100.0 if is_buy else (lmt_p - exit_p2) * 100.0
            pnl_r2 = pnl_p2 / sl_pips_lmt
            pnl_d2 = pnl_r2 * (CAPITAL_BASE * 0.01)

            trades.append({
                "pair": "USDJPY",
                "strategy": "M15_SNIPER_PULLBACK",
                "entry_time": pd.to_datetime(times[fill_idx]),
                "exit_time": pd.to_datetime(times[exit_idx2]),
                "direction": sig,
                "entry_price": lmt_p,
                "exit_price": exit_p2,
                "sl_price": sl_p_lmt,
                "tp_price": tp_p_lmt,
                "sl_pips": sl_pips_lmt,
                "pnl_pips": pnl_p2,
                "pnl_dollar": pnl_d2,
                "pnl_r": pnl_r2,
                "exit_reason": f"LMT_{exit_r2}",
                "bars_held": exit_idx2 - fill_idx + 1
            })
            last_exit_sn = max(exit_idx1, exit_idx2) + 1
        else:
            last_exit_sn = exit_idx1 + 1

    return trades

# =============================================================================
# 2. GBPUSD SIMULATION
# =============================================================================
def simulate_gbpusd():
    print("  • Simulating GBP/USD (M1+M3, SM1, M15 Sniper)...")
    df_raw = get_rates("GBPUSD")
    models_dir = PROJECT_ROOT / "models" / "live"
    sm1_long = joblib.load(models_dir / "GBPUSD_SM1_LONG.pkl")
    sm1_short = joblib.load(models_dir / "GBPUSD_SM1_SHORT.pkl")
    sm1_cfg = joblib.load(models_dir / "GBPUSD_SM1_config.pkl")
    sm1_features = sm1_cfg.get("features", [
        'lower_wick_ratio', 'upper_wick_ratio', 'body_ratio', 'close_loc',
        'long_sweep_depth', 'short_sweep_depth', 'atr_ratio',
        'dist_ema_50', 'dist_ema_200', 'mtf_mom_1h', 'mtf_mom_4h',
        'rsi_14', 'dist_daily_vwap', 'cvd_16', 'vol_z',
        'dist_asian_hi', 'dist_asian_lo', 'hour_sin', 'hour_cos',
        'is_london', 'is_ny', 'is_asia', 'dxy_ret_1d', 'us_2y_z252', 'vix_z'
    ])
    sm3_model = joblib.load(PROJECT_ROOT / "15m_system" / "models" / "live" / "m3_gbpusd.pkl")
    sm3_features = ['us_de_2y_spread_z252', 'dxy_ret_1d', 'vix_z']
    mtf_bundle = joblib.load(models_dir / "GBPUSD_MTF_models.joblib")

    base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet")
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)

    last_base_t = base_df["time"].iloc[-1]
    new_bars = df_raw[df_raw["time"] > last_base_t].copy()
    if len(new_bars) > 0:
        for _, r in new_bars.iterrows():
            last_row = base_df.iloc[-1].copy()
            last_row["time"] = r["time"]
            last_row["open"] = r["open"]
            last_row["high"] = r["high"]
            last_row["low"] = r["low"]
            last_row["close"] = r["close"]
            last_row["volume"] = r["volume"]
            base_df = pd.concat([base_df, pd.DataFrame([last_row])], ignore_index=True)

    df = base_df.copy()

    h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
    h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = h1_macd - h1_macd.ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

    h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
    h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = h4_macd - h4_macd.ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

    d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
    d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = d1_macd - d1_macd.ewm(span=9, adjust=False).mean()
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
    d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

    h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

    cols_to_drop = [c for c in (h1_cols + h4_cols + d1_cols) if c in df.columns and c != "time"]
    df = df.drop(columns=cols_to_drop, errors="ignore")

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    # SM1 Features
    h = merged['high'].values; l = merged['low'].values; c = merged['close'].values; o = merged['open'].values; v = merged['volume'].values
    bar_range = np.maximum(h - l, 1e-9)
    merged['body_ratio'] = np.abs(c - o) / bar_range
    merged['upper_wick_ratio'] = (h - np.maximum(o, c)) / bar_range
    merged['lower_wick_ratio'] = (np.minimum(o, c) - l) / bar_range
    merged['close_loc'] = (c - l) / bar_range
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    merged['atr_15'] = pd.Series(tr, index=merged.index[1:]).rolling(14).mean().bfill()
    merged['atr_ratio'] = merged['atr_15'] / merged['atr_15'].rolling(96).mean().bfill()
    merged['ema_50'] = merged['close'].ewm(span=50, adjust=False).mean()
    merged['ema_200'] = merged['close'].ewm(span=200, adjust=False).mean()
    merged['dist_ema_50'] = (merged['close'] - merged['ema_50']) / (merged['atr_15'] + 1e-9)
    merged['dist_ema_200'] = (merged['close'] - merged['ema_200']) / (merged['atr_15'] + 1e-9)
    merged['mtf_mom_1h'] = (merged['close'] - merged['close'].shift(4)) / (merged['atr_15'] + 1e-9)
    merged['mtf_mom_4h'] = (merged['close'] - merged['close'].shift(16)) / (merged['atr_15'] + 1e-9)
    delta = merged['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    merged['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    typ_price = (h + l + c) / 3.0
    pv = typ_price * v
    merged['vwap'] = pd.Series(pv, index=merged.index).rolling(96).sum() / (pd.Series(v, index=merged.index).rolling(96).sum() + 1e-9)
    merged['dist_daily_vwap'] = (merged['close'] - merged['vwap']) / (merged['atr_15'] + 1e-9)
    delta_vol = np.where(c >= o, v, -v)
    merged['cvd_16'] = pd.Series(delta_vol, index=merged.index).rolling(16).sum() / (pd.Series(v, index=merged.index).rolling(16).sum() + 1e-9)
    merged['vol_z'] = (merged['volume'] - merged['volume'].rolling(96).mean()) / (merged['volume'].rolling(96).std() + 1e-9)
    merged['asian_high'] = merged['high'].rolling(32).max()
    merged['asian_low'] = merged['low'].rolling(32).min()
    merged['dist_asian_hi'] = (merged['asian_high'] - merged['close']) / (merged['atr_15'] + 1e-9)
    merged['dist_asian_lo'] = (merged['close'] - merged['asian_low']) / (merged['atr_15'] + 1e-9)

    hours = merged['time'].dt.hour.values
    merged['hour_sin'] = np.sin(2 * np.pi * hours / 24.0)
    merged['hour_cos'] = np.cos(2 * np.pi * hours / 24.0)
    merged['is_london'] = ((hours >= 7) & (hours < 16)).astype(int)
    merged['is_ny'] = ((hours >= 12) & (hours < 21)).astype(int)
    merged['is_asia'] = ((hours >= 0) & (hours < 8)).astype(int)

    rolling_high_20 = pd.Series(h, index=merged.index).shift(1).rolling(20).max()
    rolling_low_20 = pd.Series(l, index=merged.index).shift(1).rolling(20).min()
    merged['long_sweep_depth'] = np.maximum(0.0, (rolling_low_20 - l) / (merged['atr_15'] + 1e-9))
    merged['is_long_sweep'] = ((l < rolling_low_20) & (c > rolling_low_20) & (merged['long_sweep_depth'] >= 0.06)).astype(int)
    merged['short_sweep_depth'] = np.maximum(0.0, (h - rolling_high_20) / (merged['atr_15'] + 1e-9))
    merged['is_short_sweep'] = ((h > rolling_high_20) & (c < rolling_high_20) & (merged['short_sweep_depth'] >= 0.06)).astype(int)

    try:
        macro_path = PROJECT_ROOT / '15m_system' / 'data' / 'raw' / 'macro_daily.csv'
        df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
        dxy_1d = float(df_daily['dxy'].pct_change().iloc[-1])
        us2y = float(df_daily['us_2y'].iloc[-1])
        us2y_mean = float(df_daily['us_2y'].rolling(252).mean().iloc[-1])
        us2y_std = float(df_daily['us_2y'].rolling(252).std().iloc[-1])
        us2y_z = (us2y - us2y_mean) / (us2y_std + 1e-9)
        vix = float(df_daily['vix'].iloc[-1])
        vix_mean = float(df_daily['vix'].rolling(252).mean().iloc[-1])
        vix_std = float(df_daily['vix'].rolling(252).std().iloc[-1])
        vix_z = (vix - vix_mean) / (vix_std + 1e-9)
    except Exception:
        dxy_1d = 0.0; us2y_z = 0.0; vix_z = 0.0

    merged['dxy_ret_1d'] = dxy_1d
    merged['us_2y_z252'] = us2y_z
    merged['vix_z'] = vix_z
    merged['us_de_2y_spread_z252'] = us2y_z

    week_mask = (merged["time"] >= START_WEEK) & (merged["time"] <= END_WEEK)
    test_df = merged[week_mask].copy().reset_index(drop=True)
    N = len(test_df)

    raw_m15 = test_df[["time", "open", "high", "low", "close", "volume"]].copy()
    test_df["p_m1"] = compute_ml_probabilities(raw_m15, "GBPUSD", "M15")
    test_df["p_m3_long"] = compute_model3_probabilities(raw_m15, "GBPUSD", direction=1, timeframe="M15")
    test_df["p_m3_short"] = compute_model3_probabilities(raw_m15, "GBPUSD", direction=-1, timeframe="M15")

    for col in sm1_features:
        if col not in test_df.columns: test_df[col] = 0.0

    test_df["p_sm1_l"] = sm1_long.predict(test_df[sm1_features])
    test_df["p_sm1_s"] = sm1_short.predict(test_df[sm1_features])

    df_m3_in = pd.DataFrame({
        'us_de_2y_spread_z252': test_df['us_2y_z252'],
        'dxy_ret_1d': test_df['dxy_ret_1d'],
        'vix_z': test_df['vix_z']
    })
    test_df["p_sm3"] = sm3_model.predict_proba(df_m3_in[sm3_features])[:, 1]

    b = mtf_bundle
    for col in b["d1_features"] + b["h4_features"] + b["h1_features"] + b["m15_features"]:
        if col not in test_df.columns: test_df[col] = 0.0

    test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
    test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
    test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
    test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)

    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = (test_df["atr_15"].values * 10000.0)

    p_m1 = test_df["p_m1"].values
    p_m3_l = test_df["p_m3_long"].values
    p_m3_s = test_df["p_m3_short"].values
    p_m15 = test_df["p_m15"].values
    p_h1 = test_df["p_h1"].values

    p_sm1_l = test_df["p_sm1_l"].values
    p_sm1_s = test_df["p_sm1_s"].values
    p_sm3 = test_df["p_sm3"].values

    is_l_sweep = test_df["is_long_sweep"].values
    is_s_sweep = test_df["is_short_sweep"].values
    low_wicks = test_df["lower_wick_ratio"].values
    up_wicks = test_df["upper_wick_ratio"].values
    vwap_dists = test_df["dist_daily_vwap"].values

    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values
    hours_utc = test_df["time"].dt.hour.values

    trades = []

    # 1. M1 + M3
    last_exit_m1m3 = -1
    sl_mult_m1 = 1.85; tp_mult_m1 = 2.85; max_hold_m1 = 16

    for i in range(N - 1):
        if i <= last_exit_m1m3: continue
        h_utc = hours_utc[i]
        if not (9 <= h_utc < 15): continue

        sig = None
        if p_m1[i] >= 0.55 and p_m3_l[i] >= 0.40 and p_m15[i] >= 0.52:
            sig = "BUY"
        elif p_m1[i] <= 0.45 and p_m3_s[i] >= 0.40 and p_m15[i] <= 0.48:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_pips = atrs[i] if atrs[i] > 0 else 15.0
        sl_pips = max(5.0, sl_mult_m1 * atr_pips)
        tp_pips = max(8.0, tp_mult_m1 * atr_pips)

        sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
        tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h = highs[k]; l = lows[k]; c = closes[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (c - entry_p) / (sl_pips / 10000.0)
                if float_r >= 0.8 and p_m1[k] < 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (entry_p - c) / (sl_pips / 10000.0)
                if float_r >= 0.8 and p_m1[k] > 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.02)

        trades.append({
            "pair": "GBPUSD",
            "strategy": "M1_M3_MOMENTUM",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_pips,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_m1m3 = exit_idx + 1

    # 2. SM1 Swing Alpha
    last_exit_sm = -1
    sl_mult_sm = 1.0; tp_mult_sm = 3.0; max_hold_sm = 80

    for i in range(N - 1):
        if i <= last_exit_sm: continue
        h_utc = hours_utc[i]
        if not (6 <= h_utc <= 18): continue

        long_sig = (is_l_sweep[i] and p_sm1_l[i] >= 0.43 and p_sm3[i] >= 0.40 and
                    low_wicks[i] >= 0.30 and vwap_dists[i] <= 0.20 and p_h1[i] >= 0.52)
        short_sig = (is_s_sweep[i] and p_sm1_s[i] >= 0.43 and p_sm3[i] >= 0.40 and
                     up_wicks[i] >= 0.30 and vwap_dists[i] >= -0.20 and p_h1[i] <= 0.48)

        sig = "BUY" if long_sig else ("SELL" if short_sig else None)
        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_pips = atrs[i] if atrs[i] > 0 else 15.0
        sl_pips = (sl_mult_sm * atr_pips) + 2.0
        tp_pips = tp_mult_sm * atr_pips

        sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
        tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_sm, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "GBPUSD",
            "strategy": "SM1_SWING_ALPHA",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_pips,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_sm = exit_idx + 1

    # 3. M15 Sniper
    last_exit_sn = -1
    sl_pips_mkt = 30.0; tp_pips_mkt = 90.0
    sl_pips_lmt = 25.0; tp_pips_lmt = 95.0
    lmt_offset = 5.0; max_hold_sn = 80

    for i in range(1, N - 1):
        if i <= last_exit_sn: continue
        h_utc = hours_utc[i]
        if not (6 <= h_utc <= 18): continue

        c1_l = (prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL")
        c2_l = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")
        c1_s = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR")
        c2_s = (prev_states[i] == "BEAR_BEAR_BULL_BULL" and states[i] == "BEAR_BEAR_BULL_BEAR")

        sig = None
        if c1_l or c2_l:
            if p_m1[i] >= 0.50 and p_m3_l[i] >= 0.40 and p_sm3[i] >= 0.40: sig = "BUY"
        elif c1_s or c2_s:
            if p_m1[i] <= 0.50 and p_m3_s[i] >= 0.40 and p_sm3[i] >= 0.40: sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        p0 = opens[entry_idx]
        is_buy = (sig == "BUY")

        sl_p_mkt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
        tp_p_mkt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

        exit_p1 = None; exit_r1 = None; exit_idx1 = None
        for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
            h = highs[k]; l = lows[k]
            if is_buy:
                if l <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif h >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
            else:
                if h >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif l <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

        if exit_p1 is None:
            exit_idx1 = min(entry_idx + max_hold_sn - 1, N - 1)
            exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

        pnl_p1 = (exit_p1 - p0) * 10000.0 if is_buy else (p0 - exit_p1) * 10000.0
        pnl_r1 = pnl_p1 / sl_pips_mkt
        pnl_d1 = pnl_r1 * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "GBPUSD",
            "strategy": "M15_SNIPER_PULLBACK",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx1]),
            "direction": sig,
            "entry_price": p0,
            "exit_price": exit_p1,
            "sl_price": sl_p_mkt,
            "tp_price": tp_p_mkt,
            "sl_pips": sl_pips_mkt,
            "pnl_pips": pnl_p1,
            "pnl_dollar": pnl_d1,
            "pnl_r": pnl_r1,
            "exit_reason": f"MKT_{exit_r1}",
            "bars_held": exit_idx1 - entry_idx + 1
        })

        lmt_p = p0 - (lmt_offset / 10000.0) if is_buy else p0 + (lmt_offset / 10000.0)
        sl_p_lmt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
        tp_p_lmt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

        filled = False; fill_idx = None
        for k in range(entry_idx, min(entry_idx + 16, N)):
            if is_buy and lows[k] <= lmt_p:
                filled = True; fill_idx = k; break
            elif (not is_buy) and highs[k] >= lmt_p:
                filled = True; fill_idx = k; break

        if filled:
            exit_p2 = None; exit_r2 = None; exit_idx2 = None
            for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
                h = highs[k]; l = lows[k]
                if is_buy:
                    if l <= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif h >= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break
                else:
                    if h >= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif l <= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break

            if exit_p2 is None:
                exit_idx2 = min(fill_idx + max_hold_sn - 1, N - 1)
                exit_p2 = closes[exit_idx2]; exit_r2 = "EXPIRY"

            pnl_p2 = (exit_p2 - lmt_p) * 10000.0 if is_buy else (lmt_p - exit_p2) * 10000.0
            pnl_r2 = pnl_p2 / sl_pips_lmt
            pnl_d2 = pnl_r2 * (CAPITAL_BASE * 0.01)

            trades.append({
                "pair": "GBPUSD",
                "strategy": "M15_SNIPER_PULLBACK",
                "entry_time": pd.to_datetime(times[fill_idx]),
                "exit_time": pd.to_datetime(times[exit_idx2]),
                "direction": sig,
                "entry_price": lmt_p,
                "exit_price": exit_p2,
                "sl_price": sl_p_lmt,
                "tp_price": tp_p_lmt,
                "sl_pips": sl_pips_lmt,
                "pnl_pips": pnl_p2,
                "pnl_dollar": pnl_d2,
                "pnl_r": pnl_r2,
                "exit_reason": f"LMT_{exit_r2}",
                "bars_held": exit_idx2 - fill_idx + 1
            })
            last_exit_sn = max(exit_idx1, exit_idx2) + 1
        else:
            last_exit_sn = exit_idx1 + 1

    return trades

# =============================================================================
# 3. EURUSD SIMULATION
# =============================================================================
def simulate_eurusd():
    print("  • Simulating EUR/USD (M1+M3, SM1, M15 Sniper)...")
    df_raw = get_rates("EURUSD")
    models_dir = PROJECT_ROOT / "models" / "live"
    mtf_bundle = joblib.load(models_dir / "EURUSD_MTF_models.joblib")

    base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet")
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)

    last_base_t = base_df["time"].iloc[-1]
    new_bars = df_raw[df_raw["time"] > last_base_t].copy()
    if len(new_bars) > 0:
        for _, r in new_bars.iterrows():
            last_row = base_df.iloc[-1].copy()
            last_row["time"] = r["time"]
            last_row["open"] = r["open"]
            last_row["high"] = r["high"]
            last_row["low"] = r["low"]
            last_row["close"] = r["close"]
            last_row["volume"] = r["volume"]
            base_df = pd.concat([base_df, pd.DataFrame([last_row])], ignore_index=True)

    df = base_df.copy()

    h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
    h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
    h1["h1_atr14"] = h1_tr.rolling(14).mean()
    h1_delta = h1["close"].diff()
    h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
    h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
    h1["h1_rsi14"] = 100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))
    h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
    h1["h1_macd_hist"] = h1_macd - h1_macd.ewm(span=9, adjust=False).mean()
    h1["h1_ret_4b"] = (h1["close"] / h1["close"].shift(4)) - 1.0
    h1["h1_time_completed"] = h1["time"] + pd.Timedelta(hours=1)

    h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
    h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
    h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
    h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
    h4["h4_atr14"] = h4_tr.rolling(14).mean()
    h4_delta = h4["close"].diff()
    h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
    h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
    h4["h4_rsi14"] = 100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))
    h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
    h4["h4_macd_hist"] = h4_macd - h4_macd.ewm(span=9, adjust=False).mean()
    h4["h4_ret_6b"] = (h4["close"] / h4["close"].shift(6)) - 1.0
    h4["h4_time_completed"] = h4["time"] + pd.Timedelta(hours=4)

    d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
    d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
    d1["d1_atr14"] = d1_tr.rolling(14).mean()
    d1_delta = d1["close"].diff()
    d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
    d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
    d1["d1_rsi14"] = 100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))
    d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
    d1["d1_macd_hist"] = d1_macd - d1_macd.ewm(span=9, adjust=False).mean()
    d1["d1_ret_5d"] = (d1["close"] / d1["close"].shift(5)) - 1.0
    d1["d1_ret_20d"] = (d1["close"] / d1["close"].shift(20)) - 1.0
    d1["d1_time_completed"] = d1["time"] + pd.Timedelta(days=1)

    h1_cols = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
    h4_cols = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
    d1_cols = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

    cols_to_drop = [c for c in (h1_cols + h4_cols + d1_cols) if c in df.columns and c != "time"]
    df = df.drop(columns=cols_to_drop, errors="ignore")

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    h = merged['high'].values; l = merged['low'].values; c = merged['close'].values; o = merged['open'].values
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    merged['atr_15'] = pd.Series(tr, index=merged.index[1:]).rolling(14).mean().bfill()

    week_mask = (merged["time"] >= START_WEEK) & (merged["time"] <= END_WEEK)
    test_df = merged[week_mask].copy().reset_index(drop=True)
    N = len(test_df)

    raw_m15 = test_df[["time", "open", "high", "low", "close", "volume"]].copy()
    test_df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")
    test_df["p_m3_long"] = compute_model3_probabilities(raw_m15, "EURUSD", direction=1, timeframe="M15")
    test_df["p_m3_short"] = compute_model3_probabilities(raw_m15, "EURUSD", direction=-1, timeframe="M15")

    b = mtf_bundle
    for col in b["d1_features"] + b["h4_features"] + b["h1_features"] + b["m15_features"]:
        if col not in test_df.columns: test_df[col] = 0.0

    test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
    test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
    test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
    test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

    test_df["d1_dir"] = np.where(test_df["p_d1"] >= 0.50, "BULL", "BEAR")
    test_df["h4_dir"] = np.where(test_df["p_h4"] >= 0.50, "BULL", "BEAR")
    test_df["h1_dir"] = np.where(test_df["p_h1"] >= 0.50, "BULL", "BEAR")
    test_df["m15_dir"] = np.where(test_df["p_m15"] >= 0.50, "BULL", "BEAR")
    test_df["state_4way"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"] + "_" + test_df["m15_dir"]
    test_df["prev_state"] = test_df["state_4way"].shift(1)

    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = (test_df["atr_15"].values * 10000.0)

    p_m1 = test_df["p_m1"].values
    p_m3_l = test_df["p_m3_long"].values
    p_m3_s = test_df["p_m3_short"].values
    p_h1 = test_df["p_h1"].values

    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values
    hours_utc = test_df["time"].dt.hour.values

    trades = []

    # 1. M1+M3
    last_exit_m1m3 = -1
    sl_mult_m1 = 1.5; tp_mult_m1 = 2.5; max_hold_m1 = 16

    for i in range(N - 1):
        if i <= last_exit_m1m3: continue
        h_utc = hours_utc[i]
        if not (8 <= h_utc <= 16): continue

        sig = None
        if p_m1[i] >= 0.55 and p_m3_l[i] >= 0.40 and p_h1[i] >= 0.52:
            sig = "BUY"
        elif p_m1[i] <= 0.45 and p_m3_s[i] >= 0.40 and p_h1[i] <= 0.48:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_pips = atrs[i] if atrs[i] > 0 else 12.0
        sl_pips = max(4.0, sl_mult_m1 * atr_pips)
        tp_pips = max(6.0, tp_mult_m1 * atr_pips)

        sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
        tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h = highs[k]; l = lows[k]; c = closes[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (c - entry_p) / (sl_pips / 10000.0)
                if float_r >= 0.8 and p_m1[k] < 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (entry_p - c) / (sl_pips / 10000.0)
                if float_r >= 0.8 and p_m1[k] > 0.50:
                    exit_p = c; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "EURUSD",
            "strategy": "M1_M3_MOMENTUM",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_pips,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_m1m3 = exit_idx + 1

    # 2. M15 Sniper
    last_exit_sn = -1
    sl_pips_mkt = 25.0; tp_pips_mkt = 75.0
    sl_pips_lmt = 22.0; tp_pips_lmt = 78.0
    lmt_offset = 3.0; max_hold_sn = 80

    for i in range(1, N - 1):
        if i <= last_exit_sn: continue
        h_utc = hours_utc[i]
        if not (6 <= h_utc <= 18): continue

        c1_l = (prev_states[i] == "BULL_BULL_BULL_BEAR" and states[i] == "BULL_BULL_BULL_BULL")
        c2_l = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL")
        c1_s = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR")
        c2_s = (prev_states[i] == "BEAR_BEAR_BULL_BULL" and states[i] == "BEAR_BEAR_BULL_BEAR")

        sig = None
        if c1_l or c2_l:
            if p_m1[i] >= 0.50 and p_m3_l[i] >= 0.40: sig = "BUY"
        elif c1_s or c2_s:
            if p_m1[i] <= 0.50 and p_m3_s[i] >= 0.40: sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        p0 = opens[entry_idx]
        is_buy = (sig == "BUY")

        sl_p_mkt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
        tp_p_mkt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

        exit_p1 = None; exit_r1 = None; exit_idx1 = None
        for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
            h = highs[k]; l = lows[k]
            if is_buy:
                if l <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif h >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
            else:
                if h >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif l <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

        if exit_p1 is None:
            exit_idx1 = min(entry_idx + max_hold_sn - 1, N - 1)
            exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

        pnl_p1 = (exit_p1 - p0) * 10000.0 if is_buy else (p0 - exit_p1) * 10000.0
        pnl_r1 = pnl_p1 / sl_pips_mkt
        pnl_d1 = pnl_r1 * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "EURUSD",
            "strategy": "M15_SNIPER_PULLBACK",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx1]),
            "direction": sig,
            "entry_price": p0,
            "exit_price": exit_p1,
            "sl_price": sl_p_mkt,
            "tp_price": tp_p_mkt,
            "sl_pips": sl_pips_mkt,
            "pnl_pips": pnl_p1,
            "pnl_dollar": pnl_d1,
            "pnl_r": pnl_r1,
            "exit_reason": f"MKT_{exit_r1}",
            "bars_held": exit_idx1 - entry_idx + 1
        })

        lmt_p = p0 - (lmt_offset / 10000.0) if is_buy else p0 + (lmt_offset / 10000.0)
        sl_p_lmt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
        tp_p_lmt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

        filled = False; fill_idx = None
        for k in range(entry_idx, min(entry_idx + 16, N)):
            if is_buy and lows[k] <= lmt_p:
                filled = True; fill_idx = k; break
            elif (not is_buy) and highs[k] >= lmt_p:
                filled = True; fill_idx = k; break

        if filled:
            exit_p2 = None; exit_r2 = None; exit_idx2 = None
            for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
                h = highs[k]; l = lows[k]
                if is_buy:
                    if l <= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif h >= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break
                else:
                    if h >= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif l <= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break

            if exit_p2 is None:
                exit_idx2 = min(fill_idx + max_hold_sn - 1, N - 1)
                exit_p2 = closes[exit_idx2]; exit_r2 = "EXPIRY"

            pnl_p2 = (exit_p2 - lmt_p) * 10000.0 if is_buy else (lmt_p - exit_p2) * 10000.0
            pnl_r2 = pnl_p2 / sl_pips_lmt
            pnl_d2 = pnl_r2 * (CAPITAL_BASE * 0.01)

            trades.append({
                "pair": "EURUSD",
                "strategy": "M15_SNIPER_PULLBACK",
                "entry_time": pd.to_datetime(times[fill_idx]),
                "exit_time": pd.to_datetime(times[exit_idx2]),
                "direction": sig,
                "entry_price": lmt_p,
                "exit_price": exit_p2,
                "sl_price": sl_p_lmt,
                "tp_price": tp_p_lmt,
                "sl_pips": sl_pips_lmt,
                "pnl_pips": pnl_p2,
                "pnl_dollar": pnl_d2,
                "pnl_r": pnl_r2,
                "exit_reason": f"LMT_{exit_r2}",
                "bars_held": exit_idx2 - fill_idx + 1
            })
            last_exit_sn = max(exit_idx1, exit_idx2) + 1
        else:
            last_exit_sn = exit_idx1 + 1

    return trades

# =============================================================================
# 4. XAUUSD SIMULATION
# =============================================================================
def simulate_xauusd():
    print("  • Simulating XAU/USD (M1+M3, SM1)...")
    rates = mt5.copy_rates_range("XAUUSD", mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
    rename_map = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'Volume', 'time': 'Time'}
    df.rename(columns=rename_map, inplace=True)
    df.set_index('Time', inplace=True)

    df['atr_15'] = calculate_atr(df)
    df = add_time_and_session_features(df)
    df = add_structural_features(df)
    df = add_asian_range_features(df, session_col='session')

    df['ema_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['ema_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['ema_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['dist_ema_20'] = (df['Close'] - df['ema_20']) / df['atr_15']
    df['dist_ema_50'] = (df['Close'] - df['ema_50']) / df['atr_15']
    df['dist_ema_200'] = (df['Close'] - df['ema_200']) / df['atr_15']
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['rsi_14'] = 100 - (100 / (1 + gain / loss))
    df['atr_4h'] = df['High'].rolling(16).max() - df['Low'].rolling(16).min()
    df['volatility_ratio'] = df['atr_15'] / df['atr_4h']

    if 'asian_high' in df.columns and 'asian_low' in df.columns:
        state = pd.Series(0, index=df.index)
        closed_above = df['Close'] > df['asian_high']
        closed_below = df['Close'] < df['asian_low']
        broke_above = df['High'] > df['asian_high']
        broke_below = df['Low'] < df['asian_low']
        state[closed_above] = 1
        state[closed_below] = -1
        state[broke_above & ~closed_above] = 2
        state[broke_below & ~closed_below] = -2
        if 'session' in df.columns: state[df['session'] == 'Asia'] = 0
        df['london_break_state'] = state

    if 'session' in df.columns:
        df['session_idx'] = df['session'].astype('category').cat.codes

    df = add_swing_capture_features(df)
    df = add_xauusd_alpha_features(df)

    try:
        macro_path = os.path.join(PROJECT_ROOT, "15m_system", "data", "raw", "xauusd_macro_daily.csv")
        df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
        df_daily = add_xauusd_gate_regimes(df_daily)
        last_macro = df_daily.iloc[-1]
        for col in ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']:
            df[col] = last_macro[col] if col in last_macro else 0.0
    except Exception:
        for col in ['real_yield_chg20', 'real_yield_z252', 'dxy_ret20', 'gvz_z60', 'gld_ret5']:
            df[col] = 0.0

    m1_model = joblib.load('trading/models/live/XAUUSD_M1.pkl')
    sm1_model = joblib.load('trading/models/live/XAUUSD_SM1.pkl')
    m3_model = joblib.load('trading/models/live/XAUUSD_M3.pkl')
    cfg = joblib.load('trading/models/live/XAUUSD_config.pkl')

    m1_preds = m1_model.predict(df[cfg['m1_feats']])
    sm1_preds = sm1_model.predict(df[cfg['sm1_feats']])
    m3_preds = m3_model.predict(df[cfg['m3_feats']])

    df['m1_up'] = m1_preds[:, 2]
    df['m1_dn'] = m1_preds[:, 0]
    df['sm1_up'] = sm1_preds[:, 2]
    df['sm1_dn'] = sm1_preds[:, 0]
    df['m3_gate'] = m3_preds

    df.reset_index(inplace=True)
    week_mask = (df['Time'] >= START_WEEK) & (df['Time'] <= END_WEEK)
    test_df = df[week_mask].copy().reset_index(drop=True)
    N = len(test_df)

    times = test_df['Time'].values
    opens = test_df['Open'].values
    highs = test_df['High'].values
    lows = test_df['Low'].values
    closes = test_df['Close'].values
    atrs = test_df['atr_15'].values
    vwaps = test_df['dist_daily_vwap'].values

    m1_up = test_df['m1_up'].values
    m1_dn = test_df['m1_dn'].values
    sm1_up = test_df['sm1_up'].values
    sm1_dn = test_df['sm1_dn'].values
    m3_gate = test_df['m3_gate'].values

    trades = []

    # 1. M1+M3
    last_exit_m1 = -1
    sl_mult_m1 = 1.2; tp_mult_m1 = 2.5; max_hold_m1 = 16

    for i in range(N - 1):
        if i <= last_exit_m1: continue

        sig = None
        if m1_up[i] >= 0.38 and m3_gate[i] >= 0.45:
            sig = "BUY"
        elif m1_dn[i] >= 0.38 and m3_gate[i] >= 0.45:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 5.0
        sl_dist = (sl_mult_m1 * atr_val) + 5.0
        tp_dist = tp_mult_m1 * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p) # Conforming $1 = 1.0 pip
        pnl_r = pnl_pips / sl_dist
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.02)

        trades.append({
            "pair": "XAUUSD",
            "strategy": "M1_M3_MOMENTUM",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_dist,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_m1 = exit_idx + 1

    # 2. SM1
    last_exit_sm = -1
    sl_mult_sm = 1.0; tp_mult_sm = 3.0; max_hold_sm = 48

    for i in range(N - 1):
        if i <= last_exit_sm: continue

        sig = None
        if sm1_up[i] >= 0.33 and m3_gate[i] >= 0.15 and vwaps[i] <= 0.30:
            sig = "BUY"
        elif sm1_dn[i] >= 0.33 and m3_gate[i] >= 0.15 and vwaps[i] >= -0.30:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 5.0
        sl_dist = (sl_mult_sm * atr_val) + 5.0
        tp_dist = tp_mult_sm * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_sm, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p)
        pnl_r = pnl_pips / sl_dist
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "XAUUSD",
            "strategy": "SM1_SWING_ALPHA",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_dist,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_sm = exit_idx + 1

    return trades

# =============================================================================
# 5. GBPJPY SIMULATION
# =============================================================================
def simulate_gbpjpy():
    print("  • Simulating GBP/JPY (M1+M3, SM1, M15 Sniper)...")
    models_dir = PROJECT_ROOT / "models" / "live"
    m1_bundle = joblib.load(models_dir / "GBPJPY_M1.joblib")
    m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")
    sm1_long = joblib.load(models_dir / "GBPJPY_SM1_LONG.pkl")
    sm1_short = joblib.load(models_dir / "GBPJPY_SM1_SHORT.pkl")
    sm3_bundle = joblib.load(models_dir / "GBPJPY_SM3.joblib")
    mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")
    sm1_cfg = joblib.load(models_dir / "GBPJPY_SM1_config.pkl")

    base_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "gbpjpy_mtf_features.parquet")
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)

    rates = mt5.copy_rates_range("GBPJPY", mt5.TIMEFRAME_M15, WARMUP_START, END_WEEK)
    df_raw = pd.DataFrame(rates)
    df_raw['time'] = pd.to_datetime(df_raw['time'], unit='s', utc=True) - pd.Timedelta(hours=3)
    if 'volume' not in df_raw.columns and 'tick_volume' in df_raw.columns:
        df_raw['volume'] = df_raw['tick_volume']

    last_base_t = base_df["time"].iloc[-1]
    new_bars = df_raw[df_raw["time"] > last_base_t].copy()
    if len(new_bars) > 0:
        for _, r in new_bars.iterrows():
            last_row = base_df.iloc[-1].copy()
            last_row["time"] = r["time"]
            last_row["open"] = r["open"]
            last_row["high"] = r["high"]
            last_row["low"] = r["low"]
            last_row["close"] = r["close"]
            last_row["volume"] = r["volume"]
            base_df = pd.concat([base_df, pd.DataFrame([last_row])], ignore_index=True)

    df = base_df.copy()
    PIP_MULT = 100.0

    if "tokyo_high" not in df.columns:
        df["date"] = df["time"].dt.date
        tokyo_bars = df[df["time"].dt.hour < 7]
        tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
        tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT
        df = df.merge(tokyo_ranges, on="date", how="left")
        df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
        df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
        df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()

    df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    week_mask = (df["time"] >= START_WEEK) & (df["time"] <= END_WEEK)
    test_df = df[week_mask].copy().reset_index(drop=True)
    N = len(test_df)

    for col in m1_bundle["feature_cols"]:
        if col not in test_df.columns: test_df[col] = 0.0
    for col in m3_bundle["feature_cols"]:
        if col not in test_df.columns: test_df[col] = 0.0
    for col in sm1_cfg["sm1_features"]:
        if col not in test_df.columns: test_df[col] = 0.0
    for col in sm3_bundle["feature_cols"]:
        if col not in test_df.columns: test_df[col] = 0.0

    test_df["p_m1"] = m1_bundle["model"].predict_proba(test_df[m1_bundle["feature_cols"]].values)[:, 1]
    test_df["p_m3"] = m3_bundle["model"].predict_proba(test_df[m3_bundle["feature_cols"]].values)[:, 1]
    test_df["p_sm1_l"] = sm1_long.predict_proba(test_df[sm1_cfg["sm1_features"]].values)[:, 1]
    test_df["p_sm1_s"] = sm1_short.predict_proba(test_df[sm1_cfg["sm1_features"]].values)[:, 1]
    test_df["p_sm3"] = sm3_bundle["model"].predict_proba(test_df[sm3_bundle["feature_cols"]].values)[:, 1]

    b = mtf_bundle
    test_df["p_d1"] = b["clf_d1"].predict_proba(test_df[b["d1_features"]].values)[:, 1]
    test_df["p_h4"] = b["clf_h4"].predict_proba(test_df[b["h4_features"]].values)[:, 1]
    test_df["p_h1"] = b["clf_h1"].predict_proba(test_df[b["h1_features"]].values)[:, 1]
    test_df["p_m15"] = b["clf_m15"].predict_proba(test_df[b["m15_features"]].values)[:, 1]

    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    ema20s = test_df["m15_ema20"].values
    d1_ema50 = test_df["d1_ema50"].values if "d1_ema50" in test_df else closes
    h4_ema50 = test_df["h4_ema50"].values if "h4_ema50" in test_df else closes
    h1_ema50 = test_df["h1_ema50"].values if "h1_ema50" in test_df else closes

    p_m1 = test_df["p_m1"].values
    p_m3 = test_df["p_m3"].values
    p_sm1_l = test_df["p_sm1_l"].values
    p_sm1_s = test_df["p_sm1_s"].values
    p_sm3 = test_df["p_sm3"].values
    p_h4 = test_df["p_h4"].values
    hours_utc = test_df["time"].dt.hour.values

    trades = []

    # 1. M1 + M3
    last_exit_m1 = -1
    sl_pips_m1 = 30.0; tp_pips_m1 = 60.0; max_hold_m1 = 48

    for i in range(N - 1):
        if i <= last_exit_m1: continue
        h_utc = hours_utc[i]
        if not (7 <= h_utc <= 17): continue

        sig = None
        if p_m1[i] >= 0.60 and p_m3[i] >= 0.45 and p_h4[i] >= 0.53 and p_sm1_l[i] >= 0.38:
            sig = "BUY"
        elif p_m1[i] <= 0.40 and p_m3[i] >= 0.45 and p_h4[i] <= 0.47 and p_sm1_s[i] >= 0.38:
            sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        sl_p = entry_p - (sl_pips_m1 / PIP_MULT) if sig == "BUY" else entry_p + (sl_pips_m1 / PIP_MULT)
        tp_p = entry_p + (tp_pips_m1 / PIP_MULT) if sig == "BUY" else entry_p - (tp_pips_m1 / PIP_MULT)

        exit_p = None; exit_reason = None; exit_idx = None
        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h = highs[k]; l = lows[k]
            if sig == "BUY":
                if l <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * PIP_MULT if sig == "BUY" else (entry_p - exit_p) * PIP_MULT
        pnl_r = pnl_pips / sl_pips_m1
        pnl_dollar = pnl_r * (CAPITAL_BASE * 0.01)

        trades.append({
            "pair": "GBPJPY",
            "strategy": "M1_M3_MOMENTUM",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx]),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_pips_m1,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1
        })
        last_exit_m1 = exit_idx + 1

    # 2. M15 Sniper
    last_exit_sn = -1
    sl_pips_mkt = 25.0; tp_pips_mkt = 75.0
    sl_pips_lmt = 10.0; tp_pips_lmt = 90.0
    lmt_offset = 15.0; max_hold_sn = 80

    for i in range(1, N - 1):
        if i <= last_exit_sn: continue
        h_utc = hours_utc[i]
        if not (7 <= h_utc <= 17): continue

        cur_c = closes[i]; prev_c = closes[i - 1]
        cur_e = ema20s[i]; prev_e = ema20s[i - 1]

        d1_bull = cur_c > d1_ema50[i]
        h4_bull = cur_c > h4_ema50[i]
        h1_bull = cur_c > h1_ema50[i]

        setup_l = (d1_bull and (not h4_bull) and (not h1_bull)) or ((not d1_bull) and h4_bull and h1_bull)
        setup_s = ((not d1_bull) and h4_bull and h1_bull) or (d1_bull and (not h4_bull) and (not h1_bull))

        trig_l = setup_l and (prev_c <= prev_e) and (cur_c > cur_e)
        trig_s = setup_s and (prev_c >= prev_e) and (cur_c < cur_e)

        sig = None
        if trig_l:
            if p_m3[i] >= 0.45 and p_sm1_l[i] >= 0.35 and p_sm3[i] >= 0.35: sig = "BUY"
        elif trig_s:
            if p_m3[i] >= 0.45 and p_sm1_s[i] >= 0.35 and p_sm3[i] >= 0.35: sig = "SELL"

        if sig is None: continue

        entry_idx = i + 1
        p0 = opens[entry_idx]
        is_buy = (sig == "BUY")

        sl_p_mkt = p0 - (sl_pips_mkt / PIP_MULT) if is_buy else p0 + (sl_pips_mkt / PIP_MULT)
        tp_p_mkt = p0 + (tp_pips_mkt / PIP_MULT) if is_buy else p0 - (tp_pips_mkt / PIP_MULT)

        exit_p1 = None; exit_r1 = None; exit_idx1 = None
        for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
            h = highs[k]; l = lows[k]
            if is_buy:
                if l <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif h >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
            else:
                if h >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif l <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

        if exit_p1 is None:
            exit_idx1 = min(entry_idx + max_hold_sn - 1, N - 1)
            exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

        pnl_p1 = (exit_p1 - p0) * PIP_MULT if is_buy else (p0 - exit_p1) * PIP_MULT
        pnl_r1 = pnl_p1 / sl_pips_mkt
        pnl_d1 = pnl_r1 * (CAPITAL_BASE * 0.005)

        trades.append({
            "pair": "GBPJPY",
            "strategy": "M15_SNIPER_PULLBACK",
            "entry_time": pd.to_datetime(times[entry_idx]),
            "exit_time": pd.to_datetime(times[exit_idx1]),
            "direction": sig,
            "entry_price": p0,
            "exit_price": exit_p1,
            "sl_price": sl_p_mkt,
            "tp_price": tp_p_mkt,
            "sl_pips": sl_pips_mkt,
            "pnl_pips": pnl_p1,
            "pnl_dollar": pnl_d1,
            "pnl_r": pnl_r1,
            "exit_reason": f"MKT_{exit_r1}",
            "bars_held": exit_idx1 - entry_idx + 1
        })

        lmt_p = p0 - (lmt_offset / PIP_MULT) if is_buy else p0 + (lmt_offset / PIP_MULT)
        sl_p_lmt = p0 - (sl_pips_mkt / PIP_MULT) if is_buy else p0 + (sl_pips_mkt / PIP_MULT)
        tp_p_lmt = p0 + (tp_pips_mkt / PIP_MULT) if is_buy else p0 - (tp_pips_mkt / PIP_MULT)

        filled = False; fill_idx = None
        for k in range(entry_idx, min(entry_idx + 16, N)):
            if is_buy and lows[k] <= lmt_p:
                filled = True; fill_idx = k; break
            elif (not is_buy) and highs[k] >= lmt_p:
                filled = True; fill_idx = k; break

        if filled:
            exit_p2 = None; exit_r2 = None; exit_idx2 = None
            for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
                h = highs[k]; l = lows[k]
                if is_buy:
                    if l <= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif h >= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break
                else:
                    if h >= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif l <= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break

            if exit_p2 is None:
                exit_idx2 = min(fill_idx + max_hold_sn - 1, N - 1)
                exit_p2 = closes[exit_idx2]; exit_r2 = "EXPIRY"

            pnl_p2 = (exit_p2 - lmt_p) * PIP_MULT if is_buy else (lmt_p - exit_p2) * PIP_MULT
            pnl_r2 = pnl_p2 / sl_pips_lmt
            pnl_d2 = pnl_r2 * (CAPITAL_BASE * 0.005)

            trades.append({
                "pair": "GBPJPY",
                "strategy": "M15_SNIPER_PULLBACK",
                "entry_time": pd.to_datetime(times[fill_idx]),
                "exit_time": pd.to_datetime(times[exit_idx2]),
                "direction": sig,
                "entry_price": lmt_p,
                "exit_price": exit_p2,
                "sl_price": sl_p_lmt,
                "tp_price": tp_p_lmt,
                "sl_pips": sl_pips_lmt,
                "pnl_pips": pnl_p2,
                "pnl_dollar": pnl_d2,
                "pnl_r": pnl_r2,
                "exit_reason": f"LMT_{exit_r2}",
                "bars_held": exit_idx2 - fill_idx + 1
            })
            last_exit_sn = max(exit_idx1, exit_idx2) + 1
        else:
            last_exit_sn = exit_idx1 + 1

    return trades

# =============================================================================
# MASTER RUNNER & AGGREGATOR
# =============================================================================
def run_master_week_backtest():
    print("=" * 80)
    print("🏆 ANT_FOREX 5-DAY COMPREHENSIVE MULTI-PAIR BACKTEST AUDIT")
    print("   Period: Monday 2026-09-28 00:00:00 UTC – Friday 2026-10-02 20:00:00 UTC")
    print("   Reference Starting Capital: $10,000.00")
    print("   Breakeven Protection: STRICTLY DISABLED BY DESIGN")
    print("=" * 80)

    if not mt5.initialize():
        print("Failed to initialize MT5!")
        return

    all_trades = []
    
    # Run each pair
    try: all_trades.extend(simulate_usdjpy())
    except Exception as e: print(f"Error simulating USDJPY: {e}")
    
    try: all_trades.extend(simulate_gbpusd())
    except Exception as e: print(f"Error simulating GBPUSD: {e}")
    
    try: all_trades.extend(simulate_eurusd())
    except Exception as e: print(f"Error simulating EURUSD: {e}")
    
    try: all_trades.extend(simulate_xauusd())
    except Exception as e: print(f"Error simulating XAUUSD: {e}")
    
    try: all_trades.extend(simulate_gbpjpy())
    except Exception as e: print(f"Error simulating GBPJPY: {e}")

    mt5.shutdown()

    if not all_trades:
        print("No trades generated across any pair.")
        return

    df_trades = pd.DataFrame(all_trades)
    df_trades.sort_values("entry_time", inplace=True)
    df_trades.reset_index(drop=True, inplace=True)

    csv_path = PROJECT_ROOT / "research" / "current_week_backtest_trades.csv"
    df_trades.to_csv(csv_path, index=False)
    print(f"\n✅ All {len(df_trades)} trades saved to: {csv_path}")

    # Metrics helper
    def calc_stats(group_df):
        n = len(group_df)
        if n == 0:
            return pd.Series({"Trades": 0, "Wins": 0, "Losses": 0, "Win Rate": "0.0%", "Net PnL ($)": 0.0, "Net Pips": 0.0, "Profit Factor": 0.0, "Max DD ($)": 0.0, "Avg Win ($)": 0.0, "Avg Loss ($)": 0.0})
        wins = group_df[group_df["pnl_dollar"] > 0]
        losses = group_df[group_df["pnl_dollar"] <= 0]
        wr = (len(wins) / n) * 100.0
        gp = wins["pnl_dollar"].sum()
        gl = abs(losses["pnl_dollar"].sum())
        pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
        net_d = group_df["pnl_dollar"].sum()
        net_p = group_df["pnl_pips"].sum()
        avg_w = wins["pnl_dollar"].mean() if len(wins) > 0 else 0.0
        avg_l = abs(losses["pnl_dollar"].mean()) if len(losses) > 0 else 0.0

        # Equity curve DD
        eq = CAPITAL_BASE + group_df["pnl_dollar"].cumsum()
        peak = eq.cummax()
        dd = (eq - peak).min()

        return pd.Series({
            "Trades": n,
            "Wins": len(wins),
            "Losses": len(losses),
            "Win Rate": f"{wr:.1f}%",
            "Net PnL ($)": round(net_d, 2),
            "Net Pips": round(net_p, 1),
            "Profit Factor": round(pf, 2),
            "Max DD ($)": round(dd, 2),
            "Avg Win ($)": round(avg_w, 2),
            "Avg Loss ($)": round(avg_l, 2)
        })

    # 1. SUMMARY BY PAIR
    print("\n" + "=" * 80)
    print("📊 1. PERFORMANCE BY PAIR (Monday 2026-09-28 to Friday 2026-10-02)")
    print("=" * 80)
    by_pair = df_trades.groupby("pair").apply(calc_stats)
    print(by_pair.to_string())

    # 2. SUMMARY BY STRATEGY
    print("\n" + "=" * 80)
    print("📊 2. PERFORMANCE BY STRATEGY USED")
    print("=" * 80)
    by_strat = df_trades.groupby("strategy").apply(calc_stats)
    print(by_strat.to_string())

    # 3. BREAKDOWN BY PAIR & STRATEGY
    print("\n" + "=" * 80)
    print("📊 3. BREAKDOWN BY PAIR & STRATEGY")
    print("=" * 80)
    by_pair_strat = df_trades.groupby(["pair", "strategy"]).apply(calc_stats)
    print(by_pair_strat.to_string())

    # 4. DAILY BREAKDOWN
    print("\n" + "=" * 80)
    print("📊 4. DAILY PORTFOLIO PERFORMANCE")
    print("=" * 80)
    df_trades["date"] = df_trades["entry_time"].dt.date
    by_day = df_trades.groupby("date").apply(calc_stats)
    print(by_day.to_string())

    # 5. OVERALL PORTFOLIO STATS
    tot = calc_stats(df_trades)
    print("\n" + "=" * 80)
    print("🏆 5. CONSOLIDATED PORTFOLIO TOTALS (5 TRADING DAYS)")
    print("=" * 80)
    for k, v in tot.items():
        print(f"  {k:20s}: {v}")
    print("=" * 80)

if __name__ == "__main__":
    run_master_week_backtest()
