"""
GBP/USD 1-Year Comprehensive Simulation & Forensic Loss Anatomy
===============================================================
Evaluation Window: October 01, 2025 00:00:00 UTC - October 01, 2026 23:59:59 UTC
Split Boundaries:
  - In-Sample (IS):    2025-10-01 to 2025-12-24 23:59:59 UTC
  - Purge Embargo:     2025-12-25 to 2025-12-31 23:59:59 UTC (7-Day Air Gap)
  - 100% Blind OOS:   2026-01-01 to 2026-10-01 23:59:59 UTC (9 Full Months)

Portfolio Engines Evaluated:
  1. M1_M3_MOMENTUM (Hours 09-15 UTC, Dyn ATR 1.85x SL / 2.85x TP, Max Hold 16, Rolling Alpha Exit >= +0.8R)
  2. SM1_SWING_ALPHA (Hours 06-18 UTC, 20-bar sweeps, Dyn ATR 1.0x+2p SL / 3.0x TP, Max Hold 80)
  3. M15_SNIPER_PULLBACK (Option 4 Split Entry: 0.5% Mkt 30p SL/90p TP + 0.5% Lmt 25p SL/95p TP, Max Hold 80)

Tracking:
  - Full MFE/MAE excursions (R and pips)
  - Speed to stop (instant knives <= 3 bars vs slow bleeders > 8 bars)
  - Session hour, day of week, ATR regimes
  - MTF alignment (D1/H4/H1/M15 TrendNet)
  - Rolling Alpha exit behavior and round-trip bleed
"""

import sys
import os
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

MODELS_DIR = PROJECT_ROOT / "models" / "live"
CAPITAL_BASE = 10000.0
RISK_PCT = 0.01  # 1.0% = $100

START_EVAL = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
END_EVAL = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")
SPLIT_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

def run_simulation():
    print("=" * 85)
    print("🔍 GBP/USD 1-YEAR COMPREHENSIVE SIMULATION & LOSING TRADE FORENSICS")
    print(f"   Window:            {START_EVAL} to {END_EVAL}")
    print(f"   In-Sample:         {START_EVAL} to {SPLIT_CUTOFF}")
    print(f"   Purge Embargo:     2025-12-25 to 2025-12-31 (7 Days)")
    print(f"   100% Blind OOS:    {OOS_START} to {END_EVAL}")
    print(f"   Capital Base:      ${CAPITAL_BASE:,.2f} | Risk Budget: {RISK_PCT*100:.1f}% ($100.00/trade)")
    print("=" * 85)

    # 1. Load historical base parquet
    base_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
    print(f"   Loading historical features from {base_path}...")
    base_df = pd.read_parquet(base_path)
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
    base_df.sort_values("time", inplace=True)
    base_df.reset_index(drop=True, inplace=True)

    if "volume" not in base_df.columns and "tick_volume" in base_df.columns:
        base_df["volume"] = base_df["tick_volume"]

    df = base_df.copy()

    # 2. Resample HTF Indicators with full historical depth
    print("   Resampling HTF indicators (H1, H4, D1) with backward merge_asof...")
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

    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[us, UTC]")
    h1["h1_time_completed"] = pd.to_datetime(h1["h1_time_completed"], utc=True).astype("datetime64[us, UTC]")
    h4["h4_time_completed"] = pd.to_datetime(h4["h4_time_completed"], utc=True).astype("datetime64[us, UTC]")
    d1["d1_time_completed"] = pd.to_datetime(d1["d1_time_completed"], utc=True).astype("datetime64[us, UTC]")

    merged = pd.merge_asof(df.sort_values("time"), h1[h1_cols].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), h4[h4_cols].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
    merged = pd.merge_asof(merged.sort_values("time"), d1[d1_cols].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

    # M15 & SM1 Features
    print("   Computing M15 & SM1 Swing indicators...")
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

    rolling_high_20 = pd.Series(h, index=merged.index).shift(1).rolling(20).max()
    rolling_low_20 = pd.Series(l, index=merged.index).shift(1).rolling(20).min()
    merged['long_sweep_depth'] = np.maximum(0.0, (rolling_low_20 - l) / (merged['atr_15'] + 1e-9))
    merged['is_long_sweep'] = ((l < rolling_low_20) & (c > rolling_low_20) & (merged['long_sweep_depth'] >= 0.06)).astype(int)
    merged['short_sweep_depth'] = np.maximum(0.0, (h - rolling_high_20) / (merged['atr_15'] + 1e-9))
    merged['is_short_sweep'] = ((h > rolling_high_20) & (c < rolling_high_20) & (merged['short_sweep_depth'] >= 0.06)).astype(int)

    # Macro fillers if absent
    for col in ['dxy_ret_1d', 'us_2y_z252', 'vix_z', 'us_de_2y_spread_z252']:
        if col not in merged.columns:
            merged[col] = 0.0

    # 3. Filter Evaluation Window
    eval_mask = (merged["time"] >= START_EVAL) & (merged["time"] <= END_EVAL)
    test_df = merged[eval_mask].copy().reset_index(drop=True)
    N = len(test_df)
    print(f"   Extracted evaluation slice: {N:,} M15 bars ({test_df['time'].iloc[0]} to {test_df['time'].iloc[-1]})")

    # 4. Load Models & Features
    print("   Loading Models & Computing Signals...")
    sm1_long = joblib.load(MODELS_DIR / "GBPUSD_SM1_LONG.pkl")
    sm1_short = joblib.load(MODELS_DIR / "GBPUSD_SM1_SHORT.pkl")
    sm1_cfg = joblib.load(MODELS_DIR / "GBPUSD_SM1_config.pkl")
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
    mtf_bundle = joblib.load(MODELS_DIR / "GBPUSD_MTF_models.joblib")

    # Compute M1 & M3 probabilities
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

    # Pre-extract numpy arrays for blazing speed
    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = (test_df["atr_15"].values * 10000.0)
    atr_ratios = test_df["atr_ratio"].values

    p_m1 = test_df["p_m1"].values
    p_m3_l = test_df["p_m3_long"].values
    p_m3_s = test_df["p_m3_short"].values
    p_m15 = test_df["p_m15"].values
    p_h1 = test_df["p_h1"].values
    p_h4 = test_df["p_h4"].values
    p_d1 = test_df["p_d1"].values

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
    days_of_week = test_df["time"].dt.day_name().values

    trades = []

    # =========================================================================
    # ENGINE 1: M1_M3_MOMENTUM
    # =========================================================================
    print("   Simulating Strategy 1: M1_M3_MOMENTUM with MFE/MAE forensics...")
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
        peak_fav_pips = 0.0; peak_adv_pips = 0.0; bar_adv = entry_idx

        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h_k = highs[k]; l_k = lows[k]; c_k = closes[k]
            fav = (h_k - entry_p) * 10000.0 if sig == "BUY" else (entry_p - l_k) * 10000.0
            adv = (entry_p - l_k) * 10000.0 if sig == "BUY" else (h_k - entry_p) * 10000.0

            if fav > peak_fav_pips: peak_fav_pips = fav
            if adv > peak_adv_pips:
                peak_adv_pips = adv
                bar_adv = k

            if sig == "BUY":
                if l_k <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h_k >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (c_k - entry_p) / (sl_pips / 10000.0)
                if float_r >= 0.8 and p_m1[k] < 0.50:
                    exit_p = c_k; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
            else:
                if h_k >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l_k <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (entry_p - c_k) / (sl_pips / 10000.0)
                if float_r >= 0.8 and p_m1[k] > 0.50:
                    exit_p = c_k; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

        entry_dt = pd.to_datetime(times[entry_idx], utc=True)
        if entry_dt < SPLIT_CUTOFF:
            split_label = "IN_SAMPLE"
        elif entry_dt >= OOS_START:
            split_label = "OOS"
        else:
            split_label = "EMBARGO"

        trades.append({
            "pair": "GBPUSD",
            "strategy": "M1_M3_MOMENTUM",
            "tranche": "M1_CORE",
            "entry_time": entry_dt,
            "exit_time": pd.to_datetime(times[exit_idx], utc=True),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_pips": sl_pips,
            "tp_pips": tp_pips,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1,
            "mfe_pips": peak_fav_pips,
            "mfe_r": peak_fav_pips / sl_pips,
            "mae_pips": peak_adv_pips,
            "mae_r": peak_adv_pips / sl_pips,
            "bars_to_max_adv": bar_adv - entry_idx + 1,
            "entry_hour": hours_utc[i],
            "entry_dow": days_of_week[i],
            "entry_atr": atr_pips,
            "entry_atr_ratio": atr_ratios[i],
            "p_m1": p_m1[i],
            "p_m3": p_m3_l[i] if sig == "BUY" else p_m3_s[i],
            "p_sm1": p_sm1_l[i] if sig == "BUY" else p_sm1_s[i],
            "p_sm3": p_sm3[i],
            "p_h1": p_h1[i],
            "p_h4": p_h4[i],
            "p_d1": p_d1[i],
            "d1_trend": test_df["d1_dir"].iloc[i],
            "h4_trend": test_df["h4_dir"].iloc[i],
            "h1_trend": test_df["h1_dir"].iloc[i],
            "m15_trend": test_df["m15_dir"].iloc[i],
            "state_4way": states[i],
            "split_label": split_label,
            "is_oos": (split_label == "OOS")
        })
        last_exit_m1m3 = exit_idx + 1

    # =========================================================================
    # ENGINE 2: SM1_SWING_ALPHA
    # =========================================================================
    print("   Simulating Strategy 2: SM1_SWING_ALPHA with MFE/MAE forensics...")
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
        peak_fav_pips = 0.0; peak_adv_pips = 0.0; bar_adv = entry_idx

        for k in range(entry_idx, min(entry_idx + max_hold_sm, N)):
            h_k = highs[k]; l_k = lows[k]
            fav = (h_k - entry_p) * 10000.0 if sig == "BUY" else (entry_p - l_k) * 10000.0
            adv = (entry_p - l_k) * 10000.0 if sig == "BUY" else (h_k - entry_p) * 10000.0

            if fav > peak_fav_pips: peak_fav_pips = fav
            if adv > peak_adv_pips:
                peak_adv_pips = adv
                bar_adv = k

            if sig == "BUY":
                if l_k <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h_k >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h_k >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l_k <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

        entry_dt = pd.to_datetime(times[entry_idx], utc=True)
        if entry_dt < SPLIT_CUTOFF:
            split_label = "IN_SAMPLE"
        elif entry_dt >= OOS_START:
            split_label = "OOS"
        else:
            split_label = "EMBARGO"

        trades.append({
            "pair": "GBPUSD",
            "strategy": "SM1_SWING_ALPHA",
            "tranche": "SM1_SWING",
            "entry_time": entry_dt,
            "exit_time": pd.to_datetime(times[exit_idx], utc=True),
            "direction": sig,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_pips": sl_pips,
            "tp_pips": tp_pips,
            "pnl_pips": pnl_pips,
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "bars_held": exit_idx - entry_idx + 1,
            "mfe_pips": peak_fav_pips,
            "mfe_r": peak_fav_pips / sl_pips,
            "mae_pips": peak_adv_pips,
            "mae_r": peak_adv_pips / sl_pips,
            "bars_to_max_adv": bar_adv - entry_idx + 1,
            "entry_hour": hours_utc[i],
            "entry_dow": days_of_week[i],
            "entry_atr": atr_pips,
            "entry_atr_ratio": atr_ratios[i],
            "p_m1": p_m1[i],
            "p_m3": p_m3_l[i] if sig == "BUY" else p_m3_s[i],
            "p_sm1": p_sm1_l[i] if sig == "BUY" else p_sm1_s[i],
            "p_sm3": p_sm3[i],
            "p_h1": p_h1[i],
            "p_h4": p_h4[i],
            "p_d1": p_d1[i],
            "d1_trend": test_df["d1_dir"].iloc[i],
            "h4_trend": test_df["h4_dir"].iloc[i],
            "h1_trend": test_df["h1_dir"].iloc[i],
            "m15_trend": test_df["m15_dir"].iloc[i],
            "state_4way": states[i],
            "split_label": split_label,
            "is_oos": (split_label == "OOS")
        })
        last_exit_sm = exit_idx + 1

    # =========================================================================
    # ENGINE 3: M15_SNIPER_PULLBACK (Option 4 Split Entry)
    # =========================================================================
    print("   Simulating Strategy 3: M15_SNIPER_PULLBACK with MFE/MAE forensics...")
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
        peak_fav_mkt = 0.0; peak_adv_mkt = 0.0; bar_adv_mkt = entry_idx

        for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
            h_k = highs[k]; l_k = lows[k]
            fav = (h_k - p0) * 10000.0 if is_buy else (p0 - l_k) * 10000.0
            adv = (p0 - l_k) * 10000.0 if is_buy else (h_k - p0) * 10000.0
            if fav > peak_fav_mkt: peak_fav_mkt = fav
            if adv > peak_adv_mkt:
                peak_adv_mkt = adv
                bar_adv_mkt = k

            if is_buy:
                if l_k <= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif h_k >= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break
            else:
                if h_k >= sl_p_mkt: exit_p1 = sl_p_mkt; exit_r1 = "SL"; exit_idx1 = k; break
                elif l_k <= tp_p_mkt: exit_p1 = tp_p_mkt; exit_r1 = "TP"; exit_idx1 = k; break

        if exit_p1 is None:
            exit_idx1 = min(entry_idx + max_hold_sn - 1, N - 1)
            exit_p1 = closes[exit_idx1]; exit_r1 = "EXPIRY"

        pnl_p1 = (exit_p1 - p0) * 10000.0 if is_buy else (p0 - exit_p1) * 10000.0
        pnl_r1 = pnl_p1 / sl_pips_mkt
        pnl_d1 = pnl_r1 * (CAPITAL_BASE * 0.005)

        entry_dt = pd.to_datetime(times[entry_idx], utc=True)
        if entry_dt < SPLIT_CUTOFF:
            split_label = "IN_SAMPLE"
        elif entry_dt >= OOS_START:
            split_label = "OOS"
        else:
            split_label = "EMBARGO"

        trades.append({
            "pair": "GBPUSD",
            "strategy": "M15_SNIPER_PULLBACK",
            "tranche": "MKT_TRANCHE",
            "entry_time": entry_dt,
            "exit_time": pd.to_datetime(times[exit_idx1], utc=True),
            "direction": sig,
            "entry_price": p0,
            "exit_price": exit_p1,
            "sl_pips": sl_pips_mkt,
            "tp_pips": tp_pips_mkt,
            "pnl_pips": pnl_p1,
            "pnl_dollar": pnl_d1,
            "pnl_r": pnl_r1,
            "exit_reason": f"MKT_{exit_r1}",
            "bars_held": exit_idx1 - entry_idx + 1,
            "mfe_pips": peak_fav_mkt,
            "mfe_r": peak_fav_mkt / sl_pips_mkt,
            "mae_pips": peak_adv_mkt,
            "mae_r": peak_adv_mkt / sl_pips_mkt,
            "bars_to_max_adv": bar_adv_mkt - entry_idx + 1,
            "entry_hour": hours_utc[i],
            "entry_dow": days_of_week[i],
            "entry_atr": atrs[i],
            "entry_atr_ratio": atr_ratios[i],
            "p_m1": p_m1[i],
            "p_m3": p_m3_l[i] if is_buy else p_m3_s[i],
            "p_sm1": p_sm1_l[i] if is_buy else p_sm1_s[i],
            "p_sm3": p_sm3[i],
            "p_h1": p_h1[i],
            "p_h4": p_h4[i],
            "p_d1": p_d1[i],
            "d1_trend": test_df["d1_dir"].iloc[i],
            "h4_trend": test_df["h4_dir"].iloc[i],
            "h1_trend": test_df["h1_dir"].iloc[i],
            "m15_trend": test_df["m15_dir"].iloc[i],
            "state_4way": states[i],
            "split_label": split_label,
            "is_oos": (split_label == "OOS")
        })

        # Limit tranche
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
            peak_fav_lmt = 0.0; peak_adv_lmt = 0.0; bar_adv_lmt = fill_idx

            for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
                h_k = highs[k]; l_k = lows[k]
                fav = (h_k - lmt_p) * 10000.0 if is_buy else (lmt_p - l_k) * 10000.0
                adv = (lmt_p - l_k) * 10000.0 if is_buy else (h_k - lmt_p) * 10000.0
                if fav > peak_fav_lmt: peak_fav_lmt = fav
                if adv > peak_adv_lmt:
                    peak_adv_lmt = adv
                    bar_adv_lmt = k

                if is_buy:
                    if l_k <= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif h_k >= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break
                else:
                    if h_k >= sl_p_lmt: exit_p2 = sl_p_lmt; exit_r2 = "SL"; exit_idx2 = k; break
                    elif l_k <= tp_p_lmt: exit_p2 = tp_p_lmt; exit_r2 = "TP"; exit_idx2 = k; break

            if exit_p2 is None:
                exit_idx2 = min(fill_idx + max_hold_sn - 1, N - 1)
                exit_p2 = closes[exit_idx2]; exit_r2 = "EXPIRY"

            pnl_p2 = (exit_p2 - lmt_p) * 10000.0 if is_buy else (lmt_p - exit_p2) * 10000.0
            pnl_r2 = pnl_p2 / sl_pips_lmt
            pnl_d2 = pnl_r2 * (CAPITAL_BASE * 0.005)

            fill_dt = pd.to_datetime(times[fill_idx], utc=True)
            if fill_dt < SPLIT_CUTOFF:
                split_label_lmt = "IN_SAMPLE"
            elif fill_dt >= OOS_START:
                split_label_lmt = "OOS"
            else:
                split_label_lmt = "EMBARGO"

            trades.append({
                "pair": "GBPUSD",
                "strategy": "M15_SNIPER_PULLBACK",
                "tranche": "LMT_TRANCHE",
                "entry_time": fill_dt,
                "exit_time": pd.to_datetime(times[exit_idx2], utc=True),
                "direction": sig,
                "entry_price": lmt_p,
                "exit_price": exit_p2,
                "sl_pips": sl_pips_lmt,
                "tp_pips": tp_pips_lmt,
                "pnl_pips": pnl_p2,
                "pnl_dollar": pnl_d2,
                "pnl_r": pnl_r2,
                "exit_reason": f"LMT_{exit_r2}",
                "bars_held": exit_idx2 - fill_idx + 1,
                "mfe_pips": peak_fav_lmt,
                "mfe_r": peak_fav_lmt / sl_pips_lmt,
                "mae_pips": peak_adv_lmt,
                "mae_r": peak_adv_lmt / sl_pips_lmt,
                "bars_to_max_adv": bar_adv_lmt - fill_idx + 1,
                "entry_hour": hours_utc[i],
                "entry_dow": days_of_week[i],
                "entry_atr": atrs[i],
                "entry_atr_ratio": atr_ratios[i],
                "p_m1": p_m1[i],
                "p_m3": p_m3_l[i] if is_buy else p_m3_s[i],
                "p_sm1": p_sm1_l[i] if is_buy else p_sm1_s[i],
                "p_sm3": p_sm3[i],
                "p_h1": p_h1[i],
                "p_h4": p_h4[i],
                "p_d1": p_d1[i],
                "d1_trend": test_df["d1_dir"].iloc[i],
                "h4_trend": test_df["h4_dir"].iloc[i],
                "h1_trend": test_df["h1_dir"].iloc[i],
                "m15_trend": test_df["m15_dir"].iloc[i],
                "state_4way": states[i],
                "split_label": split_label_lmt,
                "is_oos": (split_label_lmt == "OOS")
            })
            last_exit_sn = max(exit_idx1, exit_idx2) + 1
        else:
            last_exit_sn = exit_idx1 + 1

    # Convert to DataFrame and sort by exit time
    trades_df = pd.DataFrame(trades)
    trades_df.sort_values("exit_time", inplace=True)
    trades_df.reset_index(drop=True, inplace=True)

    csv_path = PROJECT_ROOT / "research" / "gbpusd_1year_forensic_trades.csv"
    trades_df.to_csv(csv_path, index=False)
    print(f"\n✅ Simulation Complete! Total trades logged: {len(trades_df):,}")
    print(f"   Saved trade forensics to: {csv_path}")

    return trades_df

if __name__ == "__main__":
    run_simulation()
