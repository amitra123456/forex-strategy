"""
GBP/USD Enhanced Portfolio Simulation & Lever Benchmarking
==========================================================
Simulates the baseline vs enhanced GBP/USD configurations over 1 Year (Oct 2025 - Oct 2026):
1. 2-Tier Enhanced Rolling Alpha Exit (+1.0R decay trigger at p_m1 < 0.52 / > 0.48; +0.8R flip trigger at p_m1 < 0.50 / > 0.50)
2. London Cash Open Filter (08:00 UTC elevated conviction or block)
3. SM1 Swing Alpha Bull/Bear Overlays (D1 Counter-Trend vs Trend-Aligned vs Baseline)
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
RISK_PCT = 0.01

START_EVAL = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
END_EVAL = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")
SPLIT_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

def run_simulation(
    enable_decay_exit=True,
    london_open_filter=True,
    sm1_overlay_mode="D1_COUNTER_TREND"  # "BASELINE", "D1_COUNTER_TREND", "D1_COUNTER_H1", "DISABLED"
):
    base_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
    base_df = pd.read_parquet(base_path)
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
    base_df.sort_values("time", inplace=True)
    base_df.reset_index(drop=True, inplace=True)
    if "volume" not in base_df.columns and "tick_volume" in base_df.columns:
        base_df["volume"] = base_df["tick_volume"]

    df = base_df.copy()

    # Resample HTF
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

    for col in ['dxy_ret_1d', 'us_2y_z252', 'vix_z', 'us_de_2y_spread_z252']:
        if col not in merged.columns: merged[col] = 0.0

    eval_mask = (merged["time"] >= START_EVAL) & (merged["time"] <= END_EVAL)
    test_df = merged[eval_mask].copy().reset_index(drop=True)
    N = len(test_df)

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

    d1_dir = test_df["d1_dir"].values
    is_l_sweep = test_df["is_long_sweep"].values
    is_s_sweep = test_df["is_short_sweep"].values
    low_wicks = test_df["lower_wick_ratio"].values
    up_wicks = test_df["upper_wick_ratio"].values
    vwap_dists = test_df["dist_daily_vwap"].values

    prev_states = test_df["prev_state"].values
    states = test_df["state_4way"].values
    hours_utc = test_df["time"].dt.hour.values

    trades = []

    # =========================================================================
    # Strategy 1: M1_M3_MOMENTUM
    # =========================================================================
    last_exit_m1m3 = -1
    sl_mult_m1 = 1.85; tp_mult_m1 = 2.85; max_hold_m1 = 16

    for i in range(N - 1):
        if i <= last_exit_m1m3: continue
        h_utc = hours_utc[i]
        
        # M1+M3 Trading Window: 08:00 - 15:00 UTC (if London open filter enabled, 08:00 has special rules)
        # If standard: 09:00 - 15:00 UTC
        if not (8 <= h_utc < 15): continue
        if h_utc == 8 and london_open_filter:
            # London Cash Open Filter: Elevate threshold to p_m1 >= 0.60 / <= 0.40
            sig = None
            if p_m1[i] >= 0.60 and p_m3_l[i] >= 0.40 and p_m15[i] >= 0.52:
                sig = "BUY"
            elif p_m1[i] <= 0.40 and p_m3_s[i] >= 0.40 and p_m15[i] <= 0.48:
                sig = "SELL"
        else:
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
            h_k = highs[k]; l_k = lows[k]; c_k = closes[k]
            if sig == "BUY":
                if l_k <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h_k >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (c_k - entry_p) / (sl_pips / 10000.0)
                
                # 2-Tier Enhanced Rolling Alpha Exit
                if enable_decay_exit:
                    if float_r >= 1.0 and p_m1[k] < 0.52:
                        exit_p = c_k; exit_reason = "ALPHA_DECAY_EXIT"; exit_idx = k; break
                    elif float_r >= 0.8 and p_m1[k] < 0.50:
                        exit_p = c_k; exit_reason = "ALPHA_FLIP_EXIT"; exit_idx = k; break
                else:
                    if float_r >= 0.8 and p_m1[k] < 0.50:
                        exit_p = c_k; exit_reason = "ALPHA_EXIT"; exit_idx = k; break
            else:
                if h_k >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l_k <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                float_r = (entry_p - c_k) / (sl_pips / 10000.0)
                
                # 2-Tier Enhanced Rolling Alpha Exit
                if enable_decay_exit:
                    if float_r >= 1.0 and p_m1[k] > 0.48:
                        exit_p = c_k; exit_reason = "ALPHA_DECAY_EXIT"; exit_idx = k; break
                    elif float_r >= 0.8 and p_m1[k] > 0.50:
                        exit_p = c_k; exit_reason = "ALPHA_FLIP_EXIT"; exit_idx = k; break
                else:
                    if float_r >= 0.8 and p_m1[k] > 0.50:
                        exit_p = c_k; exit_reason = "ALPHA_EXIT"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        pnl_r = pnl_pips / sl_pips
        pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

        entry_dt = pd.to_datetime(times[entry_idx], utc=True)
        trades.append({
            "strategy": "M1_M3_MOMENTUM",
            "entry_time": entry_dt,
            "exit_time": pd.to_datetime(times[exit_idx], utc=True),
            "pnl_dollar": pnl_dollar,
            "pnl_r": pnl_r,
            "exit_reason": exit_reason,
            "is_oos": entry_dt >= OOS_START
        })
        last_exit_m1m3 = exit_idx + 1

    # =========================================================================
    # Strategy 2: SM1_SWING_ALPHA
    # =========================================================================
    if sm1_overlay_mode != "DISABLED":
        last_exit_sm = -1
        sl_mult_sm = 1.0; tp_mult_sm = 3.0; max_hold_sm = 80

        for i in range(N - 1):
            if i <= last_exit_sm: continue
            h_utc = hours_utc[i]
            if not (6 <= h_utc <= 18): continue

            # Base sweep conditions
            base_l = (is_l_sweep[i] and p_sm1_l[i] >= 0.43 and p_sm3[i] >= 0.40 and
                      low_wicks[i] >= 0.30 and vwap_dists[i] <= 0.20)
            base_s = (is_s_sweep[i] and p_sm1_s[i] >= 0.43 and p_sm3[i] >= 0.40 and
                      up_wicks[i] >= 0.30 and vwap_dists[i] >= -0.20)

            # Apply overlay mode
            if sm1_overlay_mode == "BASELINE":
                long_sig = base_l and (p_h1[i] >= 0.52)
                short_sig = base_s and (p_h1[i] <= 0.48)
            elif sm1_overlay_mode == "D1_COUNTER_TREND":
                # Exhaustion Fade: Buy sweep when D1 is Bearish, Sell sweep when D1 is Bullish
                long_sig = base_l and (d1_dir[i] == "BEAR")
                short_sig = base_s and (d1_dir[i] == "BULL")
            elif sm1_overlay_mode == "D1_COUNTER_H1":
                # Exhaustion Sweep + H1 Reversal Trigger
                long_sig = base_l and (d1_dir[i] == "BEAR") and (p_h1[i] >= 0.52)
                short_sig = base_s and (d1_dir[i] == "BULL") and (p_h1[i] <= 0.48)
            else:
                long_sig = False; short_sig = False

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
                h_k = highs[k]; l_k = lows[k]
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
            trades.append({
                "strategy": "SM1_SWING_ALPHA",
                "entry_time": entry_dt,
                "exit_time": pd.to_datetime(times[exit_idx], utc=True),
                "pnl_dollar": pnl_dollar,
                "pnl_r": pnl_r,
                "exit_reason": exit_reason,
                "is_oos": entry_dt >= OOS_START
            })
            last_exit_sm = exit_idx + 1

    # =========================================================================
    # Strategy 3: M15_SNIPER_PULLBACK
    # =========================================================================
    last_exit_sn = -1
    sl_pips_mkt = 30.0; tp_pips_mkt = 90.0
    sl_pips_lmt = 25.0; tp_pips_lmt = 95.0
    lmt_offset = 5.0; max_hold_sn = 80

    for i in range(1, N - 1):
        if i <= last_exit_sn: continue
        h_utc = hours_utc[i]
        if not (6 <= h_utc <= 18): continue

        # London Cash Open filter on Sniper (08:00 UTC): Elevate threshold to p_m1 >= 0.60
        if h_utc == 8 and london_open_filter:
            # Skip hour 8 whip
            continue

        # 5 Active MTF State Transitions on M15 Turn (Configurable 5-Tier Engine)
        t_bull_bear_bear = (prev_states[i] == "BULL_BEAR_BEAR_BEAR" and states[i] == "BULL_BEAR_BEAR_BULL") # Long Deep Daily Dip (Rank #1)
        t_bull_bull_bear = (prev_states[i] == "BULL_BULL_BEAR_BEAR" and states[i] == "BULL_BULL_BEAR_BULL") # Long Shallow H1 Dip (Rank #2)
        t_bull_bear_bull = (prev_states[i] == "BULL_BEAR_BULL_BEAR" and states[i] == "BULL_BEAR_BULL_BULL") # Long H4 Resumption
        t_bear_bear_bear = (prev_states[i] == "BEAR_BEAR_BEAR_BULL" and states[i] == "BEAR_BEAR_BEAR_BEAR") # Short Full Trend
        t_bear_bull_bull = (prev_states[i] == "BEAR_BULL_BULL_BULL" and states[i] == "BEAR_BULL_BULL_BEAR") # Short Exhaustion Fade

        sig = None
        sig_name = None
        if t_bull_bear_bear:
            if p_m1[i] >= 0.50 and p_m3_l[i] >= 0.40 and p_sm3[i] >= 0.40:
                sig = "BUY"; sig_name = "BULL_BEAR_BEAR_TURN"
        elif t_bull_bull_bear:
            if p_m1[i] >= 0.50 and p_m3_l[i] >= 0.40 and p_sm3[i] >= 0.40:
                sig = "BUY"; sig_name = "BULL_BULL_BEAR_TURN"
        elif t_bull_bear_bull:
            if p_m1[i] >= 0.50 and p_m3_l[i] >= 0.40 and p_sm3[i] >= 0.40:
                sig = "BUY"; sig_name = "BULL_BEAR_BULL_TURN"
        elif t_bear_bear_bear:
            if p_m1[i] <= 0.50 and p_m3_s[i] >= 0.40 and p_sm3[i] >= 0.40:
                sig = "SELL"; sig_name = "BEAR_BEAR_BEAR_TURN"
        elif t_bear_bull_bull:
            if p_m1[i] <= 0.50 and p_m3_s[i] >= 0.40 and p_sm3[i] >= 0.40:
                sig = "SELL"; sig_name = "BEAR_BULL_BULL_TURN"

        if sig is None: continue

        entry_idx = i + 1
        p0 = opens[entry_idx]
        is_buy = (sig == "BUY")

        atr_p = atrs[i] if atrs[i] > 0 else 12.0
        sl_pips_mkt = max(6.0, 2.5 * atr_p)
        tp_pips_mkt = max(18.0, 7.5 * atr_p)
        sl_pips_lmt = max(5.0, 2.25 * atr_p)
        tp_pips_lmt = max(18.0, 7.875 * atr_p)
        lmt_offset = max(2.5, 0.5 * atr_p)

        sl_p_mkt = p0 - (sl_pips_mkt / 10000.0) if is_buy else p0 + (sl_pips_mkt / 10000.0)
        tp_p_mkt = p0 + (tp_pips_mkt / 10000.0) if is_buy else p0 - (tp_pips_mkt / 10000.0)

        exit_p1 = None; exit_r1 = None; exit_idx1 = None
        for k in range(entry_idx, min(entry_idx + max_hold_sn, N)):
            h_k = highs[k]; l_k = lows[k]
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
        trades.append({
            "strategy": "M15_SNIPER_PULLBACK",
            "entry_time": entry_dt,
            "exit_time": pd.to_datetime(times[exit_idx1], utc=True),
            "pnl_dollar": pnl_d1,
            "pnl_r": pnl_r1,
            "exit_reason": f"MKT_{exit_r1}",
            "is_oos": entry_dt >= OOS_START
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
            for k in range(fill_idx, min(fill_idx + max_hold_sn, N)):
                h_k = highs[k]; l_k = lows[k]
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
            trades.append({
                "strategy": "M15_SNIPER_PULLBACK",
                "entry_time": fill_dt,
                "exit_time": pd.to_datetime(times[exit_idx2], utc=True),
                "pnl_dollar": pnl_d2,
                "pnl_r": pnl_r2,
                "exit_reason": f"LMT_{exit_r2}",
                "is_oos": fill_dt >= OOS_START
            })
            last_exit_sn = max(exit_idx1, exit_idx2) + 1
        else:
            last_exit_sn = exit_idx1 + 1

    trades_df = pd.DataFrame(trades)
    trades_df.sort_values("exit_time", inplace=True)
    trades_df.reset_index(drop=True, inplace=True)
    return trades_df

def summarize(name, df):
    total = len(df)
    w = df[df["pnl_dollar"] > 0]
    l = df[df["pnl_dollar"] <= 0]
    wr = len(w) / total * 100.0 if total > 0 else 0
    gp = w["pnl_dollar"].sum(); gl = abs(l["pnl_dollar"].sum())
    pf = gp / gl if gl > 0 else 99.0
    net = df["pnl_dollar"].sum()
    nr = df["pnl_r"].sum()
    
    # OOS
    df_oos = df[df["is_oos"]]
    total_oos = len(df_oos)
    w_oos = df_oos[df_oos["pnl_dollar"] > 0]
    l_oos = df_oos[df_oos["pnl_dollar"] <= 0]
    wr_oos = len(w_oos) / total_oos * 100.0 if total_oos > 0 else 0
    gp_oos = w_oos["pnl_dollar"].sum(); gl_oos = abs(l_oos["pnl_dollar"].sum())
    pf_oos = gp_oos / gl_oos if gl_oos > 0 else 99.0
    net_oos = df_oos["pnl_dollar"].sum()
    nr_oos = df_oos["pnl_r"].sum()

    # Drawdown
    df["cum"] = df["pnl_dollar"].cumsum()
    eq = 10000.0 + df["cum"]
    peak = eq.cummax()
    dd_pct = ((eq - peak) / peak).min() * 100.0

    print(f"\n{name}:")
    print(f"   [1-Year Total] Trades: {total:>3} | WR: {wr:>5.1f}% | PF: {pf:>5.2f} | Net: +${net:>9,.2f} (+{nr:>6.1f}R) | Max DD: {dd_pct:>5.2f}%")
    print(f"   [2026 OOS]     Trades: {total_oos:>3} | WR: {wr_oos:>5.1f}% | PF: {pf_oos:>5.2f} | Net: +${net_oos:>9,.2f} (+{nr_oos:>6.1f}R)")

if __name__ == "__main__":
    print("=" * 85)
    print("🚀 RUNNING PORTFOLIO BENCHMARKS: BASELINE VS ENHANCEMENTS")
    print("=" * 85)

    print("\n1. Simulating Baseline...")
    df_base = run_simulation(enable_decay_exit=False, london_open_filter=False, sm1_overlay_mode="BASELINE")
    summarize("BASELINE (Original Rules)", df_base)

    print("\n2. Simulating Lever 1: 2-Tier Enhanced Rolling Alpha Exit...")
    df_l1 = run_simulation(enable_decay_exit=True, london_open_filter=False, sm1_overlay_mode="BASELINE")
    summarize("LEVER 1: 2-Tier Enhanced Alpha Exit (+1.0R Decay / +0.8R Flip)", df_l1)

    print("\n3. Simulating Lever 1 + Lever 2: + London Cash Open Filter (08:00 UTC)...")
    df_l12 = run_simulation(enable_decay_exit=True, london_open_filter=True, sm1_overlay_mode="BASELINE")
    summarize("LEVER 1 + 2: 2-Tier Alpha Exit + London Open 08:00 Filter", df_l12)

    print("\n4. Simulating Lever 1 + 2 + SM1 Bull/Bear D1 Counter-Trend Exhaustion Fade...")
    df_full = run_simulation(enable_decay_exit=True, london_open_filter=True, sm1_overlay_mode="D1_COUNTER_TREND")
    summarize("FULL ENHANCED: Alpha Decay + London Filter + SM1 D1 Exhaustion Fade", df_full)

    # Save enhanced trade log
    csv_out = PROJECT_ROOT / "research" / "gbpusd_enhanced_1year_trades.csv"
    df_full.to_csv(csv_out, index=False)
    print(f"\n✅ Saved full enhanced trade log to: {csv_out}")
