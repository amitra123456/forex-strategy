"""
GBP/USD MTF Bull-Bear-Bull-M15 State Transition Matrix Analysis
===============================================================
Evaluates trade performance across all 8 combinations of D1 - H4 - H1
specifically when the M15 timeframe TURNS in favor of the trade:
  - For Long (BUY):  M15 turns from BEAR to BULL (prev_m15 == 'BEAR' and curr_m15 == 'BULL')
  - For Short (SELL): M15 turns from BULL to BEAR (prev_m15 == 'BULL' and curr_m15 == 'BEAR')

We analyze:
1. PART A: Swing Alpha (Liquidity Sweeps + Rejection + M15 Turn)
2. PART B: Pure MTF Transition Matrix (All M15 Favorable Turns across the 8 D1-H4-H1 states)
3. Breakdown of In-Sample vs 100% Pure Blind OOS (2026)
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

def run_matrix_analysis():
    print("=" * 95)
    print("🔍 GBP/USD MULTI-TIMEFRAME STATE MATRIX: D1 - H4 - H1 - M15 TURN IN FAVOR")
    print(f"   Evaluation Window: {START_EVAL} to {END_EVAL}")
    print(f"   In-Sample:         {START_EVAL} to {SPLIT_CUTOFF}")
    print(f"   100% Pure OOS:     {OOS_START} to {END_EVAL}")
    print("=" * 95)

    base_path = PROJECT_ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet"
    base_df = pd.read_parquet(base_path)
    base_df["time"] = pd.to_datetime(base_df["time"], utc=True)
    base_df.sort_values("time", inplace=True)
    base_df.reset_index(drop=True, inplace=True)
    if "volume" not in base_df.columns and "tick_volume" in base_df.columns:
        base_df["volume"] = base_df["tick_volume"]

    df = base_df.copy()

    # Resample HTF Indicators
    print("   Resampling HTF indicators (H1, H4, D1)...")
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

    # Load Models
    sm1_long = joblib.load(MODELS_DIR / "GBPUSD_SM1_LONG.pkl")
    sm1_short = joblib.load(MODELS_DIR / "GBPUSD_SM1_SHORT.pkl")
    sm1_cfg = joblib.load(MODELS_DIR / "GBPUSD_SM1_config.pkl")
    sm1_features = sm1_cfg.get("features", [])
    sm3_model = joblib.load(PROJECT_ROOT / "15m_system" / "models" / "live" / "m3_gbpusd.pkl")
    sm3_features = ['us_de_2y_spread_z252', 'dxy_ret_1d', 'vix_z']
    mtf_bundle = joblib.load(MODELS_DIR / "GBPUSD_MTF_models.joblib")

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

    raw_m15 = test_df[["time", "open", "high", "low", "close", "volume"]].copy()
    test_df["p_m1"] = compute_ml_probabilities(raw_m15, "GBPUSD", "M15")
    test_df["p_m3_long"] = compute_model3_probabilities(raw_m15, "GBPUSD", direction=1, timeframe="M15")
    test_df["p_m3_short"] = compute_model3_probabilities(raw_m15, "GBPUSD", direction=-1, timeframe="M15")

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

    test_df["htf_state"] = test_df["d1_dir"] + "_" + test_df["h4_dir"] + "_" + test_df["h1_dir"]
    test_df["prev_m15"] = test_df["m15_dir"].shift(1)

    # Arrays
    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = (test_df["atr_15"].values * 10000.0)

    htf_states = test_df["htf_state"].values
    m15_dirs = test_df["m15_dir"].values
    prev_m15s = test_df["prev_m15"].values

    is_l_sweep = test_df["is_long_sweep"].values
    is_s_sweep = test_df["is_short_sweep"].values
    low_wicks = test_df["lower_wick_ratio"].values
    up_wicks = test_df["upper_wick_ratio"].values
    vwap_dists = test_df["dist_daily_vwap"].values

    p_sm1_l = test_df["p_sm1_l"].values
    p_sm1_s = test_df["p_sm1_s"].values
    p_sm3 = test_df["p_sm3"].values
    p_m1 = test_df["p_m1"].values
    p_m3_l = test_df["p_m3_long"].values
    p_m3_s = test_df["p_m3_short"].values

    hours_utc = test_df["time"].dt.hour.values

    # =========================================================================
    # PART A: SWING ALPHA WITH M15 TURN IN FAVOR
    # =========================================================================
    print("\n" + "=" * 95)
    print("📊 PART A: SWING ALPHA (LIQUIDITY SWEEPS WHERE M15 TURNS IN FAVOR)")
    print("   Long: Sweep + Wick >= 30% + p_sm1>=0.43 + p_sm3>=0.40 + M15 turns BEAR -> BULL")
    print("   Short: Sweep + Wick >= 30% + p_sm1>=0.43 + p_sm3>=0.40 + M15 turns BULL -> BEAR")
    print("   Targets: 1.0x ATR + 2p SL / 3.0x ATR TP (Max Hold 80 bars)")
    print("=" * 95)

    all_htf_states = [
        "BULL_BULL_BULL",
        "BULL_BULL_BEAR",
        "BULL_BEAR_BULL",
        "BULL_BEAR_BEAR",
        "BEAR_BULL_BULL",
        "BEAR_BULL_BEAR",
        "BEAR_BEAR_BULL",
        "BEAR_BEAR_BEAR"
    ]

    sl_mult_sm = 1.0; tp_mult_sm = 3.0; max_hold_sm = 80

    part_a_trades = []

    for state in all_htf_states:
        last_exit = -1
        for i in range(1, N - 1):
            if i <= last_exit: continue
            if not (6 <= hours_utc[i] <= 18): continue
            if htf_states[i] != state: continue

            # Long sweep: M15 was BEAR and now turns BULL
            long_sweep_turn = (
                is_l_sweep[i] and (low_wicks[i] >= 0.30) and (vwap_dists[i] <= 0.20) and
                (p_sm1_l[i] >= 0.43) and (p_sm3[i] >= 0.40) and
                (prev_m15s[i] == "BEAR") and (m15_dirs[i] == "BULL")
            )
            # Short sweep: M15 was BULL and now turns BEAR
            short_sweep_turn = (
                is_s_sweep[i] and (up_wicks[i] >= 0.30) and (vwap_dists[i] >= -0.20) and
                (p_sm1_s[i] >= 0.43) and (p_sm3[i] >= 0.40) and
                (prev_m15s[i] == "BULL") and (m15_dirs[i] == "BEAR")
            )

            sig = "BUY" if long_sweep_turn else ("SELL" if short_sweep_turn else None)
            if sig is None: continue

            entry_idx = i + 1
            entry_p = opens[entry_idx]
            atr_p = atrs[i] if atrs[i] > 0 else 15.0
            sl_pips = (sl_mult_sm * atr_p) + 2.0
            tp_pips = tp_mult_sm * atr_p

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
            part_a_trades.append({
                "htf_state": state,
                "direction": sig,
                "entry_time": entry_dt,
                "exit_time": pd.to_datetime(times[exit_idx], utc=True),
                "pnl_dollar": pnl_dollar,
                "pnl_r": pnl_r,
                "exit_reason": exit_reason,
                "is_oos": entry_dt >= OOS_START
            })
            last_exit = exit_idx + 1

    df_a = pd.DataFrame(part_a_trades)

    print(f"\n{'HTF STATE (D1_H4_H1)':<20} | {'1-YEAR TRADES':<14} | {'WIN RATE':<10} | {'PROFIT FACTOR':<14} | {'NET PNL ($)':<14} | {'2026 OOS TR / WR / PF / NET'}")
    print("-" * 115)
    for state in all_htf_states:
        sub = df_a[df_a["htf_state"] == state] if len(df_a) > 0 else pd.DataFrame()
        if len(sub) == 0:
            print(f"{state:<20} | {'0 tr':<14} | {'-':<10} | {'-':<14} | {'$0.00':<14} | 0 tr | - | - | $0.00")
            continue
        w = sub[sub["pnl_dollar"] > 0]
        l = sub[sub["pnl_dollar"] <= 0]
        wr = len(w) / len(sub) * 100.0
        gp = w["pnl_dollar"].sum(); gl = abs(l["pnl_dollar"].sum())
        pf = gp / gl if gl > 0 else (99.0 if len(w) > 0 else 0.0)
        net = sub["pnl_dollar"].sum()

        sub_oos = sub[sub["is_oos"]]
        w_oos = sub_oos[sub_oos["pnl_dollar"] > 0]
        l_oos = sub_oos[sub_oos["pnl_dollar"] <= 0]
        wr_oos = len(w_oos) / len(sub_oos) * 100.0 if len(sub_oos) > 0 else 0.0
        gp_oos = w_oos["pnl_dollar"].sum(); gl_oos = abs(l_oos["pnl_dollar"].sum())
        pf_oos = gp_oos / gl_oos if gl_oos > 0 else (99.0 if len(w_oos) > 0 else 0.0)
        net_oos = sub_oos["pnl_dollar"].sum()

        highlight = " 🏆 (TOP)" if pf >= 2.0 else ""
        print(f"{state:<20} | {len(sub):>2} trades     | {wr:>5.1f}%    | {pf:>6.2f}       | +${net:>8.2f}     | {len(sub_oos):>2} tr | {wr_oos:>5.1f}% | {pf_oos:>5.2f} | +${net_oos:>7.2f}{highlight}")

    # =========================================================================
    # PART B: ALL MULTI-TIMEFRAME REVERSALS (WHEN M15 TURNS IN FAVOR)
    # =========================================================================
    print("\n" + "=" * 95)
    print("📊 PART B: COMPREHENSIVE MTF STATE MATRIX (ALL M15 TURNS IN FAVOR)")
    print("   Every transition where M15 flips from adverse to favorable across all 8 HTF states:")
    print("   Long: M15 flips BEAR -> BULL with Macro Filter (P(M3)>=0.40, P(SM3)>=0.40)")
    print("   Short: M15 flips BULL -> BEAR with Macro Filter (P(M3)>=0.40, P(SM3)>=0.40)")
    print("   Targets: Institutional Dynamic ATR 2.5x SL / 7.5x TP (1:3 R:R, Max Hold 80 bars)")
    print("=" * 95)

    part_b_trades = []
    sl_mult_mtf = 2.5; tp_mult_mtf = 7.5; max_hold_mtf = 80

    for state in all_htf_states:
        last_exit = -1
        for i in range(1, N - 1):
            if i <= last_exit: continue
            if not (6 <= hours_utc[i] <= 18) or hours_utc[i] == 8: continue
            if htf_states[i] != state: continue

            # Long: M15 flips from BEAR to BULL
            long_turn = (prev_m15s[i] == "BEAR") and (m15_dirs[i] == "BULL") and (p_m1[i] >= 0.50) and (p_m3_l[i] >= 0.40) and (p_sm3[i] >= 0.40)
            # Short: M15 flips from BULL to BEAR
            short_turn = (prev_m15s[i] == "BULL") and (m15_dirs[i] == "BEAR") and (p_m1[i] <= 0.50) and (p_m3_s[i] >= 0.40) and (p_sm3[i] >= 0.40)

            sig = "BUY" if long_turn else ("SELL" if short_turn else None)
            if sig is None: continue

            entry_idx = i + 1
            entry_p = opens[entry_idx]
            atr_p = atrs[i] if atrs[i] > 0 else 15.0
            sl_pips = max(6.0, sl_mult_mtf * atr_p)
            tp_pips = max(18.0, tp_mult_mtf * atr_p)

            sl_p = entry_p - (sl_pips / 10000.0) if sig == "BUY" else entry_p + (sl_pips / 10000.0)
            tp_p = entry_p + (tp_pips / 10000.0) if sig == "BUY" else entry_p - (tp_pips / 10000.0)

            exit_p = None; exit_reason = None; exit_idx = None
            for k in range(entry_idx, min(entry_idx + max_hold_mtf, N)):
                h_k = highs[k]; l_k = lows[k]
                if sig == "BUY":
                    if l_k <= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                    elif h_k >= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
                else:
                    if h_k >= sl_p: exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                    elif l_k <= tp_p: exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

            if exit_p is None:
                exit_idx = min(entry_idx + max_hold_mtf - 1, N - 1)
                exit_p = closes[exit_idx]; exit_reason = "EXPIRY"

            pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
            pnl_r = pnl_pips / sl_pips
            pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

            entry_dt = pd.to_datetime(times[entry_idx], utc=True)
            part_b_trades.append({
                "htf_state": state,
                "direction": sig,
                "entry_time": entry_dt,
                "exit_time": pd.to_datetime(times[exit_idx], utc=True),
                "pnl_dollar": pnl_dollar,
                "pnl_r": pnl_r,
                "exit_reason": exit_reason,
                "is_oos": entry_dt >= OOS_START
            })
            last_exit = exit_idx + 1

    df_b = pd.DataFrame(part_b_trades)

    print(f"\n{'HTF STATE (D1_H4_H1)':<20} | {'1-YEAR TRADES':<14} | {'WIN RATE':<10} | {'PROFIT FACTOR':<14} | {'NET PNL ($)':<14} | {'2026 OOS TR / WR / PF / NET'}")
    print("-" * 115)
    for state in all_htf_states:
        sub = df_b[df_b["htf_state"] == state] if len(df_b) > 0 else pd.DataFrame()
        if len(sub) == 0:
            print(f"{state:<20} | {'0 tr':<14} | {'-':<10} | {'-':<14} | {'$0.00':<14} | 0 tr | - | - | $0.00")
            continue
        w = sub[sub["pnl_dollar"] > 0]
        l = sub[sub["pnl_dollar"] <= 0]
        wr = len(w) / len(sub) * 100.0
        gp = w["pnl_dollar"].sum(); gl = abs(l["pnl_dollar"].sum())
        pf = gp / gl if gl > 0 else (99.0 if len(w) > 0 else 0.0)
        net = sub["pnl_dollar"].sum()

        sub_oos = sub[sub["is_oos"]]
        w_oos = sub_oos[sub_oos["pnl_dollar"] > 0]
        l_oos = sub_oos[sub_oos["pnl_dollar"] <= 0]
        wr_oos = len(w_oos) / len(sub_oos) * 100.0 if len(sub_oos) > 0 else 0.0
        gp_oos = w_oos["pnl_dollar"].sum(); gl_oos = abs(l_oos["pnl_dollar"].sum())
        pf_oos = gp_oos / gl_oos if gl_oos > 0 else (99.0 if len(w_oos) > 0 else 0.0)
        net_oos = sub_oos["pnl_dollar"].sum()

        highlight = " 🏆 (ELITE)" if pf >= 3.0 else (" ⭐ (STRONG)" if pf >= 2.0 else "")
        print(f"{state:<20} | {len(sub):>2} trades     | {wr:>5.1f}%    | {pf:>6.2f}       | +${net:>8.2f}     | {len(sub_oos):>2} tr | {wr_oos:>5.1f}% | {pf_oos:>5.2f} | +${net_oos:>7.2f}{highlight}")

    return df_a, df_b

if __name__ == "__main__":
    run_matrix_analysis()
