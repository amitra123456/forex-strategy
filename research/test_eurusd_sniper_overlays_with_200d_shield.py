"""
RESEARCH BENCHMARK: OVERLAYING M1/M3 AND SM1/SM3 ON TOP OF THE DAILY 200 EMA SHIELD
====================================================================================
Tests the new EUR/USD 5-Tier Hybrid Sniper System (1.5x SL / 4.5x TP / 32-bar hold)
with the Daily 200 EMA Wall Shield, evaluating:
1. M1 Directional Sniper Thresholds: >= 0.50, >= 0.52, >= 0.55, >= 0.58
2. M3 Orthogonal Gate: P(M3) >= 0.40, >= 0.45, >= 0.50
3. M1 + M3 Confluence: P(M1) >= 0.52 + P(M3) >= 0.40
4. SM1 / SM3 Institutional Overlays (evaluated across 2019-2026 macro overlap & 2022-2026 blind OOS)
5. Generates full comparative metrics (Win Rate, Profit Factor, Net R, Max DD, OOS performance)
"""

import sys
import os
import time
import pickle
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from features.pairs.eurusd_features import calculate_eurusd_gate_regimes
from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features, add_fix_countdowns
from features.gbpusd.swing_features import calculate_vwap

print("=" * 95)
print("1. LOADING 12-YEAR EUR/USD M15 DATA & 5-TIER BUNDLE...")
print("=" * 95)

data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_MTF_5TIER_12Y_models.joblib"
macro_path = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"
sm_cfg_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "eurusd_sm1_sm3_config.pkl"
sm1_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "sm1_eurusd_17atr.pkl"
sm3_path = PROJECT_ROOT / "15m_system" / "models" / "live" / "sm3_eurusd_gate.pkl"

df = pd.read_parquet(data_path)
df["time"] = pd.to_datetime(df["time"], utc=True)
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)

bundle = joblib.load(bundle_path)

# Predict 5-Tier States
print("Computing 5-Tier MTF Classifiers across 315,084 bars...")
df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

df["d1_state"] = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
df["h4_state"] = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
df["h1_state"] = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
df["m15_state"] = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")
df["state"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"] + "_" + df["m15_state"]
df["prev_state"] = df["state"].shift(1)

# Raw columns for M1 & M3
raw_m15 = df[["time", "open", "high", "low", "close", "volume"]].copy()

print("Computing M1 Intraday Probabilities...")
t0 = time.time()
df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")
print(f"M1 computed in {time.time() - t0:.2f}s.")

print("Computing M3 Orthogonal Gate Probabilities (Long & Short)...")
t0 = time.time()
df["p_m3_l"] = compute_model3_probabilities(raw_m15, "EURUSD", direction=1, timeframe="M15")
df["p_m3_s"] = compute_model3_probabilities(raw_m15, "EURUSD", direction=-1, timeframe="M15")
print(f"M3 computed in {time.time() - t0:.2f}s.")

# Check SM1 & SM3 availability
has_sm = False
if macro_path.exists() and sm1_path.exists() and sm3_path.exists():
    try:
        print("Computing SM1 & SM3 Features...")
        t0 = time.time()
        sm1_model = pickle.load(open(sm1_path, "rb"))
        sm3_model = pickle.load(open(sm3_path, "rb"))
        sm_config = pickle.load(open(sm_cfg_path, "rb"))
        sm1_feats = sm_config["sm1_features"]
        sm3_feats = sm_config["sm3_features"]

        # Compute SM features
        df_sm = df.copy()
        df_sm.rename(columns={"time": "Time", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
        df_sm.set_index("Time", inplace=True)

        df_daily = pd.read_csv(macro_path, index_col='Date', parse_dates=True)
        df_daily.index = pd.to_datetime(df_daily.index, utc=True).astype(df_sm.index.dtype)
        df_daily = calculate_eurusd_gate_regimes(df_daily)
        df_daily_lagged = df_daily.shift(1)
        df_daily_lagged.index = df_daily_lagged.index.astype(df_sm.index.dtype)

        macro_cols = ['us_de_2y_spread_z252', 'us_de_2y_spread_chg20', 'policy_path_gap', 'surprise_gap']
        df_merged = pd.merge_asof(df_sm, df_daily_lagged[macro_cols], left_index=True, right_index=True, direction='backward')
        df_merged[macro_cols] = df_merged[macro_cols].ffill().fillna(0)

        df_merged['atr_15'] = calculate_atr(df_merged, period=14)
        df_merged['atr_ratio'] = df_merged['atr_15'] / (df_merged['atr_15'].rolling(96).mean() + 1e-9)
        df_merged['atr_4h'] = df_merged['High'].rolling(16).max() - df_merged['Low'].rolling(16).min()
        df_merged['volatility_ratio'] = df_merged['atr_15'] / (df_merged['atr_4h'] + 1e-9)

        rolling_mean = df_merged['Close'].rolling(20).mean()
        rolling_std = df_merged['Close'].rolling(20).std()
        upper_bb = rolling_mean + (2 * rolling_std)
        lower_bb = rolling_mean - (2 * rolling_std)
        df_merged['bb_width'] = (upper_bb - lower_bb) / (rolling_mean + 1e-9)
        df_merged['bb_width_z'] = (df_merged['bb_width'] - df_merged['bb_width'].rolling(100).mean()) / (df_merged['bb_width'].rolling(100).std() + 1e-9)
        df_merged['is_compressed'] = np.where(df_merged['bb_width_z'] < -1.2, 1, 0)

        df_merged['ema_200'] = df_merged['Close'].ewm(span=200, adjust=False).mean()
        df_merged['dist_ema_200'] = (df_merged['Close'] - df_merged['ema_200']) / (df_merged['atr_15'] + 1e-9)

        df_merged['asian_high'] = df_merged['High'].rolling(32).max()
        df_merged['asian_low'] = df_merged['Low'].rolling(32).min()
        asian_range = df_merged['asian_high'] - df_merged['asian_low']
        df_merged['asian_range_z'] = (asian_range - asian_range.rolling(96 * 30, min_periods=10).mean()) / (asian_range.rolling(96 * 30, min_periods=10).std() + 1e-9)

        df_merged = add_time_and_session_features(df_merged)
        df_merged = add_fix_countdowns(df_merged)

        bar_range = (df_merged['High'] - df_merged['Low']).replace(0, 1e-9)
        body = abs(df_merged['Close'] - df_merged['Open'])
        upper_wick = df_merged['High'] - df_merged[['Open', 'Close']].max(axis=1)
        lower_wick = df_merged[['Open', 'Close']].min(axis=1) - df_merged['Low']

        df_merged['lower_wick_ratio'] = lower_wick / bar_range
        df_merged['upper_wick_ratio'] = upper_wick / bar_range
        df_merged['body_ratio'] = body / bar_range
        df_merged['close_loc'] = (df_merged['Close'] - df_merged['Low']) / bar_range

        df_merged['swing_high_20'] = df_merged['High'].rolling(20).max().shift(1)
        df_merged['swing_low_20'] = df_merged['Low'].rolling(20).min().shift(1)
        df_merged['sweep_high_reject'] = np.where((df_merged['High'] > df_merged['swing_high_20']) & (df_merged['Close'] < df_merged['swing_high_20']), 1, 0)
        df_merged['sweep_low_reject'] = np.where((df_merged['Low'] < df_merged['swing_low_20']) & (df_merged['Close'] > df_merged['swing_low_20']), 1, 0)

        df_merged['dist_daily_vwap'] = calculate_vwap(df_merged)

        delta = df_merged['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df_merged['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

        df_merged['mtf_momentum_1h'] = (df_merged['Close'] - df_merged['Close'].shift(4)) / (df_merged['atr_15'] + 1e-9)
        df_merged['mtf_momentum_4h'] = (df_merged['Close'] - df_merged['Close'].shift(16)) / (df_merged['atr_15'] + 1e-9)

        direction = np.sign(df_merged['Close'] - df_merged['Open'])
        vol_press = direction * df_merged['Volume']
        df_merged['cvd'] = vol_press.cumsum()
        df_merged['cvd_ratio'] = df_merged['cvd'] / (df_merged['Volume'].rolling(96).sum() + 1e-9)

        df_merged['dist_asian_hi'] = (df_merged['Close'] - df_merged['asian_high']) / (df_merged['atr_15'] + 1e-9)
        df_merged['dist_asian_lo'] = (df_merged['Close'] - df_merged['asian_low']) / (df_merged['atr_15'] + 1e-9)

        # Predict SM1 probabilities (class 1: long, class 2: short)
        X_sm1 = df_merged[sm1_feats].fillna(0).values
        p_sm1_preds = sm1_model.predict(X_sm1)
        df["p_sm1_l"] = p_sm1_preds[:, 1]
        df["p_sm1_s"] = p_sm1_preds[:, 2]

        # Predict SM3 probabilities
        X_sm3 = df_merged[sm3_feats].fillna(0).values
        df["p_sm3"] = sm3_model.predict(X_sm3)
        has_sm = True
        print(f"SM1 & SM3 computed in {time.time() - t0:.2f}s.")
    except Exception as e:
        print(f"Could not compute SM features: {e}")

N = len(df)
times = df["time"].values
opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = (df["atr_15"].values * 10000.0)
hours = df["time"].dt.hour.values
minutes = df["time"].dt.minute.values
dows = df["time"].dt.dayofweek.values
states = df["state"].values
prev_states = df["prev_state"].values
p_m1_arr = df["p_m1"].values
p_m3_l_arr = df["p_m3_l"].values
p_m3_s_arr = df["p_m3_s"].values
d1_200_dists = df["dist_d1_ema200_atr"].values

if has_sm:
    p_sm1_l_arr = df["p_sm1_l"].values
    p_sm1_s_arr = df["p_sm1_s"].values
    p_sm3_arr = df["p_sm3"].values

def run_overlay_simulation(
    m1_thr=0.50,
    m3_thr=0.0,
    sm1_thr=0.0,
    sm3_thr=0.0,
    d1_wall_shield=True,
    wall_threshold=1.0,
    sl_mult=1.5,
    tp_mult=4.5,
    max_hold=32,
    session_start=9.0,
    session_end=16.5,
    filter_start_date=None
):
    trades = []
    last_exit = -1

    for i in range(100, N - 1):
        if i <= last_exit: continue

        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        if filter_start_date is not None and entry_dt < pd.Timestamp(filter_start_date, tz="UTC"):
            continue

        hr = hours[i]; mn = minutes[i]; dow = dows[i]
        time_decimal = hr + mn / 60.0

        # Session Window (09:00 - 16:30 UTC)
        if not (session_start <= time_decimal <= session_end):
            continue

        # Weekend guards
        if dow == 0 and hr < 7: continue
        if dow == 4 and hr >= 15: continue

        p_st = prev_states[i]; c_st = states[i]
        sig = None; s_name = None

        # Symmetric Elite 4 State Transitions
        if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL": sig = "BUY"; s_name = "BULL_BULL_BULL"
        elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR": sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
        elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL": sig = "BUY"; s_name = "BULL_BULL_BEAR"
        elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR": sig = "SELL"; s_name = "BEAR_BEAR_BULL"

        if sig is None: continue

        # 1. M1 Directional / Sniper Overlay
        m1_val = p_m1_arr[i]
        if sig == "BUY" and m1_val < m1_thr: continue
        if sig == "SELL" and m1_val > (1.0 - m1_thr): continue

        # 2. M3 Macro / Orthogonal Gate Overlay
        if m3_thr > 0.0:
            if sig == "BUY" and p_m3_l_arr[i] < m3_thr: continue
            if sig == "SELL" and p_m3_s_arr[i] < m3_thr: continue

        # 3. SM1 Overlay
        if sm1_thr > 0.0 and has_sm:
            if sig == "BUY" and p_sm1_l_arr[i] < sm1_thr: continue
            if sig == "SELL" and p_sm1_s_arr[i] < sm1_thr: continue

        # 4. SM3 Macro Gate Overlay
        if sm3_thr > 0.0 and has_sm:
            if p_sm3_arr[i] < sm3_thr: continue

        # 5. Daily 200 EMA Wall Shield
        d200 = d1_200_dists[i]
        if d1_wall_shield:
            if sig == "BUY" and (-wall_threshold <= d200 <= 0.0): continue
            if sig == "SELL" and (0.0 <= d200 <= wall_threshold): continue

        # Execute Trade
        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 3.0 else 10.0
        sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
        tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)

        exit_p = None; exit_idx = None
        for k in range(i + 1, min(i + 1 + max_hold, N)):
            if dows[k] == 4 and hours[k] >= 19:
                exit_p = closes[k]; exit_idx = k; break
            if sig == "BUY":
                if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
            else:
                if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(i + max_hold, N - 1); exit_p = closes[exit_idx]

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        risk_pips = sl_mult * atr_p
        pnl_r = pnl_pips / risk_pips
        pnl_dollar = pnl_r * 100.0
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

        trades.append({
            "entry_time": entry_dt,
            "year": entry_dt.year,
            "is_oos": is_oos,
            "setup": s_name,
            "side": sig,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "pnl_pips": pnl_pips,
            "is_win": 1 if pnl_r > 0 else 0
        })
        last_exit = exit_idx + 1

    return pd.DataFrame(trades)

def get_metrics(tdf):
    if len(tdf) == 0:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_dollar": 0.0, "max_dd": 0.0, "oos_r": 0.0, "oos_pf": 0.0, "oos_wr": 0.0}
    n = len(tdf)
    wins = tdf[tdf["pnl_r"] > 0]
    losses = tdf[tdf["pnl_r"] <= 0]
    wr = len(wins) / n * 100.0
    gw = wins["pnl_r"].sum()
    gl = abs(losses["pnl_r"].sum())
    pf = (gw / gl) if gl > 0 else 99.0
    net_r = tdf["pnl_r"].sum()
    net_dollar = tdf["pnl_dollar"].sum()

    # Drawdown
    equity = 10000.0 + tdf["pnl_dollar"].cumsum()
    peak = equity.cummax()
    dd_pct = ((equity - peak) / peak * 100.0).min()

    # OOS
    oos = tdf[tdf["is_oos"]]
    if len(oos) > 0:
        oos_w = oos[oos["pnl_r"] > 0]
        oos_l = oos[oos["pnl_r"] <= 0]
        oos_wr = len(oos_w) / len(oos) * 100.0
        oos_gw = oos_w["pnl_r"].sum()
        oos_gl = abs(oos_l["pnl_r"].sum())
        oos_pf = (oos_gw / oos_gl) if oos_gl > 0 else 99.0
        oos_r = oos["pnl_r"].sum()
    else:
        oos_wr = 0.0; oos_pf = 0.0; oos_r = 0.0

    return {
        "trades": n,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_dollar": net_dollar,
        "max_dd": dd_pct,
        "oos_trades": len(oos),
        "oos_wr": oos_wr,
        "oos_pf": oos_pf,
        "oos_r": oos_r
    }

print("\n" + "=" * 95)
print("2. RUNNING OVERLAY EXPERIMENTS ACROSS 12 YEARS (2014-2026)")
print("=" * 95)

experiments_12y = [
    ("Baseline (M1 >= 0.50 + D1 200 Shield)", {"m1_thr": 0.50, "m3_thr": 0.0}),
    ("M1-Sniper Elite (M1 >= 0.52)",           {"m1_thr": 0.52, "m3_thr": 0.0}),
    ("M1-Sniper High (M1 >= 0.55)",            {"m1_thr": 0.55, "m3_thr": 0.0}),
    ("M1-Sniper Ultra (M1 >= 0.58)",           {"m1_thr": 0.58, "m3_thr": 0.0}),
    ("M3 Macro Gate >= 0.40",                  {"m1_thr": 0.50, "m3_thr": 0.40}),
    ("M3 Macro Gate >= 0.45",                  {"m1_thr": 0.50, "m3_thr": 0.45}),
    ("M3 Macro Gate >= 0.50",                  {"m1_thr": 0.50, "m3_thr": 0.50}),
    ("Elite Confluence (M1 >= 0.52 + M3 >= 0.40)", {"m1_thr": 0.52, "m3_thr": 0.40}),
    ("High Confluence (M1 >= 0.55 + M3 >= 0.45)",  {"m1_thr": 0.55, "m3_thr": 0.45}),
]

results_12y = []
for name, params in experiments_12y:
    tdf = run_overlay_simulation(
        m1_thr=params["m1_thr"],
        m3_thr=params["m3_thr"],
        d1_wall_shield=True,
        wall_threshold=1.0,
        sl_mult=1.5,
        tp_mult=4.5,
        max_hold=32
    )
    m = get_metrics(tdf)
    m["name"] = name
    results_12y.append(m)

print(f"{'Experiment Name':<42} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'12Y Net R':<10} | {'Max DD':<7} | {'OOS Net R':<9} | {'OOS PF':<6}")
print("-" * 105)
for r in results_12y:
    print(f"{r['name']:<42} | {r['trades']:<6} | {r['wr']:>5.1f}% | {r['pf']:>4.2f} | {r['net_r']:>+8.1f} R | {r['max_dd']:>6.1f}% | {r['oos_r']:>+7.1f} R | {r['oos_pf']:>5.2f}")

print("\n" + "=" * 95)
print("3. RUNNING SM1 & SM3 OVERLAY EXPERIMENTS (2019-2026 MACRO ERA & BLIND OOS)")
print("=" * 95)

if has_sm:
    experiments_sm = [
        ("Base 2019-2026 (M1 >= 0.50 + 200D)",   {"m1_thr": 0.50, "m3_thr": 0.0, "sm1_thr": 0.0, "sm3_thr": 0.0}),
        ("SM1 Overlay (P(SM1) >= 0.20)",         {"m1_thr": 0.50, "m3_thr": 0.0, "sm1_thr": 0.20, "sm3_thr": 0.0}),
        ("SM1 Overlay (P(SM1) >= 0.25)",         {"m1_thr": 0.50, "m3_thr": 0.0, "sm1_thr": 0.25, "sm3_thr": 0.0}),
        ("SM3 Macro Gate (P(SM3) >= 0.50)",      {"m1_thr": 0.50, "m3_thr": 0.0, "sm1_thr": 0.0, "sm3_thr": 0.50}),
        ("Dual Macro (M3 >= 0.40 + SM3 >= 0.50)",{"m1_thr": 0.50, "m3_thr": 0.40, "sm1_thr": 0.0, "sm3_thr": 0.50}),
        ("Full Quad-Confluence (M1.52+M3.40+SM3)",{"m1_thr": 0.52, "m3_thr": 0.40, "sm1_thr": 0.0, "sm3_thr": 0.50}),
    ]

    results_sm = []
    for name, params in experiments_sm:
        tdf = run_overlay_simulation(
            m1_thr=params["m1_thr"],
            m3_thr=params["m3_thr"],
            sm1_thr=params["sm1_thr"],
            sm3_thr=params["sm3_thr"],
            d1_wall_shield=True,
            wall_threshold=1.0,
            sl_mult=1.5,
            tp_mult=4.5,
            max_hold=32,
            filter_start_date="2019-09-03"
        )
        m = get_metrics(tdf)
        m["name"] = name
        results_sm.append(m)

    print(f"{'Experiment Name':<42} | {'Trades':<6} | {'Win %':<6} | {'PF':<5} | {'Net R (19-26)':<13} | {'Max DD':<7} | {'OOS Net R':<9} | {'OOS PF':<6}")
    print("-" * 110)
    for r in results_sm:
        print(f"{r['name']:<42} | {r['trades']:<6} | {r['wr']:>5.1f}% | {r['pf']:>4.2f} | {r['net_r']:>+10.1f} R | {r['max_dd']:>6.1f}% | {r['oos_r']:>+7.1f} R | {r['oos_pf']:>5.2f}")

# Generate Comparison Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

names_12y = [r["name"].replace("M1-Sniper ", "").replace("M3 Macro Gate ", "M3 ") for r in results_12y]
net_r_12y = [r["net_r"] for r in results_12y]
pf_12y = [r["pf"] for r in results_12y]
oos_r_12y = [r["oos_r"] for r in results_12y]

x = np.arange(len(names_12y))
width = 0.35

ax1.bar(x - width/2, net_r_12y, width, label='12Y Net Alpha (R)', color='#1f77b4')
ax1.bar(x + width/2, oos_r_12y, width, label='Blind OOS Net Alpha (R)', color='#2ca02c')
ax1.set_title("12Y Net Alpha & Blind OOS across M1 & M3 Overlays", fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(names_12y, rotation=35, ha='right', fontsize=9)
ax1.set_ylabel("Net Return (R)")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(names_12y, pf_12y, marker='o', color='#d62728', linewidth=2, label='12Y Profit Factor')
ax2.set_title("Profit Factor Progression across Overlays", fontsize=12, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(names_12y, rotation=35, ha='right', fontsize=9)
ax2.set_ylabel("Profit Factor")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
chart_path = PROJECT_ROOT / "research" / "eurusd_overlays_with_200d_study.png"
plt.savefig(chart_path, dpi=300)
print(f"\nPlot saved to {chart_path}")
