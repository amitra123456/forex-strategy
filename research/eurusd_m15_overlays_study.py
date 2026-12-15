"""
EUR/USD M15 Sniper Overlay Research: Integrating M1/M3 & SM1/SM3 Models
========================================================================
Analyzes whether layering Model 1, Model 3, SM1, and SM3 filters on top of
the EUR/USD M15 Sniper Option 4 Split Entry enhances Win Rate, Profit Factor,
Net R, and reduces Drawdown over 4 Years and the 1-Year Holdout.

Models Evaluated:
  - M1: 15m Momentum / Directional Classifier (P >= 0.50 Bullish, <= 0.50 Bearish)
  - M3: Cross-Asset Macro Gate (P >= 0.40 / 0.50)
  - SM1: Institutional Swing Expansion Alpha (3-class: 1=Bull, 2=Bear)
  - SM3: Daily Macro Expansion / Headroom Gate (P >= 0.40 / 0.50)
  - Structural Guards: Rejection Wick Armor, Daily VWAP alignment
========================================================================
"""

import sys
import os
import pickle
import joblib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from features.pairs.eurusd_features import calculate_eurusd_gate_regimes
from features.common.price_volatility import calculate_atr
from features.common.time_session import add_time_and_session_features, add_fix_countdowns
from features.gbpusd.swing_features import calculate_vwap

FEAT_PATH = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
BUNDLE_PATH = PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib"
SM1_PATH = PROJECT_ROOT / "15m_system" / "models" / "live" / "sm1_eurusd_17atr.pkl"
SM3_PATH = PROJECT_ROOT / "15m_system" / "models" / "live" / "sm3_eurusd_gate.pkl"
CONFIG_PATH = PROJECT_ROOT / "15m_system" / "models" / "live" / "eurusd_sm1_sm3_config.pkl"
MACRO_PATH = PROJECT_ROOT / "15m_system" / "data" / "raw" / "macro_daily.csv"

def run_eurusd_overlays_study():
    print("=" * 95)
    print("🔬 EUR/USD M15 SNIPER MODEL OVERLAYS RESEARCH (M1/M3 & SM1/SM3 INTEGRATION)")
    print("=" * 95)

    print("\n[Step 1] Loading feature matrix and MTF models...")
    df = pd.read_parquet(FEAT_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    bundle = joblib.load(BUNDLE_PATH)
    d1_feats = bundle["d1_features"]
    h4_feats = bundle["h4_features"]
    h1_feats = bundle["h1_features"]
    m15_feats = bundle["m15_features"]

    valid_mask = df["d1_ema200"].notna() & df["us_de_10y_spread"].notna()
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    N = len(clean_df)
    print(f"Total dataset: {N:,} bars ({clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]})")

    print("\n[Step 2] Computing Multi-Timeframe Trend Classifiers & Transitions...")
    clean_df["p_d1"] = bundle["clf_d1"].predict_proba(clean_df[d1_feats].values)[:, 1]
    clean_df["p_h4"] = bundle["clf_h4"].predict_proba(clean_df[h4_feats].values)[:, 1]
    clean_df["p_h1"] = bundle["clf_h1"].predict_proba(clean_df[h1_feats].values)[:, 1]
    clean_df["p_m15"] = bundle["clf_m15"].predict_proba(clean_df[m15_feats].values)[:, 1]

    d1_s = np.where(clean_df["p_d1"] >= 0.50, "BULL", "BEAR")
    h4_s = np.where(clean_df["p_h4"] >= 0.50, "BULL", "BEAR")
    h1_s = np.where(clean_df["p_h1"] >= 0.50, "BULL", "BEAR")
    m15_s = np.where(clean_df["p_m15"] >= 0.50, "BULL", "BEAR")

    clean_df["state_4way"] = [f"{d}_{h4}_{h1}_{m}" for d, h4, h1, m in zip(d1_s, h4_s, h1_s, m15_s)]
    clean_df["prev_state"] = clean_df["state_4way"].shift(1)

    print("\n[Step 3] Computing M1 and M3 Model Probabilities...")
    raw_cols = ["time", "open", "high", "low", "close", "volume"]
    p_m1 = compute_ml_probabilities(clean_df[raw_cols], "EURUSD", "M15")
    p_m3_buy = compute_model3_probabilities(clean_df[raw_cols], "EURUSD", direction=1, timeframe="M15")
    p_m3_sell = compute_model3_probabilities(clean_df[raw_cols], "EURUSD", direction=-1, timeframe="M15")
    clean_df["p_m1"] = p_m1
    clean_df["p_m3_buy"] = p_m3_buy
    clean_df["p_m3_sell"] = p_m3_sell

    print("\n[Step 4] Computing SM1 and SM3 Model Probabilities...")
    sm1_model = pickle.load(open(SM1_PATH, "rb"))
    sm3_model = pickle.load(open(SM3_PATH, "rb"))
    sm_config = pickle.load(open(CONFIG_PATH, "rb"))
    sm1_feats = sm_config["sm1_features"]
    sm3_feats = sm_config["sm3_features"]

    # Build SM1 and SM3 features dataframe with matching datetime index
    df_for_sm = clean_df.copy()
    df_for_sm.rename(columns={
        "time": "Time", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"
    }, inplace=True)
    df_for_sm.set_index("Time", inplace=True)

    df_daily = pd.read_csv(MACRO_PATH, index_col='Date', parse_dates=True)
    df_daily.index = pd.to_datetime(df_daily.index, utc=True).astype(df_for_sm.index.dtype)
    df_daily = calculate_eurusd_gate_regimes(df_daily)
    df_daily_lagged = df_daily.shift(1)
    df_daily_lagged.index = df_daily_lagged.index.astype(df_for_sm.index.dtype)

    macro_cols = ['us_de_2y_spread_z252', 'us_de_2y_spread_chg20', 'policy_path_gap', 'surprise_gap']
    df_sm_merged = pd.merge_asof(df_for_sm, df_daily_lagged[macro_cols], left_index=True, right_index=True, direction='backward')
    df_sm_merged[macro_cols] = df_sm_merged[macro_cols].ffill().fillna(0)

    df_sm_merged['atr_15'] = calculate_atr(df_sm_merged, period=14)
    df_sm_merged['atr_ratio'] = df_sm_merged['atr_15'] / (df_sm_merged['atr_15'].rolling(96).mean() + 1e-9)
    df_sm_merged['atr_4h'] = df_sm_merged['High'].rolling(16).max() - df_sm_merged['Low'].rolling(16).min()
    df_sm_merged['volatility_ratio'] = df_sm_merged['atr_15'] / (df_sm_merged['atr_4h'] + 1e-9)

    rolling_mean = df_sm_merged['Close'].rolling(20).mean()
    rolling_std = df_sm_merged['Close'].rolling(20).std()
    upper_bb = rolling_mean + (2 * rolling_std)
    lower_bb = rolling_mean - (2 * rolling_std)
    df_sm_merged['bb_width'] = (upper_bb - lower_bb) / (rolling_mean + 1e-9)
    df_sm_merged['bb_width_z'] = (df_sm_merged['bb_width'] - df_sm_merged['bb_width'].rolling(100).mean()) / (df_sm_merged['bb_width'].rolling(100).std() + 1e-9)
    df_sm_merged['is_compressed'] = np.where(df_sm_merged['bb_width_z'] < -1.2, 1, 0)

    df_sm_merged['ema_200'] = df_sm_merged['Close'].ewm(span=200, adjust=False).mean()
    df_sm_merged['dist_ema_200'] = (df_sm_merged['Close'] - df_sm_merged['ema_200']) / (df_sm_merged['atr_15'] + 1e-9)

    df_sm_merged['asian_high'] = df_sm_merged['High'].rolling(32).max()
    df_sm_merged['asian_low'] = df_sm_merged['Low'].rolling(32).min()
    asian_range = df_sm_merged['asian_high'] - df_sm_merged['asian_low']
    df_sm_merged['asian_range_z'] = (asian_range - asian_range.rolling(96 * 30, min_periods=10).mean()) / (asian_range.rolling(96 * 30, min_periods=10).std() + 1e-9)

    df_sm_merged = add_time_and_session_features(df_sm_merged)
    df_sm_merged = add_fix_countdowns(df_sm_merged)

    bar_range = (df_sm_merged['High'] - df_sm_merged['Low']).replace(0, 1e-9)
    body = abs(df_sm_merged['Close'] - df_sm_merged['Open'])
    upper_wick = df_sm_merged['High'] - df_sm_merged[['Open', 'Close']].max(axis=1)
    lower_wick = df_sm_merged[['Open', 'Close']].min(axis=1) - df_sm_merged['Low']

    df_sm_merged['lower_wick_ratio'] = lower_wick / bar_range
    df_sm_merged['upper_wick_ratio'] = upper_wick / bar_range
    df_sm_merged['body_ratio'] = body / bar_range
    df_sm_merged['close_loc'] = (df_sm_merged['Close'] - df_sm_merged['Low']) / bar_range

    df_sm_merged['swing_high_20'] = df_sm_merged['High'].rolling(20).max().shift(1)
    df_sm_merged['swing_low_20'] = df_sm_merged['Low'].rolling(20).min().shift(1)
    df_sm_merged['sweep_high_reject'] = np.where((df_sm_merged['High'] > df_sm_merged['swing_high_20']) & (df_sm_merged['Close'] < df_sm_merged['swing_high_20']), 1, 0)
    df_sm_merged['sweep_low_reject'] = np.where((df_sm_merged['Low'] < df_sm_merged['swing_low_20']) & (df_sm_merged['Close'] > df_sm_merged['swing_low_20']), 1, 0)

    df_sm_merged['dist_daily_vwap'] = calculate_vwap(df_sm_merged)

    delta = df_sm_merged['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df_sm_merged['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    df_sm_merged['mtf_momentum_1h'] = (df_sm_merged['Close'] - df_sm_merged['Close'].shift(4)) / (df_sm_merged['atr_15'] + 1e-9)
    df_sm_merged['mtf_momentum_4h'] = (df_sm_merged['Close'] - df_sm_merged['Close'].shift(16)) / (df_sm_merged['atr_15'] + 1e-9)

    direction = np.sign(df_sm_merged['Close'] - df_sm_merged['Open'])
    vol_press = direction * df_sm_merged['Volume']
    df_sm_merged['cvd_ratio'] = vol_press.rolling(16).sum() / (df_sm_merged['Volume'].rolling(16).sum() + 1e-9)

    df_sm_merged['dist_asian_hi'] = (df_sm_merged['asian_high'] - df_sm_merged['Close']) / (df_sm_merged['atr_15'] + 1e-9)
    df_sm_merged['dist_asian_lo'] = (df_sm_merged['Close'] - df_sm_merged['asian_low']) / (df_sm_merged['atr_15'] + 1e-9)

    # Clean fillna for inference
    df_sm_merged[sm1_feats] = df_sm_merged[sm1_feats].ffill().bfill().fillna(0)
    df_sm_merged[sm3_feats] = df_sm_merged[sm3_feats].ffill().bfill().fillna(0)

    sm1_preds = sm1_model.predict(df_sm_merged[sm1_feats].values)
    sm3_preds = sm3_model.predict(df_sm_merged[sm3_feats].values)

    clean_df["p_sm1_bull"] = sm1_preds[:, 1]
    clean_df["p_sm1_bear"] = sm1_preds[:, 2]
    clean_df["p_sm3"] = sm3_preds
    clean_df["dist_daily_vwap"] = df_sm_merged["dist_daily_vwap"].values
    clean_df["lower_wick_ratio"] = df_sm_merged["lower_wick_ratio"].values
    clean_df["upper_wick_ratio"] = df_sm_merged["upper_wick_ratio"].values

    print("\n[Step 5] Extracting Pullback Candidates (Combo 1 & Combo 2 Transitions)...")
    opens = clean_df["open"].values
    highs = clean_df["high"].values
    lows = clean_df["low"].values
    closes = clean_df["close"].values
    hours = clean_df["time"].dt.hour.values
    states = clean_df["state_4way"].values
    prev_states = clean_df["prev_state"].values

    triggers = [
        ("BULL_BULL_BULL_BEAR", "BULL_BULL_BULL_BULL", "BUY", "Combo 1"),
        ("BEAR_BEAR_BEAR_BULL", "BEAR_BEAR_BEAR_BEAR", "SELL", "Combo 1"),
        ("BULL_BULL_BEAR_BEAR", "BULL_BULL_BEAR_BULL", "BUY", "Combo 2"),
        ("BEAR_BEAR_BULL_BULL", "BEAR_BEAR_BULL_BEAR", "SELL", "Combo 2")
    ]

    all_candidates = []
    for f_st, t_st, side, c_type in triggers:
        for i in range(1, N - 1):
            if prev_states[i] == f_st and states[i] == t_st:
                # London & NY session: 06:00 to 18:00 UTC
                if 6 <= hours[i] <= 18:
                    all_candidates.append({
                        "bar_idx": i + 1,
                        "time": clean_df["time"].iloc[i + 1],
                        "side": side,
                        "combo": c_type,
                        "p_m1": clean_df["p_m1"].iloc[i],
                        "p_m3": clean_df["p_m3_buy"].iloc[i] if side == "BUY" else clean_df["p_m3_sell"].iloc[i],
                        "p_sm1": clean_df["p_sm1_bull"].iloc[i] if side == "BUY" else clean_df["p_sm1_bear"].iloc[i],
                        "p_sm3": clean_df["p_sm3"].iloc[i],
                        "low_wick": clean_df["lower_wick_ratio"].iloc[i],
                        "up_wick": clean_df["upper_wick_ratio"].iloc[i],
                        "vwap_dist": clean_df["dist_daily_vwap"].iloc[i],
                        "hour": hours[i]
                    })

    all_candidates.sort(key=lambda x: x["bar_idx"])
    print(f"Total raw Sniper transitions found: {len(all_candidates):,}")

    # Simulation engine for Option 4 Split Entry
    # Base: 25p SL / 75p TP, Limit offset: -3p (Unified Price Targets)
    base_sl = 25.0
    base_tp = 75.0
    lmt_offset = 3.0
    max_wait = 16
    max_hold = 80
    spread_pips = 0.8
    sl_dist = base_sl / 10000.0
    tp_dist = base_tp / 10000.0
    off_dist = lmt_offset / 10000.0
    sl_pips_lmt = base_sl - lmt_offset

    one_yr_ago = clean_df["time"].iloc[-1] - pd.Timedelta(days=365)

    def evaluate_configuration(filter_fn, config_name: str) -> dict:
        filtered = [c for c in all_candidates if filter_fn(c)]
        if len(filtered) < 10:
            return None

        mkt_trades = []
        lmt_trades = []
        last_exit = -1

        for c in filtered:
            idx = c["bar_idx"]
            if idx <= last_exit or idx >= N - 1:
                continue

            side = c["side"]
            p0 = opens[idx]

            sl_price_mkt = p0 - sl_dist if side == "BUY" else p0 + sl_dist
            tp_price_mkt = p0 + tp_dist if side == "BUY" else p0 - tp_dist
            lmt_entry_price = p0 - off_dist if side == "BUY" else p0 + off_dist

            # Unified targets: limit order uses the same absolute price targets
            sl_price_lmt = sl_price_mkt
            tp_price_lmt = tp_price_mkt

            # Simulate Market tranche
            exit_mkt = None; exit_mkt_idx = None
            for j in range(idx, min(idx + max_hold, N)):
                if side == "BUY":
                    if lows[j] <= sl_price_mkt: exit_mkt = sl_price_mkt; exit_mkt_idx = j; break
                    elif highs[j] >= tp_price_mkt: exit_mkt = tp_price_mkt; exit_mkt_idx = j; break
                else:
                    if highs[j] >= sl_price_mkt: exit_mkt = sl_price_mkt; exit_mkt_idx = j; break
                    elif lows[j] <= tp_price_mkt: exit_mkt = tp_price_mkt; exit_mkt_idx = j; break
            if exit_mkt is None:
                exit_mkt_idx = min(idx + max_hold - 1, N - 1); exit_mkt = closes[exit_mkt_idx]

            # Simulate Limit tranche
            lmt_filled = False; lmt_fill_idx = None; exit_lmt = None; exit_lmt_idx = None
            for j in range(idx, min(idx + max_wait, N)):
                if side == "BUY" and lows[j] <= lmt_entry_price:
                    lmt_filled = True; lmt_fill_idx = j; break
                elif side == "SELL" and highs[j] >= lmt_entry_price:
                    lmt_filled = True; lmt_fill_idx = j; break

            if lmt_filled:
                for j in range(lmt_fill_idx, min(idx + max_hold, N)):
                    if side == "BUY":
                        if lows[j] <= sl_price_lmt: exit_lmt = sl_price_lmt; exit_lmt_idx = j; break
                        elif highs[j] >= tp_price_lmt: exit_lmt = tp_price_lmt; exit_lmt_idx = j; break
                    else:
                        if highs[j] >= sl_price_lmt: exit_lmt = sl_price_lmt; exit_lmt_idx = j; break
                        elif lows[j] <= tp_price_lmt: exit_lmt = tp_price_lmt; exit_lmt_idx = j; break
                if exit_lmt is None:
                    exit_lmt_idx = min(idx + max_hold - 1, N - 1); exit_lmt = closes[exit_lmt_idx]

            last_exit = max(exit_mkt_idx or idx, exit_lmt_idx or idx)

            pip_mkt = (exit_mkt - p0) * 10000.0 - spread_pips if side == "BUY" else (p0 - exit_mkt) * 10000.0 - spread_pips
            r_mkt = pip_mkt / base_sl
            mkt_trades.append({
                "time": clean_df["time"].iloc[idx],
                "side": side,
                "r": r_mkt,
                "pips": pip_mkt,
                "is_win": r_mkt > 0
            })

            if lmt_filled:
                pip_lmt = (exit_lmt - lmt_entry_price) * 10000.0 - spread_pips if side == "BUY" else (lmt_entry_price - exit_lmt) * 10000.0 - spread_pips
                r_lmt = pip_lmt / sl_pips_lmt
                lmt_trades.append({
                    "time": clean_df["time"].iloc[lmt_fill_idx],
                    "side": side,
                    "r": r_lmt,
                    "pips": pip_lmt,
                    "is_win": r_lmt > 0
                })

        df_m = pd.DataFrame(mkt_trades)
        df_l = pd.DataFrame(lmt_trades)

        tot_setups = len(df_m)
        all_r = pd.concat([df_m["r"], df_l["r"]])
        all_pips = pd.concat([df_m["pips"], df_l["pips"]])
        all_sides = pd.concat([df_m["side"], df_l["side"]])
        all_wins = all_r > 0

        wr = all_wins.mean() * 100.0
        gp = all_r[all_wins].sum()
        gl = abs(all_r[~all_wins].sum())
        pf = (gp / gl) if gl > 0 else 99.0
        net_r = all_r.sum()
        net_pips = all_pips.sum()

        cum_r = all_r.cumsum()
        max_dd = (cum_r.cummax() - cum_r).max()

        # Directional Breakdown (Longs vs Shorts)
        is_long = all_sides == "BUY"
        r_long = all_r[is_long]
        r_short = all_r[~is_long]

        w_long = (r_long > 0).mean() * 100.0 if len(r_long) > 0 else 0.0
        gp_l = r_long[r_long > 0].sum(); gl_l = abs(r_long[r_long < 0].sum())
        pf_long = (gp_l / gl_l) if gl_l > 0 else 99.0
        net_r_long = r_long.sum() if len(r_long) > 0 else 0.0

        w_short = (r_short > 0).mean() * 100.0 if len(r_short) > 0 else 0.0
        gp_s = r_short[r_short > 0].sum(); gl_s = abs(r_short[r_short < 0].sum())
        pf_short = (gp_s / gl_s) if gl_s > 0 else 99.0
        net_r_short = r_short.sum() if len(r_short) > 0 else 0.0

        # 1-Year Holdout (Last 365 Days)
        m_1y = df_m[df_m["time"] >= one_yr_ago]
        l_1y = df_l[df_l["time"] >= one_yr_ago]
        r_1y = pd.concat([m_1y["r"], l_1y["r"]]) if (len(m_1y) + len(l_1y)) > 0 else pd.Series([0.0])
        w_1y = (r_1y > 0).mean() * 100.0 if len(r_1y) > 0 else 0.0
        gp_1y = r_1y[r_1y > 0].sum()
        gl_1y = abs(r_1y[r_1y < 0].sum())
        pf_1y = (gp_1y / gl_1y) if gl_1y > 0 else 99.0
        net_r_1y = r_1y.sum()

        return {
            "Config": config_name,
            "Setups": tot_setups,
            "Fills": len(all_r),
            "Lmt Fill %": f"{len(df_l)/tot_setups*100:.1f}%",
            "Win Rate": f"{wr:.1f}%",
            "PF": round(pf, 2),
            "Net R (4Y)": round(net_r, 1),
            "Net Pips (4Y)": round(net_pips, 1),
            "Max DD (R)": round(max_dd, 1),
            "Long Trades": len(r_long),
            "Long WR": f"{w_long:.1f}%",
            "Long PF": round(pf_long, 2),
            "Long Net R": round(net_r_long, 1),
            "Short Trades": len(r_short),
            "Short WR": f"{w_short:.1f}%",
            "Short PF": round(pf_short, 2),
            "Short Net R": round(net_r_short, 1),
            "1Y Trades": len(m_1y),
            "1Y WR": f"{w_1y:.1f}%",
            "1Y PF": round(pf_1y, 2),
            "1Y Net R": round(net_r_1y, 1),
            "raw_net_r": net_r,
            "raw_1y_r": net_r_1y,
            "raw_pf": pf
        }

    # =========================================================================
    # EXPERIMENTAL GRID OF OVERLAYS
    # =========================================================================
    experiments = [
        # Baseline
        (lambda c: True, "Baseline (Option 4, No Overlays)"),

        # Experiment 1: M1 Momentum Directional Gate
        (lambda c: (c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50), "Overlay A1: M1 Trend Directional Match (P>=0.50)"),
        (lambda c: (c["side"] == "BUY" and c["p_m1"] >= 0.52) or (c["side"] == "SELL" and c["p_m1"] <= 0.48), "Overlay A2: M1 Moderate Conviction (P>=0.52 / <=0.48)"),
        (lambda c: (c["side"] == "BUY" and c["p_m1"] >= 0.55) or (c["side"] == "SELL" and c["p_m1"] <= 0.45), "Overlay A3: M1 Strong Conviction (P>=0.55 / <=0.45)"),

        # Experiment 2: M3 Cross-Asset Macro Gate
        (lambda c: c["p_m3"] >= 0.40, "Overlay B1: M3 Cross-Asset Gate >= 0.40"),
        (lambda c: c["p_m3"] >= 0.45, "Overlay B2: M3 Cross-Asset Gate >= 0.45"),
        (lambda c: c["p_m3"] >= 0.50, "Overlay B3: M3 Cross-Asset Gate >= 0.50"),

        # Experiment 3: SM1 Swing Conviction Gate
        (lambda c: c["p_sm1"] >= 0.10, "Overlay C1: SM1 Swing Conviction >= 0.10"),
        (lambda c: c["p_sm1"] >= 0.15, "Overlay C2: SM1 Swing Conviction >= 0.15"),
        (lambda c: c["p_sm1"] >= 0.20, "Overlay C3: SM1 Swing Conviction >= 0.20"),
        (lambda c: c["p_sm1"] >= 0.25, "Overlay C4: SM1 Swing Conviction >= 0.25"),

        # Experiment 4: SM3 Macro Headroom Gate
        (lambda c: c["p_sm3"] >= 0.40, "Overlay D1: SM3 Macro Gate >= 0.40"),
        (lambda c: c["p_sm3"] >= 0.50, "Overlay D2: SM3 Macro Gate >= 0.50"),
        (lambda c: c["p_sm3"] >= 0.60, "Overlay D3: SM3 Macro Gate >= 0.60"),

        # Experiment 5: Dual Confluence
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40, "Overlay E1: M1 Directional + M3 Gate >= 0.40"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm1"] >= 0.15, "Overlay E2: M1 Directional + SM1 Conviction >= 0.15"),
        (lambda c: c["p_sm1"] >= 0.15 and c["p_sm3"] >= 0.50, "Overlay E3: SM1 Conviction >= 0.15 + SM3 Gate >= 0.50"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm3"] >= 0.50, "Overlay E4: M1 Directional + SM3 Gate >= 0.50"),
        (lambda c: c["p_m3"] >= 0.40 and c["p_sm3"] >= 0.50, "Overlay E5: Dual Macro Shields (M3 >= 0.40 + SM3 >= 0.50)"),

        # Experiment 6: Triple Harmonic Synergy
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm1"] >= 0.15 and c["p_m3"] >= 0.40, "Overlay F1: M1 Trend + SM1 + M3 Gate"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.52) or (c["side"] == "SELL" and c["p_m1"] <= 0.48)) and c["p_sm1"] >= 0.15 and c["p_m3"] >= 0.40, "Overlay F2: M1 Strong + SM1 + M3 Gate"),

        # Experiment 7: Structural Shields
        (lambda c: ((c["side"] == "BUY" and c["low_wick"] >= 0.15) or (c["side"] == "SELL" and c["up_wick"] >= 0.15)), "Overlay G1: Rejection Wick Armor (>= 15%)"),
        (lambda c: (c["side"] == "BUY" and c["vwap_dist"] <= 0.25) or (c["side"] == "SELL" and c["vwap_dist"] >= -0.25), "Overlay G2: VWAP Alignment (<= +0.25 ATR Long / >= -0.25 Short)"),

        # Experiment 8: Grand Champion Candidates (Combo H)
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40 and ((c["side"] == "BUY" and c["low_wick"] >= 0.15) or (c["side"] == "SELL" and c["up_wick"] >= 0.15)), "🏆 Combo H1: M1 Match + M3 Gate >= 0.40 + Wick Armor"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_sm1"] >= 0.15 and c["p_m3"] >= 0.40 and ((c["side"] == "BUY" and c["vwap_dist"] <= 0.25) or (c["side"] == "SELL" and c["vwap_dist"] >= -0.25)), "🏆 Combo H2: Triple Engine Synergy + VWAP Discount"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40 and c["p_sm3"] >= 0.50, "🏆 Combo H3: M1 Trend + Dual Macro Shields (M3 >= 0.40 + SM3 >= 0.50)"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.50) or (c["side"] == "SELL" and c["p_m1"] <= 0.50)) and c["p_m3"] >= 0.40 and c["p_sm1"] >= 0.15 and c["p_sm3"] >= 0.50, "🏆 Combo H4: Quad Engine Synergy (M1 + M3 + SM1 + SM3)"),
        (lambda c: ((c["side"] == "BUY" and c["p_m1"] >= 0.52) or (c["side"] == "SELL" and c["p_m1"] <= 0.48)) and c["p_m3"] >= 0.40 and c["p_sm3"] >= 0.50, "🏆 Combo H5: Conservative Directional + Dual Macro")
    ]

    print(f"\n[Step 6] Evaluating {len(experiments)} overlay configurations...")
    results = []
    for flt, name in experiments:
        res = evaluate_configuration(flt, name)
        if res:
            results.append(res)

    res_df = pd.DataFrame(results).sort_values("raw_net_r", ascending=False)

    print("\n" + "=" * 135)
    print("🏆 EUR/USD M15 SNIPER MODEL OVERLAYS LEADERBOARD (4-YEAR AUDIT & 1-YEAR HOLDOUT)")
    print("=" * 135)
    disp_cols = ["Config", "Setups", "Lmt Fill %", "Win Rate", "PF", "Net R (4Y)", "Net Pips (4Y)", "Max DD (R)", "1Y Trades", "1Y WR", "1Y PF", "1Y Net R"]
    print(res_df[disp_cols].to_string(index=False))

    print("\n" + "=" * 135)
    print("🧭 DIRECTIONAL BREAKDOWN: LONGS vs SHORTS (4-YEAR AUDIT)")
    print("=" * 135)
    dir_cols = ["Config", "Long Trades", "Long WR", "Long PF", "Long Net R", "Short Trades", "Short WR", "Short PF", "Short Net R"]
    print(res_df[dir_cols].head(10).to_string(index=False))

    # Save results to CSV for reporting
    res_df.to_csv(PROJECT_ROOT / "research" / "eurusd_m15_overlays_results.csv", index=False)
    print(f"\nSaved full results to research/eurusd_m15_overlays_results.csv")
    return res_df

if __name__ == "__main__":
    run_eurusd_overlays_study()
