"""
EUR/USD: Overlaying Sniper H1 and/or H4 Individually and as a Group on M1/M3 and SM1/SM3 Trades
================================================================================================
Comprehensive Directional Backtest & Forensic Concordance Audit across 100,000 M15 Bars (2022-2026).

Engines Audited:
  Engine 1: M1/M3 Fast Momentum (08:00-16:00 UTC, 1.5x ATR SL, 2.5x ATR TP, 16 bars max hold)
  Engine 2: SM1/SM3 Swing Alpha (06:00-18:00 UTC, 1.2x ATR+2p SL, 1.7x ATR TP, 32 bars max hold)

Overlays Evaluated:
  1. H1 Sniper Individually (P >= 0.50, 0.52, 0.55)
  2. H4 Sniper Individually (P >= 0.50, 0.52, 0.55)
  3. Group (H1 + H4 Dual Alignment):
     - Dual Match (Both >= 0.50)
     - Dual Conservative (Both >= 0.52 / <= 0.48)
     - Staggered H4 Leader (H4 >= 0.52 + H1 >= 0.50)
     - Staggered H1 Leader (H1 >= 0.52 + H4 >= 0.50)
     - Dual High Conviction (Both >= 0.55 / <= 0.45)
================================================================================================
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

def run_study():
    print("=" * 115)
    print("🔬 EUR/USD: H1 & H4 SNIPER OVERLAY AUDIT ON M1/M3 & SM1/SM3 ENGINES")
    print("=" * 115)

    print("\n[Step 1] Loading feature matrix and trained MTF models...")
    df = pd.read_parquet(FEAT_PATH)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    bundle = joblib.load(BUNDLE_PATH)
    h4_feats = bundle["h4_features"]
    h1_feats = bundle["h1_features"]

    valid_mask = df["d1_ema200"].notna() & df["us_de_10y_spread"].notna()
    clean_df = df[valid_mask].copy().reset_index(drop=True)
    N = len(clean_df)
    print(f"Total dataset: {N:,} bars ({clean_df['time'].iloc[0]} to {clean_df['time'].iloc[-1]})")

    print("\n[Step 2] Computing H1 and H4 Sniper Probabilities...")
    clean_df["p_h4"] = bundle["clf_h4"].predict_proba(clean_df[h4_feats].values)[:, 1]
    clean_df["p_h1"] = bundle["clf_h1"].predict_proba(clean_df[h1_feats].values)[:, 1]

    print("\n[Step 3] Computing M1/M3 Model Probabilities...")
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

    df_sm_merged[sm1_feats] = df_sm_merged[sm1_feats].ffill().bfill().fillna(0)
    df_sm_merged[sm3_feats] = df_sm_merged[sm3_feats].ffill().bfill().fillna(0)

    sm1_preds = sm1_model.predict(df_sm_merged[sm1_feats].values)
    sm3_preds = sm3_model.predict(df_sm_merged[sm3_feats].values)

    clean_df["p_sm1_bull"] = sm1_preds[:, 1]
    clean_df["p_sm1_bear"] = sm1_preds[:, 2]
    clean_df["p_sm3"] = sm3_preds
    clean_df["sweep_low_reject"] = df_sm_merged["sweep_low_reject"].values
    clean_df["sweep_high_reject"] = df_sm_merged["sweep_high_reject"].values

    opens = clean_df["open"].values
    highs = clean_df["high"].values
    lows = clean_df["low"].values
    closes = clean_df["close"].values
    atrs = (clean_df["atr_15"].values + 1e-6)
    hours = clean_df["time"].dt.hour.values
    one_yr_ago = clean_df["time"].iloc[-1] - pd.Timedelta(days=365)
    spread_pips = 0.8

    # =========================================================================
    # PART A: BASELINE M1/M3 MOMENTUM TRADES
    # =========================================================================
    print("\n[Step 5] Extracting Baseline M1/M3 Signals...")
    m1_trades_raw = []
    # M1 threshold: >= 0.55 (BUY) / <= 0.45 (SELL), M3 >= 0.40, Hours: 08:00 - 16:00 UTC
    for i in range(1, N - 1):
        if 8 <= hours[i] <= 16:
            p_m1_val = clean_df["p_m1"].iloc[i]
            p_h1_val = clean_df["p_h1"].iloc[i]
            p_h4_val = clean_df["p_h4"].iloc[i]

            if p_m1_val >= 0.55:
                p_m3 = clean_df["p_m3_buy"].iloc[i]
                if p_m3 >= 0.40:
                    m1_trades_raw.append({
                        "bar_idx": i + 1,
                        "time": clean_df["time"].iloc[i + 1],
                        "side": "BUY",
                        "p_h1": p_h1_val,
                        "p_h4": p_h4_val
                    })
            elif p_m1_val <= 0.45:
                p_m3 = clean_df["p_m3_sell"].iloc[i]
                if p_m3 >= 0.40:
                    m1_trades_raw.append({
                        "bar_idx": i + 1,
                        "time": clean_df["time"].iloc[i + 1],
                        "side": "SELL",
                        "p_h1": p_h1_val,
                        "p_h4": p_h4_val
                    })

    print(f"Total raw M1/M3 triggers generated: {len(m1_trades_raw):,}")

    # =========================================================================
    # PART B: BASELINE SM1/SM3 SWING TRADES
    # =========================================================================
    print("\n[Step 6] Extracting Baseline SM1/SM3 Signals...")
    sm1_trades_raw = []
    # SM1 threshold: >= 0.20, SM3 >= 0.50, Sweep reject, Hours: 06:00 - 18:00 UTC
    for i in range(1, N - 1):
        if 6 <= hours[i] <= 18:
            is_l_sweep = clean_df["sweep_low_reject"].iloc[i]
            is_s_sweep = clean_df["sweep_high_reject"].iloc[i]
            p_bull = clean_df["p_sm1_bull"].iloc[i]
            p_bear = clean_df["p_sm1_bear"].iloc[i]
            p_sm3_val = clean_df["p_sm3"].iloc[i]
            p_h1_val = clean_df["p_h1"].iloc[i]
            p_h4_val = clean_df["p_h4"].iloc[i]

            if is_l_sweep and p_bull >= 0.20 and p_sm3_val >= 0.50:
                sm1_trades_raw.append({
                    "bar_idx": i + 1,
                    "time": clean_df["time"].iloc[i + 1],
                    "side": "BUY",
                    "p_h1": p_h1_val,
                    "p_h4": p_h4_val
                })
            elif is_s_sweep and p_bear >= 0.20 and p_sm3_val >= 0.50:
                sm1_trades_raw.append({
                    "bar_idx": i + 1,
                    "time": clean_df["time"].iloc[i + 1],
                    "side": "SELL",
                    "p_h1": p_h1_val,
                    "p_h4": p_h4_val
                })

    print(f"Total raw SM1/SM3 triggers generated: {len(sm1_trades_raw):,}")

    # Simulator function
    def simulate_trades(trade_list, sl_mult, tp_mult, max_hold, sl_buf_pips=0.0):
        trades = []
        last_exit = -1

        for t in trade_list:
            idx = t["bar_idx"]
            if idx <= last_exit or idx >= N - 1:
                continue

            side = t["side"]
            p0 = opens[idx]
            cur_atr = atrs[idx]

            sl_dist = (sl_mult * cur_atr) + (sl_buf_pips / 10000.0)
            tp_dist = tp_mult * cur_atr
            sl_pips = sl_dist * 10000.0

            sl_price = p0 - sl_dist if side == "BUY" else p0 + sl_dist
            tp_price = p0 + tp_dist if side == "BUY" else p0 - tp_dist

            exit_price = None; exit_idx = None
            for j in range(idx, min(idx + max_hold, N)):
                if side == "BUY":
                    if lows[j] <= sl_price: exit_price = sl_price; exit_idx = j; break
                    elif highs[j] >= tp_price: exit_price = tp_price; exit_idx = j; break
                else:
                    if highs[j] >= sl_price: exit_price = sl_price; exit_idx = j; break
                    elif lows[j] <= tp_price: exit_price = tp_price; exit_idx = j; break

            if exit_price is None:
                exit_idx = min(idx + max_hold - 1, N - 1)
                exit_price = closes[exit_idx]

            last_exit = exit_idx
            pip_pnl = (exit_price - p0) * 10000.0 - spread_pips if side == "BUY" else (p0 - exit_price) * 10000.0 - spread_pips
            r_pnl = pip_pnl / sl_pips

            trades.append({
                "time": clean_df["time"].iloc[idx],
                "side": side,
                "r": r_pnl,
                "pips": pip_pnl,
                "is_win": r_pnl > 0
            })

        if not trades:
            return None

        df_res = pd.DataFrame(trades)
        n_tr = len(df_res)
        all_r = df_res["r"]
        all_pips = df_res["pips"]
        all_sides = df_res["side"]
        all_wins = all_r > 0

        wr = all_wins.mean() * 100.0
        gp = all_r[all_wins].sum()
        gl = abs(all_r[~all_wins].sum())
        pf = (gp / gl) if gl > 0 else 99.0
        net_r = all_r.sum()
        net_pips = all_pips.sum()
        exp_r = net_r / n_tr

        cum_r = all_r.cumsum()
        max_dd = (cum_r.cummax() - cum_r).max()

        # Directional stats
        is_long = (all_sides == "BUY")
        r_l = all_r[is_long]; r_s = all_r[~is_long]
        w_l = (r_l > 0).mean() * 100.0 if len(r_l) > 0 else 0.0
        gp_l = r_l[r_l > 0].sum(); gl_l = abs(r_l[r_l < 0].sum()); pf_l = (gp_l / gl_l) if gl_l > 0 else 99.0; net_r_l = r_l.sum() if len(r_l) > 0 else 0.0
        w_s = (r_s > 0).mean() * 100.0 if len(r_s) > 0 else 0.0
        gp_s = r_s[r_s > 0].sum(); gl_s = abs(r_s[r_s < 0].sum()); pf_s = (gp_s / gl_s) if gl_s > 0 else 99.0; net_r_s = r_s.sum() if len(r_s) > 0 else 0.0

        # 1Y Holdout
        df_1y = df_res[df_res["time"] >= one_yr_ago]
        r_1y = df_1y["r"] if len(df_1y) > 0 else pd.Series([0.0])
        w_1y = (r_1y > 0).mean() * 100.0 if len(df_1y) > 0 else 0.0
        gp_1y = r_1y[r_1y > 0].sum()
        gl_1y = abs(r_1y[r_1y < 0].sum())
        pf_1y = (gp_1y / gl_1y) if gl_1y > 0 else 99.0
        net_r_1y = r_1y.sum()

        return {
            "Trades": n_tr,
            "Win Rate": f"{wr:.1f}%",
            "PF": round(pf, 2),
            "Net R": round(net_r, 1),
            "Net Pips": round(net_pips, 1),
            "Max DD": round(max_dd, 1),
            "Exp/Tr": round(exp_r, 3),
            "Long Trades": len(r_l),
            "Long WR": f"{w_l:.1f}%",
            "Long PF": round(pf_l, 2),
            "Long Net R": round(net_r_l, 1),
            "Short Trades": len(r_s),
            "Short WR": f"{w_s:.1f}%",
            "Short PF": round(pf_s, 2),
            "Short Net R": round(net_r_s, 1),
            "1Y Trades": len(df_1y),
            "1Y WR": f"{w_1y:.1f}%",
            "1Y PF": round(pf_1y, 2),
            "1Y Net R": round(net_r_1y, 1),
            "raw_net_r": net_r
        }

    # Overlay filter definitions
    overlay_filters = [
        ("1. Baseline (No HTF Overlay)", lambda t: True),

        # H1 Sniper Individually
        ("2. H1 Sniper Only (Match P>=0.50)",
         lambda t: (t["side"] == "BUY" and t["p_h1"] >= 0.50) or (t["side"] == "SELL" and t["p_h1"] <= 0.50)),
        ("3. H1 Sniper Only (Conservative P>=0.52)",
         lambda t: (t["side"] == "BUY" and t["p_h1"] >= 0.52) or (t["side"] == "SELL" and t["p_h1"] <= 0.48)),
        ("4. H1 Sniper Only (Strict P>=0.55)",
         lambda t: (t["side"] == "BUY" and t["p_h1"] >= 0.55) or (t["side"] == "SELL" and t["p_h1"] <= 0.45)),

        # H4 Sniper Individually
        ("5. H4 Sniper Only (Match P>=0.50)",
         lambda t: (t["side"] == "BUY" and t["p_h4"] >= 0.50) or (t["side"] == "SELL" and t["p_h4"] <= 0.50)),
        ("6. H4 Sniper Only (Conservative P>=0.52)",
         lambda t: (t["side"] == "BUY" and t["p_h4"] >= 0.52) or (t["side"] == "SELL" and t["p_h4"] <= 0.48)),
        ("7. H4 Sniper Only (Strict P>=0.55)",
         lambda t: (t["side"] == "BUY" and t["p_h4"] >= 0.55) or (t["side"] == "SELL" and t["p_h4"] <= 0.45)),

        # Group Overlays (H1 + H4 Dual Alignment)
        ("8. Group: Dual Match (Both H1 & H4 >=0.50)",
         lambda t: ((t["side"] == "BUY" and t["p_h1"] >= 0.50 and t["p_h4"] >= 0.50) or
                    (t["side"] == "SELL" and t["p_h1"] <= 0.50 and t["p_h4"] <= 0.50))),
        ("9. Group: Dual Conservative (Both H1 & H4 >=0.52)",
         lambda t: ((t["side"] == "BUY" and t["p_h1"] >= 0.52 and t["p_h4"] >= 0.52) or
                    (t["side"] == "SELL" and t["p_h1"] <= 0.48 and t["p_h4"] <= 0.48))),
        ("10. Group: Staggered (H4 >=0.52 + H1 >=0.50)",
         lambda t: ((t["side"] == "BUY" and t["p_h4"] >= 0.52 and t["p_h1"] >= 0.50) or
                    (t["side"] == "SELL" and t["p_h4"] <= 0.48 and t["p_h1"] <= 0.50))),
        ("11. Group: Staggered (H1 >=0.52 + H4 >=0.50)",
         lambda t: ((t["side"] == "BUY" and t["p_h1"] >= 0.52 and t["p_h4"] >= 0.50) or
                    (t["side"] == "SELL" and t["p_h1"] <= 0.48 and t["p_h4"] <= 0.50))),
        ("12. Group: Dual Strict (Both H1 & H4 >=0.55)",
         lambda t: ((t["side"] == "BUY" and t["p_h1"] >= 0.55 and t["p_h4"] >= 0.55) or
                    (t["side"] == "SELL" and t["p_h1"] <= 0.45 and t["p_h4"] <= 0.45))),
    ]

    # Evaluate on Engine 1: M1/M3 (1.5x SL / 2.5x TP / 16 bars)
    print("\n" + "=" * 125)
    print("🏆 ENGINE 1: EUR/USD M1/M3 MOMENTUM ENGINE WITH H1 & H4 SNIPER OVERLAYS")
    print("=" * 125)
    m1_results = []
    for lbl, flt in overlay_filters:
        sub_list = [t for t in m1_trades_raw if flt(t)]
        res = simulate_trades(sub_list, sl_mult=1.5, tp_mult=2.5, max_hold=16, sl_buf_pips=0.0)
        if res:
            res["Overlay Configuration"] = lbl
            m1_results.append(res)

    df_m1_out = pd.DataFrame(m1_results)
    disp_cols = ["Overlay Configuration", "Trades", "Win Rate", "PF", "Net R", "Net Pips", "Max DD", "Exp/Tr", "1Y Trades", "1Y WR", "1Y PF", "1Y Net R"]
    print(df_m1_out[disp_cols].to_string(index=False))

    # Evaluate on Engine 2: SM1/SM3 (1.2x SL + 2p buffer / 1.7x TP / 32 bars)
    print("\n" + "=" * 125)
    print("🏆 ENGINE 2: EUR/USD SM1/SM3 SWING ALPHA ENGINE WITH H1 & H4 SNIPER OVERLAYS")
    print("=" * 125)
    sm1_results = []
    for lbl, flt in overlay_filters:
        sub_list = [t for t in sm1_trades_raw if flt(t)]
        res = simulate_trades(sub_list, sl_mult=1.2, tp_mult=1.7, max_hold=32, sl_buf_pips=2.0)
        if res:
            res["Overlay Configuration"] = lbl
            sm1_results.append(res)

    df_sm1_out = pd.DataFrame(sm1_results)
    print(df_sm1_out[disp_cols].to_string(index=False))

    # Directional Breakdown table
    print("\n" + "=" * 125)
    print("🧭 DIRECTIONAL BREAKDOWN: M1/M3 LONGS vs SHORTS UNDER TOP OVERLAYS")
    print("=" * 125)
    dir_cols = ["Overlay Configuration", "Long Trades", "Long WR", "Long PF", "Long Net R", "Short Trades", "Short WR", "Short PF", "Short Net R"]
    print(df_m1_out[dir_cols].head(8).to_string(index=False))

    print("\n" + "=" * 125)
    print("🧭 DIRECTIONAL BREAKDOWN: SM1/SM3 LONGS vs SHORTS UNDER TOP OVERLAYS")
    print("=" * 125)
    print(df_sm1_out[dir_cols].head(8).to_string(index=False))

    # Export results to CSV
    df_m1_out.to_csv(PROJECT_ROOT / "research" / "eurusd_m1m3_sniper_overlay_results.csv", index=False)
    df_sm1_out.to_csv(PROJECT_ROOT / "research" / "eurusd_sm1sm3_sniper_overlay_results.csv", index=False)
    print("\nSaved results to research/eurusd_m1m3_sniper_overlay_results.csv and eurusd_sm1sm3_sniper_overlay_results.csv")

    return df_m1_out, df_sm1_out

if __name__ == "__main__":
    run_study()
