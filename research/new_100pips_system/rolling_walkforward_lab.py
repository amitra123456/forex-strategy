"""
Rolling Walk-Forward Adaptive Engine
Eliminates regime drift by retraining models every 60 days on a rolling 1-year window.
Evaluates out-of-sample performance across all 8 pairs.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary

PAIR_TARGETS = {
    "GBPJPY": (28.0, 12.0),
    "EURJPY": (22.0, 10.0),
    "AUDNZD": (16.0, 8.0),
    "USDJPY": (20.0, 9.0),
    "GBPUSD": (20.0, 9.0),
    "EURUSD": (16.0, 8.0),
    "USDCAD": (18.0, 8.5),
    "AUDUSD": (16.0, 8.0),
}


def build_stationary_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    pip_mult = PIP_MULTIPLIERS[symbol]
    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    atr = df["atr_pips"] / pip_mult
    
    feats = pd.DataFrame(index=df.index)
    for lb in [1, 2, 4, 8, 16, 32]:
        feats[f"ret_{lb}"] = np.log(close / close.shift(lb)).fillna(0.0)
    for span in [9, 21, 55, 200]:
        ema = close.ewm(span=span, adjust=False).mean()
        feats[f"dist_ema_{span}"] = (close - ema) / np.maximum(atr, 1e-6)
    c_range = np.maximum(high - low, 1e-6)
    feats["body_ratio"] = (close - open_p) / c_range
    feats["upper_wick"] = (high - np.maximum(open_p, close)) / c_range
    feats["lower_wick"] = (np.minimum(open_p, close) - low) / c_range
    feats["close_loc"] = (close - low) / c_range
    feats["range_to_atr"] = c_range / np.maximum(atr, 1e-6)
    feats["atr_ratio"] = atr / np.maximum(atr.rolling(48).mean(), 1e-6)
    hours = df["time"].dt.hour
    feats["sin_hour"] = np.sin(2 * np.pi * hours / 24.0)
    feats["cos_hour"] = np.cos(2 * np.pi * hours / 24.0)
    feats["day_of_week"] = df["time"].dt.dayofweek
    feats["is_london"] = ((hours >= 7) & (hours <= 11)).astype(int)
    feats["is_ny"] = ((hours >= 12) & (hours <= 17)).astype(int)
    feats["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)
    feats["mom_accel"] = feats["ret_2"] - feats["ret_8"] / 4.0
    feats.fillna(0.0, inplace=True)
    return feats


def generate_triple_barrier_labels(df: pd.DataFrame, symbol: str, tp_pips: float, sl_pips: float, max_hold_bars: int = 16):
    n = len(df)
    y_long = np.zeros(n, dtype=int)
    y_short = np.zeros(n, dtype=int)
    pip_m = PIP_MULTIPLIERS[symbol]
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    tp_dist = tp_pips / pip_m
    sl_dist = sl_pips / pip_m
    
    for i in range(n - max_hold_bars - 1):
        entry_p = open_p[i + 1]
        l_tp = entry_p + tp_dist
        l_sl = entry_p - sl_dist
        s_tp = entry_p - tp_dist
        s_sl = entry_p + sl_dist
        
        l_hit_tp, l_hit_sl = False, False
        s_hit_tp, s_hit_sl = False, False
        
        for k in range(1, max_hold_bars + 1):
            idx = i + k
            h_k = high[idx]
            l_k = low[idx]
            if not l_hit_tp and not l_hit_sl:
                if l_k <= l_sl: l_hit_sl = True
                elif h_k >= l_tp: l_hit_tp = True
            if not s_hit_tp and not s_hit_sl:
                if h_k >= s_sl: s_hit_sl = True
                elif l_k <= s_tp: s_hit_tp = True
            if (l_hit_tp or l_hit_sl) and (s_hit_tp or s_hit_sl):
                break
        if l_hit_tp and not l_hit_sl: y_long[i] = 1
        if s_hit_tp and not s_hit_sl: y_short[i] = 1
    return y_long, y_short


def run_rolling_walkforward():
    print("\n" + "=" * 80)
    print("RUNNING ROLLING WALK-FORWARD VALIDATION (RETRAIN EVERY 60 DAYS)")
    print("=" * 80)
    
    all_oos_trades = []
    
    for sym in PAIRS_8:
        df = load_pair_data(sym, "M15")
        tp_p, sl_p = PAIR_TARGETS[sym]
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
        
        X_df = build_stationary_features(df, sym)
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p)
        
        X = X_df.values
        n = len(df)
        
        # 1 year training window = ~25,000 bars
        train_window = 25000
        step_size = 4000 # ~60 days
        
        sig_walkforward = np.zeros(n, dtype=int)
        
        # Rolling walk-forward loop
        for start_idx in range(train_window, n - step_size, step_size):
            train_start = start_idx - train_window
            train_end = start_idx
            test_start = start_idx
            test_end = min(start_idx + step_size, n)
            
            X_train = X[train_start:train_end]
            y_l_train = y_l[train_start:train_end]
            y_s_train = y_s[train_start:train_end]
            
            X_test = X[test_start:test_end]
            
            lgb_params = {
                "n_estimators": 120, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 15,
                "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
                "random_state": 42, "verbose": -1, "n_jobs": -1
            }
            
            clf_l = lgb.LGBMClassifier(**lgb_params)
            clf_l.fit(X_train, y_l_train)
            p_l_test = clf_l.predict_proba(X_test)[:, 1]
            
            clf_s = lgb.LGBMClassifier(**lgb_params)
            clf_s.fit(X_train, y_s_train)
            p_s_test = clf_s.predict_proba(X_test)[:, 1]
            
            # Dynamic 95th percentile threshold from current training window
            p_l_train = clf_l.predict_proba(X_train)[:, 1]
            p_s_train = clf_s.predict_proba(X_train)[:, 1]
            th_l = np.percentile(p_l_train, 95)
            th_s = np.percentile(p_s_train, 95)
            
            for k in range(len(X_test)):
                t_idx = test_start + k
                if p_l_test[k] >= th_l and p_l_test[k] > p_s_test[k] + 0.03:
                    sig_walkforward[t_idx] = 1
                elif p_s_test[k] >= th_s and p_s_test[k] > p_l_test[k] + 0.03:
                    sig_walkforward[t_idx] = -1
                    
        # Simulate trades for this pair on walk-forward portion
        opens = df["open"].values
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        times = df["time"].values
        
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry = 0.0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_bar = 0
        
        for i in range(train_window, n):
            if in_pos:
                bars_held = i - pos_bar
                bar_h = highs[i]
                bar_l = lows[i]
                bar_c = closes[i]
                exit_price = None
                exit_reason = None
                
                if pos_dir == 1:
                    if bar_l <= pos_sl: exit_price, exit_reason = pos_sl, "SL"
                    elif bar_h >= pos_tp: exit_price, exit_reason = pos_tp, "TP"
                    elif bars_held >= 16: exit_price, exit_reason = bar_c, "TIME"
                else:
                    if bar_h >= pos_sl: exit_price, exit_reason = pos_sl, "SL"
                    elif bar_l <= pos_tp: exit_price, exit_reason = pos_tp, "TP"
                    elif bars_held >= 16: exit_price, exit_reason = bar_c, "TIME"
                    
                if exit_price is not None:
                    raw = (exit_price - pos_entry) * pip_m if pos_dir == 1 else (pos_entry - exit_price) * pip_m
                    trades.append({
                        "symbol": sym, "direction": pos_dir, "entry_time": times[pos_bar],
                        "exit_time": times[i], "entry_price": pos_entry, "exit_price": exit_price,
                        "pips": raw - spread, "reason": exit_reason, "bars_held": bars_held
                    })
                    in_pos = False
                    continue
                    
            if not in_pos and sig_walkforward[i - 1] != 0:
                pos_dir = int(sig_walkforward[i - 1])
                pos_entry = opens[i]
                pos_bar = i
                in_pos = True
                
                sl_d = sl_p / pip_m
                tp_d = tp_p / pip_m
                if pos_dir == 1:
                    pos_sl = pos_entry - sl_d
                    pos_tp = pos_entry + tp_d
                else:
                    pos_sl = pos_entry + sl_d
                    pos_tp = pos_entry - tp_d
                    
        df_t = pd.DataFrame(trades)
        if not df_t.empty:
            all_oos_trades.append(df_t)
            m = compute_portfolio_metrics(df_t)
            print(f"[{sym:8s}] Walk-Forward Trades: {m['total_trades']:4d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:7.1f} | Max DD: {m['max_drawdown_pips']:5.1f}")
            
    if all_oos_trades:
        comb_df = pd.concat(all_oos_trades, ignore_index=True)
        m_tot = compute_portfolio_metrics(comb_df)
        print_metrics_summary(m_tot, "TRUE ROLLING WALK-FORWARD PORTFOLIO TOTAL (3 FULL YEARS UNSEEN)")


if __name__ == "__main__":
    run_rolling_walkforward()
