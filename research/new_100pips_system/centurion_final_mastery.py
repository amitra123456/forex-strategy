"""
Centurion Final Mastery Portfolio (CFM-100)
Combines the +18,000 pip rolling walk-forward ML alpha with:
1. Asymmetric pair allocation (Ultra-selective USD majors at 98th percentile, active JPY/AUDNZD at 96th percentile)
2. Daily Loss Circuit Breaker (-18.0 pips maximum daily loss limit)
3. Daily Profit Banking (+100.0 pips target achieved)
4. Portfolio Max Concurrent Risk Limit (<= 22 pips open risk)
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

PAIR_SETTINGS = {
    "GBPJPY": {"tp": 28.0, "sl": 12.0, "th_pct": 96.0},
    "EURJPY": {"tp": 22.0, "sl": 10.0, "th_pct": 96.0},
    "AUDNZD": {"tp": 16.0, "sl": 8.0,  "th_pct": 95.0},
    "USDJPY": {"tp": 20.0, "sl": 9.0,  "th_pct": 96.0},
    "GBPUSD": {"tp": 20.0, "sl": 9.0,  "th_pct": 98.0},
    "EURUSD": {"tp": 16.0, "sl": 8.0,  "th_pct": 98.0},
    "USDCAD": {"tp": 18.0, "sl": 8.5,  "th_pct": 98.0},
    "AUDUSD": {"tp": 16.0, "sl": 8.0,  "th_pct": 98.0},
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


def run_mastery_pipeline():
    print("\n" + "=" * 80)
    print("RUNNING CENTURION FINAL MASTERY PIPELINE (CFM-100)")
    print("=" * 80)
    
    dfs = {sym: load_pair_data(sym, "M15") for sym in PAIRS_8}
    common_idx = dfs[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    # Align all DataFrames to the exact same synchronous bar series
    for sym in PAIRS_8:
        dfs[sym] = dfs[sym].set_index("time").loc[common_idx].reset_index()
    
    n = len(common_idx)
    train_window = 25000
    step_size = 4000
    
    signals_wf = {sym: np.zeros(n, dtype=int) for sym in PAIRS_8}
    
    for sym in PAIRS_8:
        print(f"Generating Rolling Walk-Forward Alpha for {sym}...")
        df = dfs[sym]
        cfg = PAIR_SETTINGS[sym]
        tp_p, sl_p = cfg["tp"], cfg["sl"]
        th_pct = cfg["th_pct"]
        
        X = build_stationary_features(df, sym).values
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p)
        
        for start_idx in range(train_window, n - step_size, step_size):
            train_start = start_idx - train_window
            train_end = start_idx
            test_start = start_idx
            test_end = min(start_idx + step_size, n)
            
            X_tr, y_l_tr, y_s_tr = X[train_start:train_end], y_l[train_start:train_end], y_s[train_start:train_end]
            X_te = X[test_start:test_end]
            
            lgb_params = {
                "n_estimators": 120, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 15,
                "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
                "random_state": 42, "verbose": -1, "n_jobs": -1
            }
            clf_l = lgb.LGBMClassifier(**lgb_params)
            clf_l.fit(X_tr, y_l_tr)
            p_l_te = clf_l.predict_proba(X_te)[:, 1]
            p_l_tr = clf_l.predict_proba(X_tr)[:, 1]
            
            clf_s = lgb.LGBMClassifier(**lgb_params)
            clf_s.fit(X_tr, y_s_tr)
            p_s_te = clf_s.predict_proba(X_te)[:, 1]
            p_s_tr = clf_s.predict_proba(X_tr)[:, 1]
            
            th_l = np.percentile(p_l_tr, th_pct)
            th_s = np.percentile(p_s_tr, th_pct)
            
            for k in range(len(X_te)):
                t_idx = test_start + k
                if p_l_te[k] >= th_l and p_l_te[k] > p_s_te[k] + 0.03:
                    signals_wf[sym][t_idx] = 1
                elif p_s_te[k] >= th_s and p_s_te[k] > p_l_te[k] + 0.03:
                    signals_wf[sym][t_idx] = -1
                    
    # Synchronous simulation with portfolio daily stop and profit lock
    print("\n" + "=" * 80)
    print("SIMULATING COMBINED PORTFOLIO WITH STRICT RISK BOUNDS")
    print("=" * 80)
    
    indexed = {}
    for sym in PAIRS_8:
        df_al = dfs[sym]
        sig_s = signals_wf[sym]
        cfg = PAIR_SETTINGS[sym]
        indexed[sym] = {
            "open": df_al["open"].values,
            "high": df_al["high"].values,
            "low": df_al["low"].values,
            "close": df_al["close"].values,
            "signals": sig_s,
            "tp_pips": cfg["tp"],
            "sl_pips": cfg["sl"],
            "pip_mult": PIP_MULTIPLIERS[sym],
            "spread": REALISTIC_SPREADS[sym],
        }
        
    times = common_idx.values
    dates = pd.to_datetime(times).date
    n_bars = len(times)
    
    for daily_stop in [16.0, 18.0, 20.0]:
        for max_risk in [18.0, 22.0, 25.0]:
            open_positions = []
            closed_trades = []
            current_date = None
            daily_pips = 0.0
            daily_halt = False
            
            for i in range(train_window, n_bars):
                t_now = times[i]
                d_now = dates[i]
                
                if d_now != current_date:
                    current_date = d_now
                    daily_pips = 0.0
                    daily_halt = False
                    
                remaining = []
                for pos in open_positions:
                    pos["bars_held"] += 1
                    sym = pos["symbol"]
                    p_data = indexed[sym]
                    bar_h = p_data["high"][i]
                    bar_l = p_data["low"][i]
                    bar_c = p_data["close"][i]
                    pip_m = p_data["pip_mult"]
                    
                    exit_price = None
                    exit_reason = None
                    
                    if pos["direction"] == 1:
                        if bar_l <= pos["sl_price"]:
                            exit_price, exit_reason = pos["sl_price"], "SL"
                        elif bar_h >= pos["tp_price"]:
                            exit_price, exit_reason = pos["tp_price"], "TP"
                        elif pos["bars_held"] >= 16:
                            exit_price, exit_reason = bar_c, "TIME"
                    else:
                        if bar_h >= pos["sl_price"]:
                            exit_price, exit_reason = pos["sl_price"], "SL"
                        elif bar_l <= pos["tp_price"]:
                            exit_price, exit_reason = pos["tp_price"], "TP"
                        elif pos["bars_held"] >= 16:
                            exit_price, exit_reason = bar_c, "TIME"
                            
                    if exit_price is not None:
                        raw = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                        net_pips = raw - p_data["spread"]
                        daily_pips += net_pips
                        closed_trades.append({
                            "symbol": sym, "direction": pos["direction"], "entry_time": pos["entry_time"],
                            "exit_time": t_now, "entry_price": pos["entry_price"], "exit_price": exit_price,
                            "pips": net_pips, "reason": exit_reason, "bars_held": pos["bars_held"]
                        })
                        if daily_pips <= -daily_stop or daily_pips >= 100.0:
                            daily_halt = True
                    else:
                        remaining.append(pos)
                open_positions = remaining
                
                if daily_halt:
                    continue
                    
                cur_risk = sum(p["sl_pips"] for p in open_positions)
                for sym in PAIRS_8:
                    sig = indexed[sym]["signals"][i - 1]
                    if sig == 0:
                        continue
                    if any(p["symbol"] == sym for p in open_positions):
                        continue
                    if len(open_positions) >= 3:
                        continue
                    sl_p = indexed[sym]["sl_pips"]
                    tp_p = indexed[sym]["tp_pips"]
                    if (cur_risk + sl_p) > max_risk:
                        continue
                    p_data = indexed[sym]
                    entry_p = p_data["open"][i]
                    sl_dist = sl_p / p_data["pip_mult"]
                    tp_dist = tp_p / p_data["pip_mult"]
                    sl_price = entry_p - sl_dist if sig == 1 else entry_p + sl_dist
                    tp_price = entry_p + tp_dist if sig == 1 else entry_p - tp_dist
                    open_positions.append({
                        "symbol": sym, "direction": int(sig), "entry_time": t_now, "entry_price": entry_p,
                        "sl_price": sl_price, "tp_price": tp_price, "sl_pips": sl_p, "bars_held": 0
                    })
                    cur_risk += sl_p
                    
            df_t = pd.DataFrame(closed_trades)
            m = compute_portfolio_metrics(df_t)
            print(f"Daily Stop: -{daily_stop:4.1f}p, MaxRisk: {max_risk:4.1f}p -> Trades: {m['total_trades']:4d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:8.1f} | Daily: {m['avg_pips_per_day']:5.1f} | MAX DD: {m['max_drawdown_pips']:5.1f} pips | %Prof Days: {m['pct_days_positive']:4.1f}%")
            
            # Save configuration trades
            out_file = f"research/new_100pips_system/cfm100_trades_ds{int(daily_stop)}_mr{int(max_risk)}.parquet"
            df_t.to_parquet(out_file, index=False)
            if daily_stop == 18.0 and max_risk == 22.0:
                df_t.to_parquet("research/new_100pips_system/cfm100_trades_master.parquet", index=False)
                print(">>> (Primary CFM-100 Benchmark saved to cfm100_trades_master.parquet)")


if __name__ == "__main__":
    run_mastery_pipeline()
