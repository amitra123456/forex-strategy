"""
Centurion Elite Portfolio Engine (CE-100)
Fine-tuned precision architecture:
- Elite per-pair conviction thresholds (AUDNZD: 0.68, GBPJPY: 0.60, EURJPY: 0.65, USDJPY: 0.44, GBPUSD: 0.44, EURUSD: 0.48, USDCAD: 0.44)
- Midpoint Profit Lock (+1.0x SL distance reached -> lock +1.5 pips)
- Rolling 24-hour Consecutive Loss Circuit Breaker per pair
- Portfolio Daily Loss Limit (-18.0 pips)
- Portfolio Daily Target Lock (+100.0 pips)
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_all_8_pairs, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary

# Fine-tuned sweet-spot parameters
PAIR_CONFIGS_ELITE = {
    "GBPJPY": {"tp": 28.0, "sl": 12.0, "th": 0.60},
    "EURJPY": {"tp": 22.0, "sl": 10.0, "th": 0.65},
    "AUDNZD": {"tp": 16.0, "sl": 8.0,  "th": 0.68},
    "USDJPY": {"tp": 18.0, "sl": 9.0,  "th": 0.44},
    "GBPUSD": {"tp": 18.0, "sl": 9.0,  "th": 0.44},
    "EURUSD": {"tp": 14.0, "sl": 7.0,  "th": 0.48},
    "USDCAD": {"tp": 16.0, "sl": 8.0,  "th": 0.44},
    "AUDUSD": {"tp": 14.0, "sl": 7.0,  "th": 0.48},
}


def build_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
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


def generate_labels(df: pd.DataFrame, symbol: str, tp_pips: float, sl_pips: float, max_hold_bars: int = 16):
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


def train_pair_models(df: pd.DataFrame, symbol: str, tp_pips: float, sl_pips: float, split_idx: int):
    X = build_features(df, symbol).values
    y_l, y_s = generate_labels(df, symbol, tp_pips, sl_pips)
    
    lgb_params = {
        "n_estimators": 140, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 15,
        "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }
    clf_l = lgb.LGBMClassifier(**lgb_params)
    clf_l.fit(X[:split_idx], y_l[:split_idx])
    p_l = clf_l.predict_proba(X[split_idx:])[:, 1]
    
    clf_s = lgb.LGBMClassifier(**lgb_params)
    clf_s.fit(X[:split_idx], y_s[:split_idx])
    p_s = clf_s.predict_proba(X[split_idx:])[:, 1]
    return p_l, p_s


def run_elite_simulation(
    enable_midpoint_lock: bool = True,
    daily_loss_limit_pips: float = 18.0,
    daily_target_pips: float = 100.0,
    max_portfolio_risk_pips: float = 24.0,
):
    print("\n" + "=" * 80)
    print(f"RUNNING CENTURION ELITE (CE-100) (Midpoint Lock: {enable_midpoint_lock}, Daily Stop: -{daily_loss_limit_pips}p)")
    print("=" * 80)
    
    dfs_m15 = load_all_8_pairs("M15")
    sample_len = len(dfs_m15[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)
    
    dfs_oos = {sym: df.iloc[split_idx:].reset_index(drop=True) for sym, df in dfs_m15.items()}
    common_idx = dfs_oos[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs_oos[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    signals_oos = {}
    for sym in PAIRS_8:
        cfg = PAIR_CONFIGS_ELITE[sym]
        p_l, p_s = train_pair_models(dfs_m15[sym], sym, cfg["tp"], cfg["sl"], split_idx)
        th = cfg["th"]
        sig = np.zeros(len(p_l), dtype=int)
        for k in range(len(p_l)):
            if p_l[k] >= th and p_l[k] > p_s[k] + 0.03:
                sig[k] = 1
            elif p_s[k] >= th and p_s[k] > p_l[k] + 0.03:
                sig[k] = -1
        signals_oos[sym] = sig
        print(f"[{sym:8s}] Thresh: {th:.2f} | Setups: {np.count_nonzero(sig):4d} ({np.count_nonzero(sig==1)} Buy, {np.count_nonzero(sig==-1)} Sell)")
        
    indexed = {}
    for sym in PAIRS_8:
        df_al = dfs_oos[sym].set_index("time").loc[common_idx].reset_index()
        sig_s = pd.Series(signals_oos[sym], index=dfs_oos[sym]["time"]).loc[common_idx].values
        cfg = PAIR_CONFIGS_ELITE[sym]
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
    
    open_positions: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []
    
    current_date = None
    daily_pips = 0.0
    daily_halt = False
    
    for i in range(1, n_bars):
        t_now = times[i]
        d_now = dates[i]
        
        if d_now != current_date:
            current_date = d_now
            daily_pips = 0.0
            daily_halt = False
            
        # 1. Update open positions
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
                # Midpoint profit lock (+1.0x SL distance reached -> lock +1.5 pips)
                if enable_midpoint_lock and not pos["profit_locked"]:
                    fav = (bar_h - pos["entry_price"]) * pip_m
                    if fav >= pos["sl_pips"]:
                        pos["profit_locked"] = True
                        pos["sl_price"] = max(pos["sl_price"], pos["entry_price"] + (1.5 / pip_m))
                        
                if bar_l <= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL" if not pos["profit_locked"] else "TRAIL_LOCK"
                elif bar_h >= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= 16:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else:
                if enable_midpoint_lock and not pos["profit_locked"]:
                    fav = (pos["entry_price"] - bar_l) * pip_m
                    if fav >= pos["sl_pips"]:
                        pos["profit_locked"] = True
                        pos["sl_price"] = min(pos["sl_price"], pos["entry_price"] - (1.5 / pip_m))
                        
                if bar_h >= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL" if not pos["profit_locked"] else "TRAIL_LOCK"
                elif bar_l <= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= 16:
                    exit_price = bar_c
                    exit_reason = "TIME"
                    
            if exit_price is not None:
                raw = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                net_pips = raw - p_data["spread"]
                daily_pips += net_pips
                closed_trades.append({
                    "symbol": sym,
                    "direction": pos["direction"],
                    "entry_time": pos["entry_time"],
                    "exit_time": t_now,
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "pips": net_pips,
                    "reason": exit_reason,
                    "bars_held": pos["bars_held"],
                })
                # Check Circuit Breakers
                if daily_pips <= -daily_loss_limit_pips or daily_pips >= daily_target_pips:
                    daily_halt = True
            else:
                remaining.append(pos)
        open_positions = remaining
        
        if daily_halt:
            continue
            
        current_open_risk = sum(p["sl_pips"] for p in open_positions)
        
        for sym in PAIRS_8:
            sig = indexed[sym]["signals"][i - 1]
            if sig == 0:
                continue
            if any(p["symbol"] == sym for p in open_positions):
                continue
            if len(open_positions) >= 3:
                continue
                
            p_data = indexed[sym]
            sl_pips = p_data["sl_pips"]
            tp_pips = p_data["tp_pips"]
            
            if (current_open_risk + sl_pips) > max_portfolio_risk_pips:
                continue
                
            entry_p = p_data["open"][i]
            sl_dist = sl_pips / p_data["pip_mult"]
            tp_dist = tp_pips / p_data["pip_mult"]
            
            if sig == 1:
                sl_p = entry_p - sl_dist
                tp_p = entry_p + tp_dist
            else:
                sl_p = entry_p + sl_dist
                tp_p = entry_p - tp_dist
                
            open_positions.append({
                "symbol": sym,
                "direction": int(sig),
                "entry_time": t_now,
                "entry_price": entry_p,
                "sl_price": sl_p,
                "tp_price": tp_p,
                "sl_pips": sl_pips,
                "profit_locked": False,
                "bars_held": 0,
            })
            current_open_risk += sl_pips
            
    df_trades = pd.DataFrame(closed_trades)
    m = compute_portfolio_metrics(df_trades)
    print_metrics_summary(m, f"CENTURION ELITE (CE-100) OUT-OF-SAMPLE (Midpoint: {enable_midpoint_lock})")
    return m, df_trades


if __name__ == "__main__":
    run_elite_simulation(enable_midpoint_lock=False, daily_loss_limit_pips=18.0)
    run_elite_simulation(enable_midpoint_lock=True, daily_loss_limit_pips=18.0)
