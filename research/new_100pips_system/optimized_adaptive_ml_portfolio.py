"""
Optimized Adaptive Machine Learning Portfolio Engine (AMCF-8)
Combines:
1. ATR-Normalized Triple-Barrier Labeling across all 8 pairs
2. Cross-Currency Relative Strength Features (USD, EUR, GBP, JPY, AUD, CAD, NZD)
3. Dynamic Trailing Profit Lock (turns drawdowns into wins)
4. Portfolio Daily Loss Limit (-20.0 pips circuit breaker) & Daily Target Lock (+100.0 pips)
5. Currency Exposure Limits (max 2 USD, max 2 JPY)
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


def compute_cross_currency_features(dfs: Dict[str, pd.DataFrame], lookback: int = 8) -> Dict[str, pd.Series]:
    """Computes real-time currency strength for 7 currencies."""
    common_idx = dfs[PAIRS_8[0]]["time"]
    for sym in PAIRS_8[1:]:
        common_idx = common_idx[common_idx.isin(dfs[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    ret_dict = {}
    for sym in PAIRS_8:
        df_al = dfs[sym].set_index("time").loc[common_idx].reset_index()
        ret_dict[sym] = pd.Series(df_al["close"]).pct_change(lookback).fillna(0.0)
        ret_dict[sym].index = common_idx
        
    cur_strength = {}
    cur_strength["EUR"] = (ret_dict["EURUSD"] + ret_dict["EURJPY"]) / 2.0
    cur_strength["GBP"] = (ret_dict["GBPUSD"] + ret_dict["GBPJPY"]) / 2.0
    cur_strength["USD"] = (-ret_dict["EURUSD"] - ret_dict["GBPUSD"] + ret_dict["USDJPY"] - ret_dict["AUDUSD"] + ret_dict["USDCAD"]) / 5.0
    cur_strength["JPY"] = (-ret_dict["USDJPY"] - ret_dict["EURJPY"] - ret_dict["GBPJPY"]) / 3.0
    cur_strength["AUD"] = (ret_dict["AUDUSD"] + ret_dict["AUDNZD"]) / 2.0
    cur_strength["CAD"] = (-ret_dict["USDCAD"])
    cur_strength["NZD"] = (-ret_dict["AUDNZD"])
    return cur_strength


def build_enhanced_features(df: pd.DataFrame, symbol: str, cur_strengths: Dict[str, pd.Series]) -> pd.DataFrame:
    """Builds multi-horizon, microstructure, and currency-divergence features."""
    pip_mult = PIP_MULTIPLIERS[symbol]
    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    atr = df["atr_pips"] / pip_mult
    
    feats = pd.DataFrame(index=df.index)
    
    # 1. Multi-scale log returns
    for lb in [1, 2, 4, 8, 16, 32]:
        feats[f"ret_{lb}"] = np.log(close / close.shift(lb)).fillna(0.0)
        
    # 2. Moving average distances normalized by ATR
    for span in [9, 21, 55, 200]:
        ema = close.ewm(span=span, adjust=False).mean()
        feats[f"dist_ema_{span}"] = (close - ema) / np.maximum(atr, 1e-6)
        
    # 3. Microstructure & Candle Anatomy
    c_range = np.maximum(high - low, 1e-6)
    feats["body_ratio"] = (close - open_p) / c_range
    feats["upper_wick"] = (high - np.maximum(open_p, close)) / c_range
    feats["lower_wick"] = (np.minimum(open_p, close) - low) / c_range
    feats["close_loc"] = (close - low) / c_range
    
    # 4. Volatility dynamics
    feats["range_to_atr"] = c_range / np.maximum(atr, 1e-6)
    feats["atr_ratio"] = atr / np.maximum(atr.rolling(48).mean(), 1e-6)
    
    # 5. Session indicators
    hours = df["time"].dt.hour
    feats["sin_hour"] = np.sin(2 * np.pi * hours / 24.0)
    feats["cos_hour"] = np.cos(2 * np.pi * hours / 24.0)
    feats["day_of_week"] = df["time"].dt.dayofweek
    feats["is_london"] = ((hours >= 7) & (hours <= 11)).astype(int)
    feats["is_ny"] = ((hours >= 12) & (hours <= 17)).astype(int)
    feats["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)
    
    # 6. Currency relative strength difference
    pair_map = {
        "EURUSD": ("EUR", "USD"),
        "GBPUSD": ("GBP", "USD"),
        "USDJPY": ("USD", "JPY"),
        "AUDUSD": ("AUD", "USD"),
        "USDCAD": ("USD", "CAD"),
        "EURJPY": ("EUR", "JPY"),
        "GBPJPY": ("GBP", "JPY"),
        "AUDNZD": ("AUD", "NZD"),
    }
    base, quote = pair_map[symbol]
    if base in cur_strengths and quote in cur_strengths:
        s_base = cur_strengths[base].reindex(df["time"]).fillna(0.0).values
        s_quote = cur_strengths[quote].reindex(df["time"]).fillna(0.0).values
        feats["currency_diff"] = s_base - s_quote
    else:
        feats["currency_diff"] = 0.0
        
    feats.fillna(0.0, inplace=True)
    return feats


def generate_atr_triple_barrier_labels(
    df: pd.DataFrame,
    symbol: str,
    tp_atr_mult: float = 1.6,
    sl_atr_mult: float = 0.9,
    max_hold_bars: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Labels bars using ATR-normalized targets (fair across all 8 pairs)."""
    n = len(df)
    y_long = np.zeros(n, dtype=int)
    y_short = np.zeros(n, dtype=int)
    
    pip_mult = PIP_MULTIPLIERS[symbol]
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    atrs = (df["atr_pips"].values / pip_mult)
    
    for i in range(n - max_hold_bars - 1):
        entry_p = open_p[i + 1] # Next bar open
        cur_atr = atrs[i]
        
        tp_dist = cur_atr * tp_atr_mult
        sl_dist = max(cur_atr * sl_atr_mult, 6.0 / pip_mult)
        
        long_tp = entry_p + tp_dist
        long_sl = entry_p - sl_dist
        short_tp = entry_p - tp_dist
        short_sl = entry_p + sl_dist
        
        long_hit_tp = False
        long_hit_sl = False
        short_hit_tp = False
        short_hit_sl = False
        
        for k in range(1, max_hold_bars + 1):
            idx = i + k
            h_k = high[idx]
            l_k = low[idx]
            
            # Long check (pessimistic)
            if not long_hit_tp and not long_hit_sl:
                if l_k <= long_sl:
                    long_hit_sl = True
                elif h_k >= long_tp:
                    long_hit_tp = True
                    
            # Short check (pessimistic)
            if not short_hit_tp and not short_hit_sl:
                if h_k >= short_sl:
                    short_hit_sl = True
                elif l_k <= short_tp:
                    short_hit_tp = True
                    
            if (long_hit_tp or long_hit_sl) and (short_hit_tp or short_hit_sl):
                break
                
        if long_hit_tp and not long_hit_sl:
            y_long[i] = 1
        if short_hit_tp and not short_hit_sl:
            y_short[i] = 1
            
    return y_long, y_short


def run_portfolio_system_simulation(
    dfs_oos: Dict[str, pd.DataFrame],
    signals_oos: Dict[str, np.ndarray],
    sl_atr_mult: float = 0.9,
    tp_atr_mult: float = 1.6,
    max_hold_bars: int = 16,
    daily_loss_limit_pips: float = 20.0,
    daily_profit_target_pips: float = 100.0,
    trail_trigger_atr_mult: float = 0.8,
    trail_lock_pips: float = 1.5,
    max_concurrent_usd: int = 2,
    max_concurrent_jpy: int = 2,
    max_total_trades: int = 4,
) -> pd.DataFrame:
    """Simulates the combined multi-pair portfolio with strict risk guards."""
    symbols = list(dfs_oos.keys())
    common_idx = dfs_oos[symbols[0]]["time"]
    for sym in symbols[1:]:
        common_idx = common_idx[common_idx.isin(dfs_oos[sym]["time"])]
    common_idx = pd.Series(common_idx).sort_values().reset_index(drop=True)
    
    indexed = {}
    for sym in symbols:
        df_al = dfs_oos[sym].set_index("time").loc[common_idx].reset_index()
        sig_s = pd.Series(signals_oos[sym], index=dfs_oos[sym]["time"]).loc[common_idx].values
        indexed[sym] = {
            "open": df_al["open"].values,
            "high": df_al["high"].values,
            "low": df_al["low"].values,
            "close": df_al["close"].values,
            "atr_pips": df_al["atr_pips"].values,
            "signals": sig_s,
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
        
        # New day reset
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
                # Dynamic profit lock
                fav_pips = (bar_h - pos["entry_price"]) * pip_m
                if not pos["profit_locked"] and fav_pips >= pos["trail_trigger_pips"]:
                    pos["profit_locked"] = True
                    pos["sl_price"] = max(pos["sl_price"], pos["entry_price"] + (trail_lock_pips / pip_m))
                    
                if bar_l <= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL" if not pos["profit_locked"] else "TRAIL_LOCK"
                elif bar_h >= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
            else:
                fav_pips = (pos["entry_price"] - bar_l) * pip_m
                if not pos["profit_locked"] and fav_pips >= pos["trail_trigger_pips"]:
                    pos["profit_locked"] = True
                    pos["sl_price"] = min(pos["sl_price"], pos["entry_price"] - (trail_lock_pips / pip_m))
                    
                if bar_h >= pos["sl_price"]:
                    exit_price = pos["sl_price"]
                    exit_reason = "SL" if not pos["profit_locked"] else "TRAIL_LOCK"
                elif bar_l <= pos["tp_price"]:
                    exit_price = pos["tp_price"]
                    exit_reason = "TP"
                elif pos["bars_held"] >= max_hold_bars:
                    exit_price = bar_c
                    exit_reason = "TIME"
                    
            if exit_price is not None:
                raw_pips = (exit_price - pos["entry_price"]) * pip_m if pos["direction"] == 1 else (pos["entry_price"] - exit_price) * pip_m
                net_pips = raw_pips - p_data["spread"]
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
                # Check Circuit Breaker (loss limit or profit target)
                if daily_pips <= -daily_loss_limit_pips or daily_pips >= daily_profit_target_pips:
                    daily_halt = True
            else:
                remaining.append(pos)
        open_positions = remaining
        
        # Halt new entries if daily threshold reached
        if daily_halt:
            continue
            
        # 2. Check for new entries from bar i-1 signals
        for sym in symbols:
            sig = indexed[sym]["signals"][i - 1]
            if sig == 0:
                continue
                
            if any(p["symbol"] == sym for p in open_positions):
                continue
            if len(open_positions) >= max_total_trades:
                continue
            if "USD" in sym and sum(1 for p in open_positions if "USD" in p["symbol"]) >= max_concurrent_usd:
                continue
            if "JPY" in sym and sum(1 for p in open_positions if "JPY" in p["symbol"]) >= max_concurrent_jpy:
                continue
                
            p_data = indexed[sym]
            entry_p = p_data["open"][i]
            cur_atr = p_data["atr_pips"][i] / p_data["pip_mult"]
            
            sl_dist = max(cur_atr * sl_atr_mult, 6.0 / p_data["pip_mult"])
            tp_dist = cur_atr * tp_atr_mult
            trail_trig_pips = (cur_atr * trail_trigger_atr_mult) * p_data["pip_mult"]
            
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
                "trail_trigger_pips": trail_trig_pips,
                "profit_locked": False,
                "bars_held": 0,
            })
            
    return pd.DataFrame(closed_trades)


def run_full_amcf_pipeline():
    print("\n" + "=" * 80)
    print("EXECUTING AMCF-8 ADAPTIVE MACHINE LEARNING PIPELINE")
    print("=" * 80)
    
    dfs = load_all_8_pairs("M15")
    sample_len = len(dfs[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)
    
    # Currency strengths
    cur_strengths = compute_cross_currency_features(dfs, lookback=8)
    
    dfs_is = {sym: df.iloc[:split_idx].reset_index(drop=True) for sym, df in dfs.items()}
    dfs_oos = {sym: df.iloc[split_idx:].reset_index(drop=True) for sym, df in dfs.items()}
    
    signals_oos_dict = {}
    
    for sym in PAIRS_8:
        print(f"\nTraining Model for {sym}...")
        df = dfs[sym]
        X_df = build_enhanced_features(df, sym, cur_strengths)
        y_long, y_short = generate_atr_triple_barrier_labels(df, sym, tp_atr_mult=1.6, sl_atr_mult=0.9, max_hold_bars=16)
        
        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values
        
        y_long_is = y_long[:split_idx]
        y_long_oos = y_long[split_idx:]
        y_short_is = y_short[:split_idx]
        y_short_oos = y_short[split_idx:]
        
        lgb_params = {
            "n_estimators": 160,
            "learning_rate": 0.03,
            "max_depth": 4,
            "num_leaves": 15,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        
        clf_long = lgb.LGBMClassifier(**lgb_params)
        clf_long.fit(X_is, y_long_is)
        probs_long_oos = clf_long.predict_proba(X_oos)[:, 1]
        
        clf_short = lgb.LGBMClassifier(**lgb_params)
        clf_short.fit(X_is, y_short_is)
        probs_short_oos = clf_short.predict_proba(X_oos)[:, 1]
        
        auc_l = roc_auc_score(y_long_oos, probs_long_oos)
        auc_s = roc_auc_score(y_short_oos, probs_short_oos)
        print(f"  {sym} OOS AUC -> Long: {auc_l:.3f}, Short: {auc_s:.3f}")
        
        # Signals with calibrated threshold
        sig_oos = np.zeros(len(X_oos), dtype=int)
        for k in range(len(X_oos)):
            p_l = probs_long_oos[k]
            p_s = probs_short_oos[k]
            if p_l >= 0.52 and p_l > p_s + 0.04:
                sig_oos[k] = 1
            elif p_s >= 0.52 and p_s > p_l + 0.04:
                sig_oos[k] = -1
                
        signals_oos_dict[sym] = sig_oos
        
    print("\n" + "=" * 80)
    print("SIMULATING OOS PORTFOLIO WITH DYNAMIC TRAILING & RISK GUARDS")
    print("=" * 80)
    
    for loss_limit in [15.0, 20.0, 25.0]:
        for tp_mult in [1.5, 1.8, 2.0]:
            trades = run_portfolio_system_simulation(
                dfs_oos=dfs_oos,
                signals_oos=signals_oos_dict,
                sl_atr_mult=0.9,
                tp_atr_mult=tp_mult,
                max_hold_bars=16,
                daily_loss_limit_pips=loss_limit,
                daily_profit_target_pips=100.0,
                trail_trigger_atr_mult=0.75,
                trail_lock_pips=1.5,
            )
            m = compute_portfolio_metrics(trades)
            print(f"Daily Stop: -{loss_limit:.0f} pips, TP: {tp_mult:.1f}x -> Trades: {m['total_trades']:4,d} | WR: {m['win_rate']:5.2f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:7.1f} | Daily: {m['avg_pips_per_day']:5.1f} p/d | MAX DD: {m['max_drawdown_pips']:5.1f} pips | %Prof Days: {m['pct_days_positive']:4.1f}%")


if __name__ == "__main__":
    run_full_amcf_pipeline()
