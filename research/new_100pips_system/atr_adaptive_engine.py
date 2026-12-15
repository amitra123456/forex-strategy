"""
ATR-Adaptive Triple-Barrier Machine Learning Engine
Scales TP and SL dynamically to each pair's volatility:
- Risk:Reward is maintained at 2.0x (TP = 2.0 * SL)
- SL is calibrated to 1.0x - 1.2x M15 ATR (~6-10 pips)
- Evaluates on 100% unseen Out-Of-Sample data across all 8 pairs
- Sweeps absolute probability thresholds (0.50 to 0.70)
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

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary

# Adaptive targets based on pair's natural M15 volatility: (TP pips, SL pips)
PAIR_TARGETS_ADAPTIVE = {
    "EURUSD": (11.0, 5.5),
    "GBPUSD": (14.0, 7.0),
    "USDJPY": (16.0, 8.0),
    "AUDUSD": (11.0, 5.5),
    "USDCAD": (13.0, 6.5),
    "EURJPY": (18.0, 8.5),
    "GBPJPY": (24.0, 11.0),
    "AUDNZD": (13.0, 6.5),
}


def engineer_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    pip_mult = PIP_MULTIPLIERS[symbol]
    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    
    if "atr_pips" in df.columns:
        atr = df["atr_pips"] / pip_mult
    else:
        h = high.values
        l = low.values
        c = close.values
        tr = np.zeros(len(df))
        if len(df) > 1:
            tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
            tr[0] = h[0] - l[0]
        atr = pd.Series(tr, index=df.index).rolling(14, min_periods=1).mean()
    
    feats = pd.DataFrame(index=df.index)
    
    # 1. Multi-scale log returns
    for lb in [1, 2, 4, 8, 16, 32, 64]:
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
    feats["atr_ratio_short_long"] = atr / np.maximum(atr.rolling(48).mean(), 1e-6)
    
    # 5. Cyclic session features
    hours = df["time"].dt.hour
    feats["sin_hour"] = np.sin(2 * np.pi * hours / 24.0)
    feats["cos_hour"] = np.cos(2 * np.pi * hours / 24.0)
    feats["day_of_week"] = df["time"].dt.dayofweek
    feats["is_london"] = ((hours >= 7) & (hours <= 11)).astype(int)
    feats["is_ny"] = ((hours >= 12) & (hours <= 17)).astype(int)
    feats["is_asian"] = ((hours >= 0) & (hours <= 6)).astype(int)
    
    # 6. Momentum acceleration
    feats["mom_accel"] = feats["ret_2"] - feats["ret_8"] / 4.0
    
    feats.fillna(0.0, inplace=True)
    return feats


def generate_triple_barrier_labels(
    df: pd.DataFrame,
    symbol: str,
    tp_pips: float,
    sl_pips: float,
    max_hold_bars: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(df)
    y_long = np.zeros(n, dtype=int)
    y_short = np.zeros(n, dtype=int)
    
    pip_mult = PIP_MULTIPLIERS[symbol]
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values
    
    tp_dist = tp_pips / pip_mult
    sl_dist = sl_pips / pip_mult
    
    for i in range(n - max_hold_bars - 1):
        entry_p = open_p[i + 1] # Next bar open entry
        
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


def test_adaptive_system(prob_threshold: float = 0.58):
    print("\n" + "=" * 80)
    print(f"EVALUATING ATR-ADAPTIVE TRIPLE BARRIER SYSTEM (Prob Cutoff: {prob_threshold:.2f})")
    print("=" * 80)
    
    all_oos_trades = []
    pair_summaries = []
    
    for sym in PAIRS_8:
        tp_p, sl_p = PAIR_TARGETS_ADAPTIVE[sym]
        df = load_pair_data(sym, "M15")
        n = len(df)
        split_idx = int(n * 0.70)
        
        X_df = engineer_features(df, sym)
        y_long, y_short = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)
        
        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values
        
        y_long_is = y_long[:split_idx]
        y_short_is = y_short[:split_idx]
        
        # Long Model
        clf_long = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1, n_jobs=-1
        )
        clf_long.fit(X_is, y_long_is)
        probs_l = clf_long.predict_proba(X_oos)[:, 1]
        
        # Short Model
        clf_short = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, max_depth=4, num_leaves=15,
            min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1, n_jobs=-1
        )
        clf_short.fit(X_is, y_short_is)
        probs_s = clf_short.predict_proba(X_oos)[:, 1]
        
        # Simulate OOS
        df_oos = df.iloc[split_idx:].reset_index(drop=True)
        pip_m = PIP_MULTIPLIERS[sym]
        spread = REALISTIC_SPREADS[sym]
        opens = df_oos["open"].values
        highs = df_oos["high"].values
        lows = df_oos["low"].values
        closes = df_oos["close"].values
        times = df_oos["time"].values
        
        trades = []
        in_pos = False
        pos_dir = 0
        pos_entry = 0.0
        pos_sl = 0.0
        pos_tp = 0.0
        pos_bar = 0
        
        for i in range(1, len(df_oos)):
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
                    net_pips = raw - spread
                    trades.append({
                        "symbol": sym, "direction": pos_dir, "entry_time": times[pos_bar],
                        "exit_time": times[i], "entry_price": pos_entry, "exit_price": exit_price,
                        "pips": net_pips, "reason": exit_reason, "bars_held": bars_held
                    })
                    in_pos = False
                    continue
                    
            if not in_pos:
                # Signal logic from previous bar
                sig_idx = i - 1
                p_l = probs_l[sig_idx]
                p_s = probs_s[sig_idx]
                
                sig = 0
                if p_l >= prob_threshold and p_l > p_s + 0.03:
                    sig = 1
                elif p_s >= prob_threshold and p_s > p_l + 0.03:
                    sig = -1
                    
                if sig != 0:
                    pos_dir = sig
                    pos_entry = opens[i]
                    pos_bar = i
                    in_pos = True
                    
                    sl_dist = sl_p / pip_m
                    tp_dist = tp_p / pip_m
                    if pos_dir == 1:
                        pos_sl = pos_entry - sl_dist
                        pos_tp = pos_entry + tp_dist
                    else:
                        pos_sl = pos_entry + sl_dist
                        pos_tp = pos_entry - tp_dist
                        
        df_t = pd.DataFrame(trades)
        if not df_t.empty:
            all_oos_trades.append(df_t)
            m = compute_portfolio_metrics(df_t)
            pair_summaries.append({
                "Symbol": sym, "Trades": m["total_trades"], "WR%": m["win_rate"],
                "PF": m["profit_factor"], "Pips": m["total_pips"], "MaxDD": m["max_drawdown_pips"],
                "AvgDaily": m["avg_pips_per_day"]
            })
            print(f"[{sym:8s}] TP/SL: {tp_p:4.1f}/{sl_p:3.1f} | Trades: {m['total_trades']:4d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Net Pips: {m['total_pips']:7.1f} | Max DD: {m['max_drawdown_pips']:5.1f}")
        else:
            print(f"[{sym:8s}] TP/SL: {tp_p:4.1f}/{sl_p:3.1f} | Trades: 0 (No signals reached {prob_threshold})")
            
    if all_oos_trades:
        comb_df = pd.concat(all_oos_trades, ignore_index=True)
        m_tot = compute_portfolio_metrics(comb_df)
        print_metrics_summary(m_tot, f"COMBINED ATR-ADAPTIVE PORTFOLIO (Prob Thresh: {prob_threshold})")
        return m_tot, pd.DataFrame(pair_summaries)
    return None, None

if __name__ == "__main__":
    for th in [0.52, 0.55, 0.58, 0.60]:
        test_adaptive_system(prob_threshold=th)
