"""
Leak-Free Multi-Pair Machine Learning Triple-Barrier Laboratory
Trains LightGBM models on In-Sample data to predict asymmetric profitable expansions,
and tests strictly on Out-of-Sample data across all 8 pairs.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_pair_data, PAIRS_8, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def engineer_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Engineers 25+ orthogonal microstructure, volatility, and multi-horizon trend features.
    Strictly causal (no lookahead).
    """
    pip_mult = PIP_MULTIPLIERS[symbol]
    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    atr = df["atr_pips"] / pip_mult
    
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
    tp_pips: float = 16.0,
    sl_pips: float = 10.0,
    max_hold_bars: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Labels each bar for LONG and SHORT:
    - Long Label = 1 if price reaches +tp_pips before -sl_pips within max_hold_bars.
    - Short Label = 1 if price reaches -tp_pips before +sl_pips within max_hold_bars.
    Pessimistic evaluation: touches of SL penalize the label first.
    """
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


def train_and_evaluate_ml(
    tp_pips: float = 18.0,
    sl_pips: float = 10.0,
    prob_threshold: float = 0.60,
    max_hold_bars: int = 16,
):
    print("\n" + "=" * 80)
    print(f"TRAINING TRIPLE-BARRIER LIGHTGBM ENSEMBLE (TP: {tp_pips} pips, SL: {sl_pips} pips, Prob Thresh: {prob_threshold})")
    print("=" * 80)
    
    all_oos_trades = []
    
    for sym in PAIRS_8:
        print(f"\nProcessing {sym}...")
        df = load_pair_data(sym, "M15")
        n = len(df)
        split_idx = int(n * 0.70)
        
        X_df = engineer_features(df, sym)
        y_long, y_short = generate_triple_barrier_labels(df, sym, tp_pips=tp_pips, sl_pips=sl_pips, max_hold_bars=max_hold_bars)
        
        X_is = X_df.iloc[:split_idx].values
        X_oos = X_df.iloc[split_idx:].values
        
        y_long_is = y_long[:split_idx]
        y_long_oos = y_long[split_idx:]
        y_short_is = y_short[:split_idx]
        y_short_oos = y_short[split_idx:]
        
        # Train Long Model
        clf_long = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        clf_long.fit(X_is, y_long_is)
        probs_long_oos = clf_long.predict_proba(X_oos)[:, 1]
        
        # Train Short Model
        clf_short = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        clf_short.fit(X_is, y_short_is)
        probs_short_oos = clf_short.predict_proba(X_oos)[:, 1]
        
        auc_l = roc_auc_score(y_long_oos, probs_long_oos)
        auc_s = roc_auc_score(y_short_oos, probs_short_oos)
        print(f"  {sym} OOS AUC -> Long: {auc_l:.3f}, Short: {auc_s:.3f}")
        
        # Generate Signals on OOS
        n_oos = len(X_oos)
        sig_oos = np.zeros(n_oos, dtype=int)
        
        for k in range(n_oos):
            p_l = probs_long_oos[k]
            p_s = probs_short_oos[k]
            if p_l >= prob_threshold and p_l > p_s + 0.05:
                sig_oos[k] = 1
            elif p_s >= prob_threshold and p_s > p_l + 0.05:
                sig_oos[k] = -1
                
        # Simulate OOS
        df_oos = df.iloc[split_idx:].reset_index(drop=True)
        pip_mult = PIP_MULTIPLIERS[sym]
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
        
        for i in range(1, n_oos):
            if in_pos:
                bars_held = i - pos_bar
                bar_h = highs[i]
                bar_l = lows[i]
                bar_c = closes[i]
                exit_price = None
                exit_reason = None
                
                if pos_dir == 1:
                    if bar_l <= pos_sl:
                        exit_price = pos_sl
                        exit_reason = "SL"
                    elif bar_h >= pos_tp:
                        exit_price = pos_tp
                        exit_reason = "TP"
                    elif bars_held >= max_hold_bars:
                        exit_price = bar_c
                        exit_reason = "TIME"
                else:
                    if bar_h >= pos_sl:
                        exit_price = pos_sl
                        exit_reason = "SL"
                    elif bar_l <= pos_tp:
                        exit_price = pos_tp
                        exit_reason = "TP"
                    elif bars_held >= max_hold_bars:
                        exit_price = bar_c
                        exit_reason = "TIME"
                        
                if exit_price is not None:
                    raw = (exit_price - pos_entry) * pip_mult if pos_dir == 1 else (pos_entry - exit_price) * pip_mult
                    trades.append({
                        "symbol": sym,
                        "direction": pos_dir,
                        "entry_time": times[pos_bar],
                        "exit_time": times[i],
                        "entry_price": pos_entry,
                        "exit_price": exit_price,
                        "pips": raw - spread,
                        "reason": exit_reason,
                        "bars_held": bars_held,
                    })
                    in_pos = False
                    continue
                    
            if not in_pos and sig_oos[i - 1] != 0:
                pos_dir = int(sig_oos[i - 1])
                pos_entry = opens[i]
                pos_bar = i
                in_pos = True
                
                sl_dist = sl_pips / pip_mult
                tp_dist = tp_pips / pip_mult
                
                if pos_dir == 1:
                    pos_sl = pos_entry - sl_dist
                    pos_tp = pos_entry + tp_dist
                else:
                    pos_sl = pos_entry + sl_dist
                    pos_tp = pos_entry - tp_dist
                    
        df_t = pd.DataFrame(trades)
        if not df_t.empty:
            all_oos_trades.append(df_t)
            m_sym = compute_portfolio_metrics(df_t)
            print(f"  {sym} OOS Trades: {m_sym['total_trades']:4,d} | WR: {m_sym['win_rate']:5.2f}% | PF: {m_sym['profit_factor']:4.2f} | Pips: {m_sym['total_pips']:7.1f} | Max DD: {m_sym['max_drawdown_pips']:5.1f}")
            
    if all_oos_trades:
        comb_oos = pd.concat(all_oos_trades, ignore_index=True)
        m_tot = compute_portfolio_metrics(comb_oos)
        print_metrics_summary(m_tot, f"PORTFOLIO ML OUT-OF-SAMPLE TOTAL (Thresh: {prob_threshold})")
        return m_tot
    return None


if __name__ == "__main__":
    for th in [0.55, 0.60, 0.65]:
        train_and_evaluate_ml(tp_pips=18.0, sl_pips=10.0, prob_threshold=th, max_hold_bars=16)
